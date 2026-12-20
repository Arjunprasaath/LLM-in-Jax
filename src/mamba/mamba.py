import jax
import jax.numpy as jnp
import flax.nnx as nnx

from attention.attention import SwiGLU

def ssd_chunked_scan(x, dt, A, B, C, chunk_size = 64):
    """ x: (batch, L, heads, head_dim), dt: (batch, L, heads),
    A: (heads, ), B / C: (batch, L, state_dim) 
    returns y: (batch, L, heads, head_dim) """

    batch, L , heads, head_dim = x.shape
    n_chunks = L // chunk_size

    x = (x * dt[..., None]).transpose(0, 2, 1, 3)
    a = (dt * A).transpose(0, 2, 1)

    # cut L into chunks
    x = x.reshape(batch, heads, n_chunks, chunk_size, head_dim).transpose(2, 0, 1, 3, 4) # (n, b, H, q, P)
    a = a.reshape(batch, heads, n_chunks, chunk_size).transpose(2, 0, 1, 3) # (n, b, H, q)
    B = B.reshape(batch, n_chunks, chunk_size, -1).swapaxes(0, 1) # (n, b, q, N)
    C = C.reshape(batch, n_chunks, chunk_size, -1).swapaxes(0, 1) # (n, b, q, N)
    causal = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype = bool))

    def chunk_step(h, inputs):
        x_c, a_c, B_c, C_c = inputs # (b, H, q, P), (b, H, q), (b, q, N), (b, q, N)
        a_cum = jnp.cumsum(a_c, axis = -1)

        CB = C_c @ B_c.swapaxes(-1, -2) # (b, q, N) @ (b, N, q) -> (b, q, q)
        decay = a_cum[..., :, None] - a_cum[..., None, :]  # (b, H, q, q)
        decay = jnp.exp(jnp.where(causal, decay, -jnp.inf)) # mask before exp
        y_inside = (CB[:, None] * decay) @ x_c # (b, H, q, q) @ (b, H, q, P) -> (b, H, q, P)

        y_past = (C_c[:, None] @ h.swapaxes(-1, -2)) * jnp.exp(a_cum)[..., None] # (b, 1, q, N) @ (b, H, N, P) -> (b, H, q, P)

        to_end = jnp.exp(a_cum[..., -1:] - a_cum)
        new_input = (x_c * to_end[..., None]).swapaxes(-1, -2) @ B_c[:, None]
        h = jnp.exp(a_cum[..., -1])[..., None, None] * h + new_input
        return h, y_inside + y_past

    h0 = jnp.zeros((batch, heads, head_dim, B.shape[-1]), dtype = jnp.float32)
    _, y = jax.lax.scan(chunk_step, h0, (x, a, B, C))
    y = y.transpose(1, 2, 0, 3, 4).reshape(batch, heads, L, head_dim)
    return y.transpose(0, 2, 1, 3)

class Mamba2RMSNormSwiGLUBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, max_seq_len: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16, expand: int = 2, state_dim: int = 64, conv_size: int = 4, chunk_size: int = 64):
        self.param_dtype = jnp.float32
        self.inner_dim = expand * embed_dim
        self.head_dim = embed_dim // num_heads
        self.ssm_heads = self.inner_dim // self.head_dim
        self.state_dim = state_dim
        self.chunk_size = chunk_size
        conv_dim = self.inner_dim + 2 * state_dim

        self.rms_norm1 = nnx.RMSNorm(
            epsilon = 1e-6, 
            num_features = embed_dim, 
            rngs = rngs, 
            dtype = dtype,
            param_dtype = self.param_dtype
        )
        # one projection that makes z (gate), x, B, C, and dt
        self.in_proj = nnx.Linear(
            in_features = embed_dim, 
            out_features = 2 * self.inner_dim + 2 * state_dim + self.ssm_heads, 
            use_bias = False, 
            rngs = rngs, 
            dtype = dtype, 
            param_dtype = self.param_dtype
        )
        self.conv = nnx.Conv(
            in_features = conv_dim,
            out_features = conv_dim,
            kernel_size = (conv_size,),
            feature_group_count = conv_dim, # depthwise
            padding = ((conv_size - 1, 0),), # left padding, causal 
            rngs = rngs,
            dtype = dtype,
            param_dtype = self.param_dtype,
        )

        # SSM parameters
        A = jax.random.uniform(rngs.params(), (self.ssm_heads,), minval = 1.0, maxval = 16.0)
        self.A_log = nnx.Param(jnp.log(A)) # A = -exp(A_log), so each head has its own memory length
        dt = jnp.exp(jax.random.uniform(rngs.params(), (self.ssm_heads, ), minval = jnp.log(1e-3), maxval = jnp.log(1e-1)))
        self.dt_bias = nnx.Param(dt + jnp.log(-jnp.expm1(-dt))) # inverse softplus
        self.D = nnx.Param(jnp.ones(self.ssm_heads,))

        self.gate_norm = nnx.RMSNorm(
            epsilon = 1e-6, 
            num_features = self.inner_dim,
            rngs = rngs,
            dtype = dtype,
            param_dtype = self.param_dtype,
        )
        self.out_proj = nnx.Linear(
            in_features = self.inner_dim,
            out_features = embed_dim,
            use_bias = False,
            rngs = rngs,
            dtype = dtype,
            param_dtype = self.param_dtype,
        )
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)

        self.rms_norm2 = nnx.RMSNorm(
            epsilon = 1e-6, 
            num_features = embed_dim, 
            rngs = rngs,
            dtype = dtype,
            param_dtype = self.param_dtype
        )
        self.mlp = nnx.Sequential(
            SwiGLU(
                embed_dim = embed_dim,
                d_ff = d_ff,
                rngs = rngs,
                dtype = dtype,
                param_dtype = self.param_dtype,
            ),
            nnx.Dropout(rate = rate, rngs = rngs)
        )

    def mamba(self, inputs):
        batch, L, _ = inputs.shape
        z, xBC, dt = jnp.split(self.in_proj(inputs), [self.inner_dim, 2 * self.inner_dim + 2 * self.state_dim], axis = -1)
        xBC = nnx.silu(self.conv(xBC))
        x, B, C = jnp.split(xBC, [self.inner_dim, self.inner_dim + self.state_dim], axis = -1)

        dt = jax.nn.softplus(dt.astype(jnp.float32) + self.dt_bias[...])
        A = -jnp.exp(self.A_log[...])
        x = x.reshape(batch, L, self.ssm_heads, self.head_dim).astype(jnp.float32)

        y = ssd_chunked_scan(x, dt, A, B.astype(jnp.float32), C.astype(jnp.float32), self.chunk_size)
        y = y + x * self.D[...][:, None]
        y = y.reshape(batch, L, self.inner_dim).astype(inputs.dtype)
        return self.out_proj(self.gate_norm(y * nnx.silu(z)))

    @nnx.remat
    def __call__(self, inputs):
        prenorm_inputs = self.rms_norm1(inputs)
        mamba_output = self.dropout1(self.mamba(prenorm_inputs))
        mamba_residual = inputs + mamba_output
        ffn_input = self.rms_norm2(mamba_residual)
        ffn_output = self.mlp(ffn_input)
        return mamba_residual + ffn_output
