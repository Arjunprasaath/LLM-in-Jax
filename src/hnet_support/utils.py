import jax
import flax.nnx as nnx
import jax.numpy as jnp
import optax

class routing(nnx.Module):
    def __init__(self, in_features, out_features, rngs):
        self.w_q = nnx.Linear(in_features, out_features, use_bias = False, kernel_init = nnx.initializers.constant(jnp.eye(in_features)), rngs = rngs)
        self.w_k = nnx.Linear(in_features, out_features, use_bias = False, kernel_init = nnx.initializers.constant(jnp.eye(in_features)), rngs = rngs)

    def __call__(self, inputs):
        B, L, D = inputs.shape
        q_t = self.w_q(inputs[:, 1:, :]) # from idx 1 to end
        k_t = self.w_k(inputs[:, : -1, :]) # from 0 to end - 1
        cos = optax.cosine_similarity(q_t, k_t, axis = -1, epsilon = 1e-8)
        p_t = 0.5 * (1 - cos) # sclaing from [-1, 1] to [0, 1]
        p_t = jnp.clip(p_t, min = 0, max = 1)
        p_t = jnp.concatenate([jnp.ones((B, 1)), p_t], axis = -1) # adding a column in the front
        b = p_t >= 0.5 # changing to boolean array. This line has no gradient.
        return p_t, b

def chunk(inputs, p, b, m):
    # m -> static capacity
    chunk_count = jnp.sum(b, axis = -1) # how many chunks
    idx = jnp.argsort(~b, axis = 1, stable = True)[:, :m] # inverse boundries and get's sorted index and returns m values
    valid = jnp.arange(m)[None, :] < chunk_count[:, None] # mask showing chunks and fillers

    x_c = jnp.take_along_axis(inputs, idx[..., None], axis = 1) # pull vector of each boundry token from inputs based on the idx we obtained
    x_c = x_c * valid[..., None] # set filler slots to 0
    p_c = jnp.take_along_axis(p, idx, axis = 1) # performing the same as before but for p which gives the boundry probabilties for each chunk
    return x_c, p_c, valid, chunk_count

def ema_smooth(z_c, p_c):
    r""" smooth_z_j = P_j * z_j + (1 - P_j) * z_j-1 """
    P = p_c.astype(jnp.float32)
    P = jnp.clip(P, min = 1e-4, max = 1 - 1e-4)
    a = (1 - P)[..., None] # a = (1 - P_j)
    u = P[..., None] * z_c.astype(jnp.float32) # u = P_j * z_j
    
    # so then smooth_z_j = a * z_j-1 + u

    def combine(left, right):
        r"""Think of every incoming j step as a linear transformation  \(f_j(h) = a_j h + u_j\)
        Left step: \(f_L(h) = a_L h + u_L\)
        Right step: \(f_R(h) = a_R h + u_R\)
        What happens if we feed an incoming state \(h\) through Left, and then feed that result into Right?
        \(f_{R}(f_{L}(h))=a_{R}(a_{L}h+u_{L})+u_{R}\)
        Distribute \(a_{R}\):
        \(f_{R}(f_{L}(h))=\underbrace{(a_{L}a_{R})}_{\text{new\ }a}h+\underbrace{(a_{R}u_{L}+u_{R})}_{\text{new\ }u}\)"""

        a_l, u_l = left
        a_r, u_r = right
        return (a_l * a_r, a_r * u_l + u_r)
    
    _, z_bar = jax.lax.associative_scan(combine, (a, u), axis = 1)
    return z_bar

def upsampling(z_bar, b, m):
    """ Gives each of the tokens the vector of the chunk that it is in """
    chunk_id = jnp.cumsum(b.astype(jnp.int32), axis = 1) - 1 
    chunk_id = jnp.minimum(chunk_id, m - 1) # prevents out of range index
    z_up = jnp.take_along_axis(z_bar, chunk_id[..., None], axis = 1)
    return z_up

def confidence_ste(p, b):
    """ Confidence Straight-through estimator """
    c = jnp.where(b, p, 1 - p) # p when True and 1-p when False
    ste = c + jax.lax.stop_gradient(1 - c)
    return ste[..., None]

class dechunk(nnx.Module):
    def __init__(self, in_features, rngs):
        self.residual_proj = nnx.Linear(in_features, in_features, use_bias = False, kernel_init = nnx.initializers.zeros, rngs = rngs)
    
    def __call__(self, z_c, inputs, p, b, p_c, m):
        z_bar = ema_smooth(z_c, p_c)
        z_up = upsampling(z_bar, b, m)
        z_up = z_up * confidence_ste(p, b)
        output = z_up + self.residual_proj(inputs)
        return output.astype(inputs.dtype)

def ratio_loss(p, b, n):
    """ pushes boundary rate to 1/n """
    f = jnp.mean(b.astype(jnp.float32))
    g = jnp.mean(p)
    return n / (n - 1) * ((n - 1) * f * g + (1 - f) * (1 - g))

def format_boundries(byte_ids, boundries, BOS_ID, EOS_ID, maxlen = 200):
    parts, buf = [], bytearray()
    for tok, is_b in zip(byte_ids[: maxlen], boundries[:maxlen]):
        if is_b and buf:
            parts.append(buf.decode("utf-8", errors = "replace"))
            buf.clear()
        if tok == BOS_ID:
            parts.append("<BOS>")
        elif tok == EOS_ID:
            parts.append("<EOS>")
        else:
            buf.append(int(tok))
    if buf:
        parts.append(buf.decode("utf-8", errors = "replace"))
    return "|".join(parts)
