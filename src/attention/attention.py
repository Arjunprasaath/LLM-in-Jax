# use this link: https://flax.readthedocs.io/en/stable/api_reference/flax.nnx/nn/attention.html#flax.nnx.MultiHeadAttention

# imports
import functools

import jax
import jax.numpy as jnp
import flax.nnx as nnx

def cudnn_causal_attention(query, key, value, **kwargs):
    rope = kwargs.pop("rope", None)
    q_norm = kwargs.pop("q_norm", None)
    k_norm = kwargs.pop("k_norm", None)

    if q_norm is not None and k_norm is not None:
        query = q_norm(query).astype(query.dtype)
        key = k_norm(key).astype(key.dtype)

    if rope is not None:
        apply_rope = jax.vmap(rope, in_axes = -2, out_axes = -2)
        query, key = apply_rope(query).astype(query.dtype), apply_rope(key).astype(key.dtype)
    return jax.nn.dot_product_attention(query, key, value, is_causal = True, implementation = "cudnn")

class SwiGLU(nnx.Module):
    def __init__(self, embed_dim: int, d_ff: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16, param_dtype: jnp.dtype = jnp.float32):
        self.w_gate = nnx.Linear(in_features = embed_dim, out_features = d_ff, rngs = rngs, dtype = dtype, param_dtype = param_dtype)
        self.w_up = nnx.Linear(in_features = embed_dim, out_features = d_ff, rngs = rngs, dtype = dtype, param_dtype = param_dtype)
        self.w_down = nnx.Linear(in_features = d_ff, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = param_dtype)
    
    def __call__(self, inputs):
        gated = nnx.silu(self.w_gate(inputs)) * self.w_up(inputs)
        return self.w_down(gated)
    
# basic attention block
class AttentionIsAllYouNeed(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, rngs: nnx.Rngs, rate: float = 0.1, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.mha = nnx.MultiHeadAttention(num_heads = num_heads, in_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.layer_norm1 = nnx.LayerNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.mlp = nnx.Sequential(
            nnx.Linear(in_features = embed_dim, out_features = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.relu,
            nnx.Linear(in_features = d_ff, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.Dropout(rate = rate, rngs = rngs))
        self.layer_norm2 = nnx.LayerNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        causal_mask = nnx.make_causal_mask(inputs[..., 0], dtype=bool)
        attention_output = self.dropout1(self.mha(inputs_q = inputs, mask = causal_mask, decode = False))
        normalized = self.layer_norm1(inputs + attention_output)
        ffn_output = self.mlp(normalized)
        return self.layer_norm2(normalized + ffn_output)

class PreNormAttentionBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.mha = nnx.MultiHeadAttention(num_heads = num_heads, in_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype, attention_fn = cudnn_causal_attention)
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.layer_norm1 = nnx.LayerNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.mlp = nnx.Sequential(
            nnx.Linear(in_features = embed_dim, out_features = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.relu,
            nnx.Linear(in_features = d_ff, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.Dropout(rate = rate, rngs = rngs))
        self.layer_norm2 = nnx.LayerNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)

    def __call__(self, inputs):
        # causal_mask = nnx.make_causal_mask(inputs[..., 0], dtype=bool)
        prenorm_inputs = self.layer_norm1(inputs)
        attention_output = self.dropout1(self.mha(inputs_q = prenorm_inputs, decode = False))
        attention_residual = inputs + attention_output
        ffn_input = self.layer_norm2(attention_residual)
        ffn_output = self.mlp(ffn_input)
        return attention_residual + ffn_output

class RoPEAttentionBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, max_seq_len: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.rope = nnx.RoPE()
        self.mha = nnx.MultiHeadAttention(num_heads = num_heads, in_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype, attention_fn = functools.partial(cudnn_causal_attention, rope = self.rope))
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.layer_norm1 = nnx.LayerNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.mlp = nnx.Sequential(
            nnx.Linear(in_features = embed_dim, out_features = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.relu,
            nnx.Linear(in_features = d_ff, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.Dropout(rate = rate, rngs = rngs))
        self.layer_norm2 = nnx.LayerNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)

    def __call__(self, inputs):
        # causal_mask = nnx.make_causal_mask(inputs[..., 0], dtype=bool)
        prenorm_inputs = self.layer_norm1(inputs)
        attention_output = self.dropout1(self.mha(inputs_q = prenorm_inputs, decode = False))
        attention_residual = inputs + attention_output
        ffn_input = self.layer_norm2(attention_residual)
        ffn_output = self.mlp(ffn_input)
        return attention_residual + ffn_output

class RoPEAttentionRMSNormBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, max_seq_len: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.rope = nnx.RoPE()
        self.mha = nnx.MultiHeadAttention(num_heads = num_heads, in_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype, attention_fn = functools.partial(cudnn_causal_attention, rope = self.rope))
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.rms_norm1 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.mlp = nnx.Sequential(
            nnx.Linear(in_features = embed_dim, out_features = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.relu,
            nnx.Linear(in_features = d_ff, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.Dropout(rate = rate, rngs = rngs))
        self.rms_norm2 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)

    def __call__(self, inputs):
        # causal_mask = nnx.make_causal_mask(inputs[..., 0], dtype=bool)
        prenorm_inputs = self.rms_norm1(inputs)
        attention_output = self.dropout1(self.mha(inputs_q = prenorm_inputs, decode = False))
        attention_residual = inputs + attention_output
        ffn_input = self.rms_norm2(attention_residual)
        ffn_output = self.mlp(ffn_input)
        return attention_residual + ffn_output

class RoPEAttentionRMSNormSwiGLUBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, max_seq_len: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.rope = nnx.RoPE()
        self.mha = nnx.MultiHeadAttention(num_heads = num_heads, in_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype, attention_fn = functools.partial(cudnn_causal_attention, rope = self.rope))
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.rms_norm1 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.mlp = nnx.Sequential(
            SwiGLU(embed_dim = embed_dim, d_ff = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.Dropout(rate = rate, rngs = rngs))
        self.rms_norm2 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)

    def __call__(self, inputs):
        # causal_mask = nnx.make_causal_mask(inputs[..., 0], dtype=bool)
        prenorm_inputs = self.rms_norm1(inputs)
        attention_output = self.dropout1(self.mha(inputs_q = prenorm_inputs, decode = False))
        attention_residual = inputs + attention_output
        ffn_input = self.rms_norm2(attention_residual)
        ffn_output = self.mlp(ffn_input)
        return attention_residual + ffn_output

class RoPEAttentionRMSNormSwiGLUQKNormBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, max_seq_len: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.rope = nnx.RoPE()
        self.head_dim = embed_dim // num_heads
        self.q_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.mha = nnx.MultiHeadAttention(num_heads = num_heads, in_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype, attention_fn = functools.partial(cudnn_causal_attention, rope = self.rope, q_norm = self.q_norm, k_norm = self.k_norm))
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.rms_norm1 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.mlp = nnx.Sequential(
            SwiGLU(embed_dim = embed_dim, d_ff = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.Dropout(rate = rate, rngs = rngs))
        self.rms_norm2 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)

    def __call__(self, inputs):
        # causal_mask = nnx.make_causal_mask(inputs[..., 0], dtype=bool)
        prenorm_inputs = self.rms_norm1(inputs)
        attention_output = self.dropout1(self.mha(inputs_q = prenorm_inputs, decode = False))
        attention_residual = inputs + attention_output
        ffn_input = self.rms_norm2(attention_residual)
        ffn_output = self.mlp(ffn_input)
        return attention_residual + ffn_output