# use this link: https://flax.readthedocs.io/en/stable/api_reference/flax.nnx/nn/attention.html#flax.nnx.MultiHeadAttention

# imports
import math
import functools

import jax
import jax.numpy as jnp
import flax.nnx as nnx

from mlp.MoE import MoE_v2, MoE_v3, Expert_MoE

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

class RoPEAttentionRMSNormSwiGLULearnedQKNormBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, max_seq_len: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.rope = nnx.RoPE()
        self.q_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.v_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.out_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.q_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_norm =  nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.rms_norm1 =  nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.mlp = nnx.Sequential(
            SwiGLU(embed_dim = embed_dim, d_ff = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.Dropout(rate = rate, rngs = rngs),
        )
        self.rms_norm2 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def attention(self, inputs):
        B, L, _ = inputs.shape
        split_heads = lambda x: x.reshape(B, L, self.num_heads, self.head_dim) # (B, L, H, Hd)
        q = self.q_norm(split_heads(self.q_proj(inputs)))
        k = self.k_norm(split_heads(self.k_proj(inputs)))
        v = split_heads(self.v_proj(inputs))
        apply_rope = jax.vmap(self.rope, in_axes = -2, out_axes = -2)
        q, k = apply_rope(q).astype(v.dtype), apply_rope(k).astype(v.dtype)
        out = jax.nn.dot_product_attention(q, k, v, is_causal = True, implementation = "cudnn")
        return self.out_proj(out.reshape(B, L, -1))

    def __call__(self, inputs):
        prenorm_inputs = self.rms_norm1(inputs)
        attention_output = self.dropout1(self.attention(prenorm_inputs))
        attention_residual = inputs + attention_output
        ffn_inputs = self.rms_norm2(attention_residual)
        ffn_output = self.mlp(ffn_inputs)
        return attention_residual + ffn_output

class MoERoPE(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, max_seq_len: int, expert_d_ff: int, use_moe: bool, num_experts: int, top_k: int, routed_scaling_factor: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16, param_dtype: jnp.dtype = jnp.float32):
        self.param_dtype = jnp.float32
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.rope = nnx.RoPE()
        self.q_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.v_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.out_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.q_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_norm =  nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.rms_norm1 =  nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        if use_moe:
            # self.ffn = MoE_v2(embed_dim = embed_dim, expert_d_ff = expert_d_ff, num_experts = num_experts, top_k = top_k, routed_scaling_factor = routed_scaling_factor, rngs = rngs, dtype = dtype, param_dtype = param_dtype)
            self.ffn = MoE_v3(embed_dim = embed_dim, expert_d_ff = expert_d_ff, num_experts = num_experts, top_k = top_k, routed_scaling_factor = routed_scaling_factor, rngs = rngs, dtype = dtype, param_dtype = param_dtype) # MoE with sparse routing
        else:
            self.ffn = nnx.Sequential(
                SwiGLU(embed_dim = embed_dim, d_ff = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
                nnx.Dropout(rate = rate, rngs = rngs),
            )
        self.rms_norm2 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def attention(self, inputs):
        B, L, _ = inputs.shape
        split_heads = lambda x: x.reshape(B, L, self.num_heads, self.head_dim) # (B, L, H, Hd)
        q = self.q_norm(split_heads(self.q_proj(inputs)))
        k = self.k_norm(split_heads(self.k_proj(inputs)))
        v = split_heads(self.v_proj(inputs))
        apply_rope = jax.vmap(self.rope, in_axes = -2, out_axes = -2)
        q, k = apply_rope(q).astype(v.dtype), apply_rope(k).astype(v.dtype)
        out = jax.nn.dot_product_attention(q, k, v, is_causal = True, implementation = "cudnn")
        return self.out_proj(out.reshape(B, L, -1))

    def __call__(self, inputs):
        prenorm_inputs = self.rms_norm1(inputs)
        attention_output = self.dropout1(self.attention(prenorm_inputs))
        attention_residual = inputs + attention_output
        ffn_inputs = self.rms_norm2(attention_residual)
        ffn_output = self.ffn(ffn_inputs)
        return attention_residual + ffn_output

class MoERoPE_SwiGLU(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, max_seq_len: int, expert_d_ff: int, use_moe: bool, num_experts: int, top_k: int, routed_scaling_factor: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16, param_dtype: jnp.dtype = jnp.float32):
        self.param_dtype = jnp.float32
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.rope = nnx.RoPE()
        self.q_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.v_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.out_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.q_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_norm =  nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.rms_norm1 =  nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        if use_moe:
            # self.ffn = MoE_v2(embed_dim = embed_dim, expert_d_ff = expert_d_ff, num_experts = num_experts, top_k = top_k, routed_scaling_factor = routed_scaling_factor, rngs = rngs, dtype = dtype, param_dtype = param_dtype)
            self.ffn = MoE_v3(embed_dim = embed_dim, expert_d_ff = expert_d_ff, num_experts = num_experts, top_k = top_k, routed_scaling_factor = routed_scaling_factor, rngs = rngs, dtype = dtype, param_dtype = param_dtype, expert_cls = Expert_MoE) # MoE with sparse routing and SwiGLU experts
        else:
            self.ffn = nnx.Sequential(
                SwiGLU(embed_dim = embed_dim, d_ff = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
                nnx.Dropout(rate = rate, rngs = rngs),
            )
        self.rms_norm2 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def attention(self, inputs):
        B, L, _ = inputs.shape
        split_heads = lambda x: x.reshape(B, L, self.num_heads, self.head_dim) # (B, L, H, Hd)
        q = self.q_norm(split_heads(self.q_proj(inputs)))
        k = self.k_norm(split_heads(self.k_proj(inputs)))
        v = split_heads(self.v_proj(inputs))
        apply_rope = jax.vmap(self.rope, in_axes = -2, out_axes = -2)
        q, k = apply_rope(q).astype(v.dtype), apply_rope(k).astype(v.dtype)
        out = jax.nn.dot_product_attention(q, k, v, is_causal = True, implementation = "cudnn")
        return self.out_proj(out.reshape(B, L, -1))

    def __call__(self, inputs):
        prenorm_inputs = self.rms_norm1(inputs)
        attention_output = self.dropout1(self.attention(prenorm_inputs))
        attention_residual = inputs + attention_output
        ffn_inputs = self.rms_norm2(attention_residual)
        ffn_output = self.ffn(ffn_inputs)
        return attention_residual + ffn_output

class RoPEAttentionPeriNormSwiGLULearnedQKNormBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, max_seq_len: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.rope = nnx.RoPE()
        self.q_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.v_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.out_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.q_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_norm =  nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.mlp = nnx.Sequential(
            SwiGLU(embed_dim = embed_dim, d_ff = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.Dropout(rate = rate, rngs = rngs),
        )
        self.post_attn_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.post_ffn_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.rms_norm1 =  nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.rms_norm2 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)

    def attention(self, inputs):
        B, L, _ = inputs.shape
        split_heads = lambda x: x.reshape(B, L, self.num_heads, self.head_dim) # (B, L, H, Hd)
        q = self.q_norm(split_heads(self.q_proj(inputs)))
        k = self.k_norm(split_heads(self.k_proj(inputs)))
        v = split_heads(self.v_proj(inputs))
        apply_rope = jax.vmap(self.rope, in_axes = -2, out_axes = -2)
        q, k = apply_rope(q).astype(v.dtype), apply_rope(k).astype(v.dtype)
        out = jax.nn.dot_product_attention(q, k, v, is_causal = True, implementation = "cudnn")
        return self.out_proj(out.reshape(B, L, -1))

    def __call__(self, inputs):
        prenorm_inputs = self.rms_norm1(inputs)
        attention_output = self.dropout1(self.attention(prenorm_inputs))
        attention_output = self.post_attn_norm(attention_output)
        attention_residual = inputs + attention_output
        
        ffn_inputs = self.rms_norm2(attention_residual)
        ffn_output = self.mlp(ffn_inputs)
        ffn_output = self.post_ffn_norm(ffn_output)
        return attention_residual + ffn_output

class RoPEAttentionDepthScaledSwiGLULearnedQKNormBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, max_seq_len: int, layer_idx: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16):
        self.layer_idx = layer_idx
        self.param_dtype = jnp.float32
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.rope = nnx.RoPE()
        self.q_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.v_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.out_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.q_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_norm =  nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.mlp = nnx.Sequential(
            SwiGLU(embed_dim = embed_dim, d_ff = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.Dropout(rate = rate, rngs = rngs),
        )
        self.rms_norm1 =  nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.rms_norm2 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)

    def attention(self, inputs):
        B, L, _ = inputs.shape
        split_heads = lambda x: x.reshape(B, L, self.num_heads, self.head_dim) # (B, L, H, Hd)
        q = self.q_norm(split_heads(self.q_proj(inputs)))
        k = self.k_norm(split_heads(self.k_proj(inputs)))
        v = split_heads(self.v_proj(inputs))
        apply_rope = jax.vmap(self.rope, in_axes = -2, out_axes = -2)
        q, k = apply_rope(q).astype(v.dtype), apply_rope(k).astype(v.dtype)
        out = jax.nn.dot_product_attention(q, k, v, is_causal = True, implementation = "cudnn")
        return self.out_proj(out.reshape(B, L, -1))

    def __call__(self, inputs):
        n_attn = 2 * self.layer_idx + 2
        n_ffn = 2 * self.layer_idx + 3

        prenorm_inputs = self.rms_norm1(inputs)
        attention_output = self.dropout1(self.attention(prenorm_inputs))
        attention_residual = math.sqrt((n_attn - 1) / n_attn) * inputs + attention_output / math.sqrt(n_attn)
        
        ffn_inputs = self.rms_norm2(attention_residual)
        ffn_output = self.mlp(ffn_inputs)
        return math.sqrt((n_ffn - 1) / n_ffn) * attention_residual + ffn_output / math.sqrt(n_ffn)

class RoPEAttentionPeriNormDepthScaledSwiGLULearnedQKNormBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, d_ff: int, max_seq_len: int, layer_idx: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16):
        self.layer_idx = layer_idx
        self.param_dtype = jnp.float32
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.rope = nnx.RoPE()
        self.q_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.v_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.out_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.q_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_norm =  nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.mlp = nnx.Sequential(
            SwiGLU(embed_dim = embed_dim, d_ff = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.Dropout(rate = rate, rngs = rngs),
        )
        self.post_attn_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.post_ffn_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.rms_norm1 =  nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.rms_norm2 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)

    def attention(self, inputs):
        B, L, _ = inputs.shape
        split_heads = lambda x: x.reshape(B, L, self.num_heads, self.head_dim) # (B, L, H, Hd)
        q = self.q_norm(split_heads(self.q_proj(inputs)))
        k = self.k_norm(split_heads(self.k_proj(inputs)))
        v = split_heads(self.v_proj(inputs))
        apply_rope = jax.vmap(self.rope, in_axes = -2, out_axes = -2)
        q, k = apply_rope(q).astype(v.dtype), apply_rope(k).astype(v.dtype)
        out = jax.nn.dot_product_attention(q, k, v, is_causal = True, implementation = "cudnn")
        return self.out_proj(out.reshape(B, L, -1))

    def __call__(self, inputs):
        n_attn = 2 * self.layer_idx + 2
        n_ffn = 2 * self.layer_idx + 3

        prenorm_inputs = self.rms_norm1(inputs)
        attention_output = self.post_attn_norm(self.dropout1(self.attention(prenorm_inputs)))
        attention_residual = math.sqrt((n_attn - 1) / n_attn) * inputs + attention_output / math.sqrt(n_attn)
        
        ffn_inputs = self.rms_norm2(attention_residual)
        ffn_output = self.post_ffn_norm(self.mlp(ffn_inputs))
        return math.sqrt((n_ffn - 1) / n_ffn) * attention_residual + ffn_output / math.sqrt(n_ffn)

class GQARoPEAttentionPeriNormDepthScaledSwiGLULearnedQKNormBlock(nnx.Module):
    def __init__(self, embed_dim: int, num_heads: int, num_groups: int, d_ff: int, max_seq_len: int, layer_idx: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16):
        self.layer_idx = layer_idx
        self.param_dtype = jnp.float32
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.num_groups = num_groups
        self.group_size = num_heads // num_groups
        assert (num_heads % num_groups == 0), "num_q_heads must be divisible by num_kv_heads"
        self.rope = nnx.RoPE()
        self.q_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_proj = nnx.Linear(in_features = embed_dim, out_features = self.num_groups * self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.v_proj = nnx.Linear(in_features = embed_dim, out_features = self.num_groups * self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.out_proj = nnx.Linear(in_features = embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.q_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.k_norm =  nnx.RMSNorm(epsilon = 1e-6, num_features = self.head_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.dropout1 = nnx.Dropout(rate = rate, rngs = rngs)
        self.mlp = nnx.Sequential(
            SwiGLU(embed_dim = embed_dim, d_ff = d_ff, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype),
            nnx.Dropout(rate = rate, rngs = rngs),
        )
        self.post_attn_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.post_ffn_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.rms_norm1 =  nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.rms_norm2 = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)

    def attention(self, inputs):
        B, L, _ = inputs.shape
        split_heads = lambda x: x.reshape(B, L, self.num_heads, self.head_dim) # (B, L, H, Hd)
        split_kv = lambda x: x.reshape(B, L, self.num_groups, self.head_dim) # (B, L, G, Hd)
        q = self.q_norm(split_heads(self.q_proj(inputs)))
        k = self.k_norm(split_kv(self.k_proj(inputs)))
        v = split_kv(self.v_proj(inputs))
        apply_rope = jax.vmap(self.rope, in_axes = -2, out_axes = -2)
        q, k = apply_rope(q).astype(v.dtype), apply_rope(k).astype(v.dtype)
        out = jax.nn.dot_product_attention(q, k, v, is_causal = True, implementation = "cudnn")
        return self.out_proj(out.reshape(B, L, -1))

    def __call__(self, inputs):
        n_attn = 2 * self.layer_idx + 2
        n_ffn = 2 * self.layer_idx + 3

        prenorm_inputs = self.rms_norm1(inputs)
        attention_output = self.post_attn_norm(self.dropout1(self.attention(prenorm_inputs)))
        attention_residual = math.sqrt((n_attn - 1) / n_attn) * inputs + attention_output / math.sqrt(n_attn)
        
        ffn_inputs = self.rms_norm2(attention_residual)
        ffn_output = self.post_ffn_norm(self.mlp(ffn_inputs))
        return math.sqrt((n_ffn - 1) / n_ffn) * attention_residual + ffn_output / math.sqrt(n_ffn)

class MoERoPE_PeriNorm_SwiGLU(MoERoPE_SwiGLU):
    def __init__(self, embed_dim: int, rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16, **kwargs):
        super().__init__(embed_dim = embed_dim, rngs = rngs, dtype = dtype, **kwargs)
        self.post_attn_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.post_ffn_norm =  nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)

    def __call__(self, inputs):
        prenorm_inputs = self.rms_norm1(inputs)
        attention_output = self.post_attn_norm(self.dropout1(self.attention(prenorm_inputs)))
        attention_residual = inputs + attention_output
        ffn_inputs = self.rms_norm2(attention_residual)
        ffn_output = self.post_ffn_norm(self.ffn(ffn_inputs))
        return attention_residual + ffn_output

class MoERoPE_PeriNorm_DepthScaled_SwiGLU(MoERoPE_PeriNorm_SwiGLU):
    def __init__(self, embed_dim: int, layer_idx: int,rngs: nnx.Rngs, rate: float = 0.0, dtype: jnp.dtype = jnp.bfloat16, **kwargs):
        super().__init__(embed_dim = embed_dim, rngs = rngs, dtype = dtype, **kwargs)
        self.layer_idx = layer_idx

    def __call__(self, inputs):
        n_attn = 2 * self.layer_idx + 2
        n_ffn = 2 * self.layer_idx + 3

        prenorm_inputs = self.rms_norm1(inputs)
        attention_output = self.post_attn_norm(self.dropout1(self.attention(prenorm_inputs)))
        attention_residual = math.sqrt((n_attn - 1) / n_attn) * inputs + attention_output / math.sqrt(n_attn)
        
        ffn_inputs = self.rms_norm2(attention_residual)
        ffn_output = self.post_ffn_norm(self.ffn(ffn_inputs))
        return math.sqrt((n_ffn - 1) / n_ffn) * attention_residual + ffn_output / math.sqrt(n_ffn)