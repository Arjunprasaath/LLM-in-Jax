# imports
import jax
import jax.numpy as jnp
import flax.nnx as nnx

from embedding.embedding import EmbeddingBlock, TokenEmbeddingBlock
from attention.attention import (
    PreNormAttentionBlock, RoPEAttentionBlock, RoPEAttentionRMSNormBlock, 
    RoPEAttentionRMSNormSwiGLUBlock, RoPEAttentionRMSNormSwiGLUQKNormBlock, 
    RoPEAttentionRMSNormSwiGLULearnedQKNormBlock, MoERoPE,
    RoPEAttentionPeriNormSwiGLULearnedQKNormBlock, RoPEAttentionDepthScaledSwiGLULearnedQKNormBlock,
    RoPEAttentionPeriNormDepthScaledSwiGLULearnedQKNormBlock, 
    GQARoPEAttentionPeriNormDepthScaledSwiGLULearnedQKNormBlock,
    MoERoPE_SwiGLU, MoERoPE_PeriNorm_SwiGLU, MoERoPE_PeriNorm_DepthScaled_SwiGLU
)

# Base GPT functionalities
class GPTBase(nnx.Module):
    def reset_moe_counts(self):
        for _, module in nnx.iter_modules(self):
            if hasattr(module, "expert_counts"):
                module.expert_counts[...] = jnp.zeros_like(module.expert_counts[...])

    def sample_from(self, logits, rng_key, top_k = 10):
        logits, indices = jax.lax.top_k(logits, k = top_k) # https://docs.jax.dev/en/latest/_autosummary/jax.lax.top_k.html
        logits = jax.nn.softmax(logits) # https://docs.jax.dev/en/latest/_autosummary/jax.nn.softmax.html
        return jax.random.choice(rng_key, indices, p = logits) # https://docs.jax.dev/en/latest/_autosummary/jax.random.choice.html

    @nnx.jit
    def generate_step(self, padded_token, sample_index, rng_key):
        logits = self(padded_token)
        next_token = self.sample_from(logits[0][sample_index - 1], rng_key)
        return next_token
    
    def generate_text(self, max_tokens, padded_tokens, sample_index, tokenizer):
        generated_tokens = []
        rng_key = jax.random.PRNGKey(42)
        eos_id = tokenizer.encode("<|endoftext|>").ids[0]
        for i in range(max_tokens):
            rng_key, step_key = jax.random.split(rng_key)
            next_token = self.generate_step(padded_tokens, sample_index, step_key)
            if next_token == eos_id:
                break
            generated_tokens.append(next_token)
            padded_tokens = padded_tokens.at[0, sample_index].set(next_token)
            sample_index += 1
        return tokenizer.decode(generated_tokens)

# basic GPT model
class GPT(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, num_transformer_blocks: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = EmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs)
        self.transformer_blocks = nnx.Sequential(
            *[PreNormAttentionBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, rngs = rngs)  for _ in range(num_transformer_blocks)]
        )
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.output_layer(x)
    
# PreNorm
class GPT_v2_1(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, num_transformer_blocks: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = EmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        self.transformer_blocks = nnx.Sequential(
            *[PreNormAttentionBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, rngs = rngs, dtype = dtype)  for _ in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.LayerNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.output_layer(self.output_norm(x)) # v2.1 adds a final normalization before passing ot output layer


# RoPE
class GPT_v2_2_RoPE(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, num_transformer_blocks: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        self.transformer_blocks = nnx.Sequential(
            *[RoPEAttentionBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, rngs = rngs, dtype = dtype)  for _ in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.LayerNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.output_layer(self.output_norm(x))

# RoPE + RMSNorm
class GPT_v2_3_RoPE_RMSNorm(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, num_transformer_blocks: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        self.transformer_blocks = nnx.Sequential(
            *[RoPEAttentionRMSNormBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, rngs = rngs, dtype = dtype)  for _ in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.output_layer(self.output_norm(x))

# RoPE + RMSNorm + SwiGLU
class GPT_v2_4_RoPE_RMSNorm_SwiGLU(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, num_transformer_blocks: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        self.transformer_blocks = nnx.Sequential(
            *[RoPEAttentionRMSNormSwiGLUBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, rngs = rngs, dtype = dtype)  for _ in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.output_layer(self.output_norm(x))

# RoPE + RMSNorm + SwiGLU + Tied embeddings
class GPT_v2_5_RoPE_RMSNorm_SwiGLU_Tied(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, num_transformer_blocks: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        self.transformer_blocks = nnx.Sequential(
            *[RoPEAttentionRMSNormSwiGLUBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, rngs = rngs, dtype = dtype)  for _ in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.embedding_block.token_embed.attend(self.output_norm(x)) # output embedding tying

# RoPE + RMSNorm + SwiGLU + QK Norms
class GPT_v2_6_RoPE_RMSNorm_SwiGLU_QKNorm(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, num_transformer_blocks: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        self.transformer_blocks = nnx.Sequential(
            *[RoPEAttentionRMSNormSwiGLUQKNormBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, rngs = rngs, dtype = dtype)  for _ in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.output_layer(self.output_norm(x))

# RoPE + RMSNorm + SwiGLU + QK Norms (learned)
class GPT_v2_7_RoPE_RMSNorm_SwiGLU_QKNorm(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, num_transformer_blocks: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        self.transformer_blocks = nnx.Sequential(
            *[RoPEAttentionRMSNormSwiGLULearnedQKNormBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, rngs = rngs, dtype = dtype)  for _ in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.output_layer(self.output_norm(x))

def moe_layer_mask(num_layers, layout, first_k_dense = 0, moe_every = 2):
    if layout == "dense":
        return [False] * num_layers
    if layout == "all_moe":
        return [True] * num_layers
    if layout == "alternate":  # D M D M D M ...
        return [i % 2 == 1 for i in range(num_layers)]
    if layout == "first_k_dense": # D D D D M D M D ...
        return [i >= first_k_dense and (i - first_k_dense) % moe_every == 0 for i in range(num_layers)]
    if layout == "sandwich": # D M M M ... M D
        return [0 < i < num_layers - 1 for i in range(num_layers)]

# MoE + RoPE + RMSNorm + SwiGLU + QK Norms (learned)
class GPT_v2_8_MoE(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, expert_d_ff: int, num_transformer_blocks: int, moe_layout: str, first_k_dense: int, moe_every: int, num_experts: int, top_k: int, routed_scaling_factor: float, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        use_moe = moe_layer_mask(num_transformer_blocks, moe_layout, first_k_dense, moe_every)
        self.transformer_blocks = nnx.Sequential(
            *[MoERoPE(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, expert_d_ff = expert_d_ff, use_moe = use_moe[layer_idx], num_experts = num_experts, top_k = top_k, routed_scaling_factor = routed_scaling_factor, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)  for layer_idx in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        self.reset_moe_counts()
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.output_layer(self.output_norm(x))

# MoE updated Sparse routing with SwiGLU experts + RoPE + RMSNorm + SwiGLU + QK Norms (learned
class GPT_v2_8_1_MoE_SwiGLU(GPT_v2_8_MoE):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, expert_d_ff: int, num_transformer_blocks: int, moe_layout: str, first_k_dense: int, moe_every: int, num_experts: int, top_k: int, routed_scaling_factor: float, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        use_moe = moe_layer_mask(num_transformer_blocks, moe_layout, first_k_dense, moe_every)
        self.transformer_blocks = nnx.Sequential(
            *[MoERoPE_SwiGLU(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, expert_d_ff = expert_d_ff, use_moe = use_moe[layer_idx], num_experts = num_experts, top_k = top_k, routed_scaling_factor = routed_scaling_factor, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)  for layer_idx in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)

# MoE updated Sparse routing with SwiGLU experts + Peri Norm + Depth Scaled RoPE + RMSNorm + SwiGLU + QK Norms (learned
class GPT_v2_8_2_MoE_SwiGLU(GPT_v2_8_MoE):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, expert_d_ff: int, num_transformer_blocks: int, moe_layout: str, first_k_dense: int, moe_every: int, num_experts: int, top_k: int, routed_scaling_factor: float, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        use_moe = moe_layer_mask(num_transformer_blocks, moe_layout, first_k_dense, moe_every)
        self.transformer_blocks = nnx.Sequential(
            *[MoERoPE_PeriNorm_DepthScaled_SwiGLU(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, expert_d_ff = expert_d_ff, use_moe = use_moe[layer_idx], num_experts = num_experts, top_k = top_k, routed_scaling_factor = routed_scaling_factor, layer_idx = layer_idx, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)  for layer_idx in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)


# Peri Norm + RoPE + SwiGLU + QK Norms (learned)
class GPT_v2_9_RoPE_PeriNorm_SwiGLU_QKNorm(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, num_transformer_blocks: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        self.transformer_blocks = nnx.Sequential(
            *[RoPEAttentionPeriNormSwiGLULearnedQKNormBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, rngs = rngs, dtype = dtype)  for _ in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.output_layer(self.output_norm(x))

# Depth Scaled residuals + RoPE + SwiGLU + QK Norms (learned)
class GPT_v2_10_RoPE_DepthScaled_SwiGLU_QKNorm(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, num_transformer_blocks: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        self.transformer_blocks = nnx.Sequential(
            *[RoPEAttentionDepthScaledSwiGLULearnedQKNormBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, layer_idx = i, rngs = rngs, dtype = dtype)  for i in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.output_layer(self.output_norm(x))

# PeriNorm + Depth Scaled residuals + RoPE + SwiGLU + QK Norms (learned)
class GPT_v2_11_RoPE_PeriNorm_DepthScaled_SwiGLU_QKNorm(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, d_ff: int, num_transformer_blocks: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        self.transformer_blocks = nnx.Sequential(
            *[RoPEAttentionPeriNormDepthScaledSwiGLULearnedQKNormBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, layer_idx = i, rngs = rngs, dtype = dtype)  for i in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.output_layer(self.output_norm(x))

# PeriNorm + Depth Scaled residuals + GQA + RoPE + SwiGLU + QK Norms (learned)
class GPT_v2_12_GQA_RoPE_PeriNorm_DepthScaled_SwiGLU_QKNorm(GPTBase):
    def __init__(self, vocab_size : int, maxlen : int, embed_dim: int, num_heads: int, num_groups: int, d_ff: int, num_transformer_blocks: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        self.transformer_blocks = nnx.Sequential(
            *[GQARoPEAttentionPeriNormDepthScaledSwiGLULearnedQKNormBlock(embed_dim = embed_dim, num_heads = num_heads, num_groups = num_groups, d_ff = d_ff, max_seq_len = maxlen, layer_idx = i, rngs = rngs, dtype = dtype)  for i in range(num_transformer_blocks)]
        )
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        x = self.embedding_block(inputs)
        x = self.transformer_blocks(x)
        return self.output_layer(self.output_norm(x))

class GPT_v3_1_Looped(GPTBase):
    def __init__(self, vocab_size: int, maxlen: int, embed_dim: int, num_heads: int, d_ff: int, expert_d_ff: int, num_transformer_blocks: int, moe_layout: str, first_k_dense: int, moe_every: int, num_experts: int, top_k: int, routed_scaling_factor: float, num_prelude_blocks: int, num_core_blocks: int, num_code_blocks: int, num_loops: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.num_loops = num_loops
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        make_block = lambda: RoPEAttentionPeriNormSwiGLULearnedQKNormBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, rngs = rngs, dtype = dtype)
        use_moe = moe_layer_mask(num_core_blocks, moe_layout, first_k_dense, moe_every)
        make_moe_block = lambda layer_idx: MoERoPE_SwiGLU(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, expert_d_ff = expert_d_ff, use_moe = use_moe[layer_idx], num_experts = num_experts, top_k = top_k, routed_scaling_factor = routed_scaling_factor, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.prelude = nnx.Sequential(*[make_block() for _ in range(num_prelude_blocks)])
        self.core = nnx.Sequential(*[make_moe_block(layer_idx) for layer_idx in range(num_core_blocks)])
        self.code = nnx.Sequential(*[make_block() for _ in range(num_code_blocks)])
        self.inject = nnx.Linear(in_features = 2 * embed_dim, out_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.inject_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.core_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        self.reset_moe_counts()
        e = self.inject_norm(self.prelude(self.embedding_block(inputs)))
        s = jnp.zeros_like(e)
        for _ in range(self.num_loops):
            s = self.core(self.inject(jnp.concatenate([s, e], axis = -1)))
            s = self.core_norm(s)
        x = self.code(s)
        return self.output_layer(self.output_norm(x))

class GPT_v3_2_Looped(GPTBase):
    def __init__(self, vocab_size: int, maxlen: int, embed_dim: int, num_heads: int, d_ff: int, expert_d_ff: int, num_transformer_blocks: int, moe_layout: str, first_k_dense: int, moe_every: int, num_experts: int, top_k: int, routed_scaling_factor: float, num_prelude_blocks: int, num_core_blocks: int, num_code_blocks: int, num_loops: int, rngs: nnx.Rngs, dtype: jnp.dtype = jnp.bfloat16):
        self.param_dtype = jnp.float32
        self.num_loops = num_loops
        self.embedding_block = TokenEmbeddingBlock(vocab_size = vocab_size, maxlen = maxlen, embed_dim = embed_dim, rngs = rngs, dtype = dtype)
        make_block = lambda: RoPEAttentionPeriNormSwiGLULearnedQKNormBlock(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, rngs = rngs, dtype = dtype)
        use_moe = moe_layer_mask(num_core_blocks, moe_layout, first_k_dense, moe_every)
        # make_moe_block = lambda layer_idx: MoERoPE_SwiGLU(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, expert_d_ff = expert_d_ff, use_moe = use_moe[layer_idx], num_experts = num_experts, top_k = top_k, routed_scaling_factor = routed_scaling_factor, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        make_moe_block = lambda layer_idx: MoERoPE_PeriNorm_SwiGLU(embed_dim = embed_dim, num_heads = num_heads, d_ff = d_ff, max_seq_len = maxlen, expert_d_ff = expert_d_ff, use_moe = use_moe[layer_idx], num_experts = num_experts, top_k = top_k, routed_scaling_factor = routed_scaling_factor, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.prelude = nnx.Sequential(*[make_block() for _ in range(num_prelude_blocks)])
        self.core = nnx.Sequential(*[make_moe_block(layer_idx) for layer_idx in range(num_core_blocks)])
        self.code = nnx.Sequential(*[make_block() for _ in range(num_code_blocks)])
        self.output_norm = nnx.RMSNorm(epsilon = 1e-6, num_features = embed_dim, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
        self.output_layer = nnx.Linear(in_features = embed_dim, out_features = vocab_size, rngs = rngs, dtype = dtype, param_dtype = self.param_dtype)
    
    def __call__(self, inputs):
        self.reset_moe_counts()
        s = self.prelude(self.embedding_block(inputs))
        for _ in range(self.num_loops):
            s = self.core(s)
        x = self.code(s)
        return self.output_layer(self.output_norm(x))
