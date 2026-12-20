import jax
import jax.numpy as jnp
import flax.nnx as nnx

class RouterBias(nnx.Variable):
    pass

class Expert(nnx.Module):
    def __init__(self, embed_dim, expert_d_ff, rngs, bias, dtype, param_dtype):
        self.up = nnx.Linear(in_features = embed_dim, out_features = expert_d_ff, use_bias = bias, rngs = rngs, dtype = dtype, param_dtype = param_dtype)
        self.down = nnx.Linear(in_features = expert_d_ff, out_features = embed_dim, use_bias = bias, rngs = rngs, dtype = dtype, param_dtype = param_dtype)
    def __call__(self, x):
        return self.down(nnx.silu(self.up(x)))

class Experts(nnx.Module):
    def __init__(self, embed_dim, expert_d_ff, num_experts, rngs, bias = True, dtype = jnp.bfloat16, param_dtype = jnp.float32):
        @nnx.split_rngs(splits = num_experts)
        @nnx.vmap(in_axes = 0, out_axes = 0)
        def create(rngs):
            return Expert(embed_dim, expert_d_ff, rngs, bias, dtype, param_dtype)
        
        self.experts = create(rngs)
    
    def __call__(self, inputs):
        forward = nnx.vmap(lambda expert, x: expert(x), in_axes = (0, None), out_axes=2)
        return forward(self.experts, inputs) # (batch, seq, expert, dim)

# class MoE(nnx.Module):
#     def __init__(self, embed_dim, num_experts, top_k, rngs, dtype, param_dtype):
#         self.top_k = top_k
#         self.router = nnx.Linear(in_features = embed_dim, out_features = num_experts, use_bias = False, rngs = rngs)
#         self.experts = Experts(embed_dim, num_experts, rngs, dtype, param_dtype)

#     def __call__(self, inputs):
#         logits = self.router(inputs) # (batch, seq, experts)
#         top_logits, top_idx = jax.lax.top_k(logits, self.top_k) # (batch, seq, k)
#         gates = jax.nn.softmax(top_logits, axis = -1)
#         out = self.experts(inputs) # (batch, seq, expert, dim)
#         chosen = jnp.take_along_axis(out, top_idx[..., None], axis = 2) # (batch, seq, expert, dim)
#         return jnp.einsum("blkd, blk -> bld", chosen, gates)

class MoE_v2(nnx.Module):
    def __init__(self, embed_dim, expert_d_ff, num_experts, top_k, routed_scaling_factor, rngs, dtype, param_dtype):
        self.num_experts = num_experts
        self.top_k = top_k
        self.routed_scaling_factor = routed_scaling_factor

        self.router = nnx.Linear(in_features = embed_dim, out_features = num_experts, use_bias = False, rngs = rngs, dtype = dtype)
        self.bias = RouterBias(jnp.zeros((num_experts,), dtype = jnp.float32))
        # tracking token counts per expert
        self.expert_counts = RouterBias(jnp.zeros((num_experts, ), dtype = jnp.float32))
        
        self.experts = Experts(embed_dim, expert_d_ff, num_experts, rngs, dtype = dtype, param_dtype = param_dtype)

    def __call__(self, inputs):
        logits = self.router(inputs).astype(jnp.float32) # (batch, seq, experts)
        scores = jax.nn.sigmoid(logits)

        # add bias only for choosing top k experts
        bias = jax.lax.stop_gradient(self.bias[...])
        scores_for_choice = scores + bias[None, None, :] # (1, 1, experts)
        _, top_idx = jax.lax.top_k(scores_for_choice, self.top_k) # (batch, seq, K)

        # gather unbiased scores for gating
        chosen_scores = jnp.take_along_axis(scores, top_idx, axis = -1)
        gates = (chosen_scores / (jnp.sum(chosen_scores, axis = -1, keepdims = True) + 1e-20)) * self.routed_scaling_factor

        # record expert assignment count
        self.expert_counts[...] = jnp.sum(jax.nn.one_hot(top_idx, self.num_experts, dtype = jnp.float32), axis = (0, 1, 2),)

        # compute the output
        out = self.experts(inputs) # (batch, seq, expert, dim)
        chosen = jnp.take_along_axis(out, top_idx[..., None], axis = 2) # (batch, seq, expert, dim)
        return jnp.einsum("blkd, blk -> bld", chosen, gates.astype(out.dtype))