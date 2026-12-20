import jax
import flax.nnx as nnx
import jax.numpy as jnp

from model.gpt import GPTBase
from attention.attention import SwiGLU
from mamba.mamba import Mamba2RMSNormSwiGLUBlock
from embedding.embedding import TokenEmbeddingBlock
from attention.attention import RoPEAttentionRMSNormSwiGLUQKNormBlock
from hnet_support.utils import routing, chunk, dechunk, ratio_loss

class HNet(GPTBase):
    def __init__(
        self, 
        vocab_size: int,
        maxlen: int,
        outer_dim: int,
        outer_heads: int,
        outer_d_ff: int,
        main_dim: int,
        main_heads: int,
        main_d_ff: int,
        num_encoder_blocks: int,
        num_main_blocks: int,
        num_decoder_blocks: int,
        compression_ratio: float,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16
    ):
        self.param_dtype = jnp.float32
        self.compression_ratio = compression_ratio
        raw_m = int(2.5 * maxlen / compression_ratio) # static chunk capacity
        self.m = ((raw_m + 63) // 64) * 64 # making it a multiple of 64 for the GPU

        # Byte embeddings
        self.embedding_block = TokenEmbeddingBlock(
            vocab_size = vocab_size,
            maxlen = maxlen,
            embed_dim = outer_dim,
            rngs = rngs,
            dtype = dtype,
        )
        
        # Encoder
        self.encoder_block = nnx.Sequential(
            *[RoPEAttentionRMSNormSwiGLUQKNormBlock(
                embed_dim = outer_dim,
                num_heads = outer_heads,
                d_ff = outer_d_ff,
                max_seq_len = maxlen,
                rngs = rngs,
                dtype = dtype,
            ) for _ in range(num_encoder_blocks)]
        )
        self.encoder_norm = nnx.RMSNorm(
            epsilon = 1e-6,
            num_features = outer_dim,
            rngs =rngs,
            dtype = dtype,
            param_dtype = self.param_dtype
        )

        # Router
        self.router_norm = nnx.RMSNorm(
            epsilon = 1e-6,
            num_features = outer_dim,
            rngs =rngs,
            dtype = dtype,
            param_dtype = self.param_dtype
        )
        self.router = routing(outer_dim, outer_dim, rngs = rngs)

        # Project outer dim to main dim after chunk, main dim to outer dim before dechunk
        self.up_proj = nnx.Linear(
            in_features = outer_dim,
            out_features = main_dim,
            use_bias = False,
            rngs = rngs,
            dtype = dtype, 
            param_dtype = self.param_dtype,
        )

        # Main netowrk
        self.main_block = nnx.Sequential(
            *[RoPEAttentionRMSNormSwiGLUQKNormBlock(
                embed_dim = main_dim,
                num_heads = main_heads,
                d_ff = main_d_ff,
                max_seq_len = maxlen,
                rngs = rngs,
                dtype = dtype,
            ) for _ in range(num_main_blocks)]
        )
        self.main_norm = nnx.RMSNorm(
            epsilon = 1e-6,
            num_features = main_dim,
            rngs =rngs,
            dtype = dtype,
            param_dtype = self.param_dtype
        )
        self.down_proj = nnx.Linear(
            in_features = main_dim,
            out_features = outer_dim,
            use_bias = False,
            rngs = rngs,
            dtype = dtype, 
            param_dtype = self.param_dtype,
        )

        # Dechunk
        self.dechunk_block = dechunk(outer_dim, rngs = rngs)

        # Decoder
        self.decoder_block = nnx.Sequential(
            *[RoPEAttentionRMSNormSwiGLUQKNormBlock(
                embed_dim = outer_dim,
                num_heads = outer_heads,
                d_ff = outer_d_ff,
                max_seq_len = maxlen,
                rngs = rngs,
                dtype = dtype,
            ) for _ in range(num_decoder_blocks)]
        )

        # Output norm + head
        self.output_norm = nnx.RMSNorm(
            epsilon = 1e-6,
            num_features = outer_dim,
            rngs =rngs,
            dtype = dtype,
            param_dtype = self.param_dtype
        )

        self.output_layer = nnx.Linear(
            in_features = outer_dim,
            out_features = vocab_size,
            rngs = rngs,
            dtype = dtype, 
            param_dtype = self.param_dtype,
        )
    
    def forward(self, inputs):
        # Embed + Encode
        x = self.embedding_block(inputs)
        encoder_raw = self.encoder_block(x)

        # Route
        p, b = self.router(self.router_norm(encoder_raw))
        encoder_out = self.encoder_norm(encoder_raw)

        # Cap boundaries after the mth one from left, to handle capacity overflow
        cum_b = jnp.cumsum(b.astype(jnp.int32), axis = 1)
        b_capped = b & (cum_b <= self.m)

        # Chunk using b_capped
        x_c, p_c, valid, chunk_count = chunk(encoder_out, p, b_capped, self.m)

        # Main network on compressed chunks
        z_c = self.main_norm(self.main_block(self.up_proj(x_c)))
        z_c = self.down_proj(z_c)

        # Dechunk using b_capped
        decode_input = self.dechunk_block(z_c, encoder_out, p, b_capped, p_c, self.m)

        # Decode
        decode_output = self.decoder_block(decode_input)
        logits = self.output_layer(self.output_norm(decode_output))

        # ration loss using uncapped b
        r_loss = ratio_loss(p, b, self.compression_ratio)

        true_chunk_count = jnp.sum(b, axis = -1)
        aux = {
            "ratio_loss": r_loss,
            "f": jnp.mean(b.astype(jnp.float32)),
            "g": jnp.mean(p.astype(jnp.float32)),
            "compression_ratio": inputs.shape[1] / jnp.maximum(jnp.mean(chunk_count.astype(jnp.float32)), 1.0),
            "mean_chunk_count": jnp.mean(chunk_count.astype(jnp.float32)),
            "max_chunk_count": jnp.max(true_chunk_count.astype(jnp.int32)),
            "overflow_rate": jnp.mean((true_chunk_count > self.m).astype(jnp.float32)),
            "boundaries": b
        }
        return logits, aux
    
    def __call__(self, inputs):
        logits, aux = self.forward(inputs)
        return logits
    
    def generate_bytes(self, BOS_ID, EOS_ID, maxlen, prompt = "Once upon a time", max_bytes = 200):
        prompt_ids = [BOS_ID] + list(prompt.encode("utf-8"))
        padded = jnp.zeros((1, maxlen), dtype = jnp.int32)
        padded = padded.at[0, :len(prompt_ids)].set(jnp.array(prompt_ids, dtype = jnp.int32))
        sample_idx = len(prompt_ids)
        generated = []
        rng_key = jax.random.PRNGKey(42)

        for _ in range(max_bytes):
            if sample_idx >= maxlen:
                break
            rng_key, step_key = jax.random.split(rng_key)
            nxt = int(self.generate_step(padded, sample_idx, step_key))
            if nxt == EOS_ID:
                break
            generated.append(nxt)
            padded = padded.at[0, sample_idx].set(nxt)
            sample_idx += 1
        return bytes(b for b in generated if 0 <= b < 256).decode("utf-8", errors = "replace")

class HNet_v2(GPTBase):
    def __init__(
        self, 
        vocab_size: int,
        maxlen: int,
        outer_dim: int,
        outer_heads: int,
        outer_d_ff: int,
        main_dim: int,
        main_heads: int,
        main_d_ff: int,
        num_encoder_blocks: int,
        num_main_blocks: int,
        num_decoder_blocks: int,
        compression_ratio: float,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16
    ):
        self.param_dtype = jnp.float32
        self.compression_ratio = compression_ratio
        raw_m = int(2.5 * maxlen / compression_ratio) # static chunk capacity
        self.m = ((raw_m + 63) // 64) * 64 # making it a multiple of 64 for the GPU

        # Byte embeddings
        self.embedding_block = TokenEmbeddingBlock(
            vocab_size = vocab_size,
            maxlen = maxlen,
            embed_dim = outer_dim,
            rngs = rngs,
            dtype = dtype,
        )
        
        # Encoder
        self.encoder_block = nnx.Sequential(
            *[Mamba2RMSNormSwiGLUBlock(
                embed_dim = outer_dim,
                num_heads = outer_heads,
                d_ff = outer_d_ff,
                max_seq_len = maxlen,
                rngs = rngs,
                dtype = dtype,
            ) for _ in range(num_encoder_blocks)]
        )
        self.encoder_norm = nnx.RMSNorm(
            epsilon = 1e-6,
            num_features = outer_dim,
            rngs =rngs,
            dtype = dtype,
            param_dtype = self.param_dtype
        )

        # Router
        self.router_norm = nnx.RMSNorm(
            epsilon = 1e-6,
            num_features = outer_dim,
            rngs =rngs,
            dtype = dtype,
            param_dtype = self.param_dtype
        )
        self.router = routing(outer_dim, outer_dim, rngs = rngs)

        # Project outer dim to main dim after chunk, main dim to outer dim before dechunk
        self.up_proj = nnx.Linear(
            in_features = outer_dim,
            out_features = main_dim,
            use_bias = False,
            rngs = rngs,
            dtype = dtype, 
            param_dtype = self.param_dtype,
        )

        # Main netowrk
        self.main_block = nnx.Sequential(
            *[RoPEAttentionRMSNormSwiGLUQKNormBlock(
                embed_dim = main_dim,
                num_heads = main_heads,
                d_ff = main_d_ff,
                max_seq_len = maxlen,
                rngs = rngs,
                dtype = dtype,
            ) for _ in range(num_main_blocks)]
        )
        self.main_norm = nnx.RMSNorm(
            epsilon = 1e-6,
            num_features = main_dim,
            rngs =rngs,
            dtype = dtype,
            param_dtype = self.param_dtype
        )
        self.down_proj = nnx.Linear(
            in_features = main_dim,
            out_features = outer_dim,
            use_bias = False,
            rngs = rngs,
            dtype = dtype, 
            param_dtype = self.param_dtype,
        )

        # Dechunk
        self.dechunk_block = dechunk(outer_dim, rngs = rngs)

        # Decoder
        self.decoder_block = nnx.Sequential(
            *[Mamba2RMSNormSwiGLUBlock(
                embed_dim = outer_dim,
                num_heads = outer_heads,
                d_ff = outer_d_ff,
                max_seq_len = maxlen,
                rngs = rngs,
                dtype = dtype,
            ) for _ in range(num_decoder_blocks)]
        )

        # Output norm + head
        self.output_norm = nnx.RMSNorm(
            epsilon = 1e-6,
            num_features = outer_dim,
            rngs =rngs,
            dtype = dtype,
            param_dtype = self.param_dtype
        )

        self.output_layer = nnx.Linear(
            in_features = outer_dim,
            out_features = vocab_size,
            rngs = rngs,
            dtype = dtype, 
            param_dtype = self.param_dtype,
        )
    
    def forward(self, inputs):
        # Embed + Encode
        x = self.embedding_block(inputs)
        encoder_raw = self.encoder_block(x)

        # Route
        p, b = self.router(self.router_norm(encoder_raw))
        encoder_out = self.encoder_norm(encoder_raw)

        # Cap boundaries after the mth one from left, to handle capacity overflow
        cum_b = jnp.cumsum(b.astype(jnp.int32), axis = 1)
        b_capped = b & (cum_b <= self.m)

        # Chunk using b_capped
        x_c, p_c, valid, chunk_count = chunk(encoder_out, p, b_capped, self.m)

        # Main network on compressed chunks
        z_c = self.main_norm(self.main_block(self.up_proj(x_c)))
        z_c = self.down_proj(z_c)

        # Dechunk using b_capped
        decode_input = self.dechunk_block(z_c, encoder_out, p, b_capped, p_c, self.m)

        # Decode
        decode_output = self.decoder_block(decode_input)
        logits = self.output_layer(self.output_norm(decode_output))

        # ration loss using uncapped b
        r_loss = ratio_loss(p, b, self.compression_ratio)

        true_chunk_count = jnp.sum(b, axis = -1)
        aux = {
            "ratio_loss": r_loss,
            "f": jnp.mean(b.astype(jnp.float32)),
            "g": jnp.mean(p.astype(jnp.float32)),
            "compression_ratio": inputs.shape[1] / jnp.maximum(jnp.mean(chunk_count.astype(jnp.float32)), 1.0),
            "mean_chunk_count": jnp.mean(chunk_count.astype(jnp.float32)),
            "max_chunk_count": jnp.max(true_chunk_count.astype(jnp.int32)),
            "overflow_rate": jnp.mean((true_chunk_count > self.m).astype(jnp.float32)),
            "boundaries": b
        }
        return logits, aux
    
    def __call__(self, inputs):
        logits, aux = self.forward(inputs)
        return logits
    
    def generate_bytes(self, BOS_ID, EOS_ID, maxlen, prompt = "Once upon a time", max_bytes = 200):
        prompt_ids = [BOS_ID] + list(prompt.encode("utf-8"))
        padded = jnp.zeros((1, maxlen), dtype = jnp.int32)
        padded = padded.at[0, :len(prompt_ids)].set(jnp.array(prompt_ids, dtype = jnp.int32))
        sample_idx = len(prompt_ids)
        generated = []
        rng_key = jax.random.PRNGKey(42)

        for _ in range(max_bytes):
            if sample_idx >= maxlen:
                break
            rng_key, step_key = jax.random.split(rng_key)
            nxt = int(self.generate_step(padded, sample_idx, step_key))
            if nxt == EOS_ID:
                break
            generated.append(nxt)
            padded = padded.at[0, sample_idx].set(nxt)
            sample_idx += 1
        return bytes(b for b in generated if 0 <= b < 256).decode("utf-8", errors = "replace")
