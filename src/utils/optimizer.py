import jax
from optax.contrib import MuonDimensionNumbers

def muon_dims(params):
    def label(path, x):
        keys = [str(k.key) for k in path if hasattr(k, "key")]
        if "conv" in keys:
            return None # 3D depthwise conv kernel (4, 1, C): AdamW, not Muon
        if keys[-1] != "kernel" or keys[0] not in ("transformer_blocks", "encoder_block", "main_block", "decoder_block", "up_proj", "down_proj"):
            return None
        if keys[-2] in ("query", "key", "value"):
            return MuonDimensionNumbers(reduction_axis = 0, output_axis = (1, 2))
        if keys[-2] == "out":
            return MuonDimensionNumbers(reduction_axis = (0, 1), output_axis = 2)
        if "experts" in keys:
            return MuonDimensionNumbers(reduction_axis = 1, output_axis = 2)
        if "router" in keys:
            return None
        return MuonDimensionNumbers(reduction_axis = 0, output_axis = 1)
    return jax.tree_util.tree_map_with_path(label, params)