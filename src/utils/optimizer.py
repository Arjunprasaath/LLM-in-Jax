import jax
from optax.contrib import MuonDimensionNumbers

def muon_dims(params):
    def label(path, x):
        keys = [str(k.key) for k in path if hasattr(k, "key")]
        if keys[-1] != "kernel" or keys[0] != "transformer_blocks":
            return None
        if keys[-2] in ("query", "key", "value"):
            return MuonDimensionNumbers(reduction_axis = 0, output_axis = (1, 2))
        if keys[-2] == "out":
            return MuonDimensionNumbers(reduction_axis = (0, 1), output_axis = 2)
        return MuonDimensionNumbers(reduction_axis = 0, output_axis = 1)
    return jax.tree_util.tree_map_with_path(label, params)