import numpy as np
import matplotlib.pyplot as plt

from mlp.MoE import MoE_v2, MoE_v3

def get_moe_loads(model):
    loads = {}
    for i, block in enumerate(model.transformer_blocks.layers):
        if isinstance(block.ffn, MoE_v2) or isinstance(block.ffn, MoE_v3):
            counts = np.array(block.ffn.expert_counts[...])
            loads[i] = counts / counts.sum()
    return loads

def plot_moe_loads(loads, title):
    data = np.stack(list(loads.values()))
    fig, ax = plt.subplots(figsize = (8, 4))
    im = ax.imshow(data, cmap = "Blues", vmin = 0, vmax = 3 / data.shape[1], aspect = "auto")
    for (r, c), v in np.ndenumerate(data):
        ax.text(c, r, f"{v:.2f}", ha = "center", va = "center", fontsize = 8)
    ax.set_yticks(range(len(loads)), [f"layer {i}" for i in loads])
    ax.set_xlabel("Expert")
    ax.set_title(title)
    fig.colorbar(im, label = "Fraction of tokens")
    return fig
