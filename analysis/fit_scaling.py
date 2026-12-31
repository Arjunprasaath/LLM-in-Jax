import glob
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util import tensor_util

ROOT = Path(__file__).resolve().parent.parent        # repo root
LOG_DIR = ROOT / "src" / "logs"
OUT = ROOT / "analysis" / "plots" / "R6_scaling_fit.png"
OUT.parent.mkdir(parents = True, exist_ok = True)
TAGS = ["train_1/loss_avg", "eval_1/web_wiki_bpb", "eval_1/math_bpb"]

def active_params(embed_dim, num_transformer_blocks, d_ff, num_experts, top_k, expert_d_ff, vocab_size = 32000):
    n_moe = num_transformer_blocks - 2                         # sandwich: first and last block dense
    n_dense = num_transformer_blocks - n_moe
    emb = 2 * vocab_size * embed_dim                           # untied input + output embedding
    attn = 4 * embed_dim * embed_dim                           # q, k, v, o
    dense_ffn = 3 * embed_dim * d_ff                           # SwiGLU: gate, up, down
    moe_ffn = top_k * 3 * embed_dim * expert_d_ff + embed_dim * num_experts   # active experts + router
    return emb + num_transformer_blocks * attn + n_dense * dense_ffn + n_moe * moe_ffn

SIZES = {   # run prefix: active params (same configs as modal_train.py)
    "R6S_84M": active_params(512, 16, 1376, 16, 4, 352),
    "R6M_205M": active_params(768, 22, 2048, 16, 4, 512),
}
TARGETS = {"R6L": active_params(1024, 26, 2752, 16, 4, 688), "1B": 1.0e9}

def final_values(run):
    rows = []
    for d in glob.glob(f"{LOG_DIR}/tensorboard_64_{run}_lr*"):
        lr = float(d.split("_lr")[-1])
        ea = EventAccumulator(d, size_guidance = {"tensors": 0})
        ea.Reload()
        rows.append([lr] + [float(tensor_util.make_ndarray(ea.Tensors(t)[-1].tensor_proto)) for t in TAGS])
    return np.array(sorted(rows))

# 1. best LR and best value for each size and each metric (parabola in log LR)
best = {}   # (run, tag): (lr_opt, value_opt)
for run in SIZES:
    rows = final_values(run)
    for j, tag in enumerate(TAGS, start = 1):
        a, b, c = np.polyfit(np.log(rows[:, 0]), rows[:, j], 2)
        if a <= 0:
            print(f"WARNING {run} {tag}: minimum not bracketed")
        best[(run, tag)] = (np.exp(-b / (2 * a)), c - b * b / (4 * a))

# 2. straight lines in log-log: log(best LR) vs log(N), log(best value) vs log(N)
N = np.array(list(SIZES.values()))
print("active params:", {k: f"{v / 1e6:.1f}M" for k, v in {**SIZES, **TARGETS}.items()})
fits = {}
for tag in TAGS:
    lr_opt = np.array([best[(run, tag)][0] for run in SIZES])
    val_opt = np.array([best[(run, tag)][1] for run in SIZES])
    lr_line = np.polyfit(np.log(N), np.log(lr_opt), 1)
    val_line = np.polyfit(np.log(N), np.log(val_opt), 1)
    fits[tag] = (lr_line, val_line, lr_opt, val_opt)
    print(f"\n{tag}")
    for run, n, l, v in zip(SIZES, N, lr_opt, val_opt):
        print(f"  {run:10s} N={n / 1e6:6.1f}M  best LR {l:.2e}  best value {v:.4f}")
    print(f"  slopes: LR ~ N^{lr_line[0]:.3f}, value ~ N^{val_line[0]:.3f}")
    for name, n in TARGETS.items():
        print(f"  predict {name:4s} N={n / 1e6:6.1f}M  LR {np.exp(np.polyval(lr_line, np.log(n))):.2e}  value {np.exp(np.polyval(val_line, np.log(n))):.4f}")

# 3. plot: two log-log panels for the headline metric
tag = TAGS[0]
lr_line, val_line, lr_opt, val_opt = fits[tag]
BLUE, INK2, GRID = "#257de0", "#666666", "#e6e6e6"
x = np.geomspace(N.min() / 1.3, max(TARGETS.values()) * 1.3, 100)
fig, axes = plt.subplots(1, 2, figsize = (10, 4), dpi = 150)
for ax, line, y, label in [(axes[0], lr_line, lr_opt, "best LR"), (axes[1], val_line, val_opt, f"best {tag}")]:
    ax.plot(x, np.exp(np.polyval(line, np.log(x))), color = BLUE, ls = "--", alpha = 0.6)
    ax.scatter(N, y, s = 64, color = BLUE, edgecolor = "white", linewidth = 2, zorder = 3, label = "measured (R6S, R6M)")
    for name, n in TARGETS.items():
        p = np.exp(np.polyval(line, np.log(n)))
        ax.scatter([n], [p], s = 90, marker = "*", color = "#e0702a", zorder = 4)
        ax.annotate(f"{name}: {p:.3g}", (n, p), xytext = (6, 6), textcoords = "offset points", fontsize = 8, color = "#e0702a")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Active parameters (log)", color = INK2); ax.set_ylabel(f"{label} (log)", color = INK2)
    ax.grid(True, which = "both", color = GRID, lw = 0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon = False, fontsize = 8, labelcolor = INK2)
fig.suptitle("R6 scaling fit (star = prediction)", fontsize = 11)
fig.tight_layout()
fig.savefig(OUT)
print(f"\nsaved: {OUT}")