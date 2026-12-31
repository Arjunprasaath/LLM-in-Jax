import glob
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util import tensor_util

ROOT = Path(__file__).resolve().parent.parent        # repo root
LOG_DIR = ROOT / "src" / "logs"
RUNS = {"R6S_84M": "#257de0", "R6M_205M": "#e0702a"}   # run prefix: color
TAG = "train_1/loss_avg"          # or "eval_1/web_wiki_bpb", "eval_1/math_bpb"
OUT = ROOT / "analysis" / "plots" / "R6_lr_sweep.png"
OUT.parent.mkdir(parents = True, exist_ok = True)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
fig, ax = plt.subplots(figsize = (7, 4.5), dpi = 150)
all_lrs = set()

for i, (run, color) in enumerate(RUNS.items()):
    # read the final value of TAG for each LR run
    points = []
    for d in glob.glob(f"{LOG_DIR}/tensorboard_64_{run}_lr*"):
        lr = float(d.split("_lr")[-1])
        ea = EventAccumulator(d, size_guidance = {"tensors": 0})
        ea.Reload()
        final = float(tensor_util.make_ndarray(ea.Tensors(TAG)[-1].tensor_proto))
        points.append((lr, final))
    points.sort()
    lrs, losses = map(np.array, zip(*points))
    all_lrs.update(lrs)

    # parabola in log(lr): loss = a*x^2 + b*x + c
    a, b, c = np.polyfit(np.log(lrs), losses, 2)
    if a <= 0:
        print(f"WARNING {run}: parabola opens downward, the 'optimum' is a maximum (minimum not bracketed)")
    lr_opt = np.exp(-b / (2 * a))
    loss_opt = c - b * b / (4 * a)
    x_fit = np.geomspace(lrs.min() / 1.3, lrs.max() * 1.3, 200)
    y_fit = a * np.log(x_fit) ** 2 + b * np.log(x_fit) + c

    # plot this run
    ax.plot(x_fit, y_fit, color = color, lw = 1.5, ls = "--", alpha = 0.6)
    ax.scatter(lrs, losses, s = 64, color = color, edgecolor = "white", linewidth = 2, zorder = 3, label = run)
    ax.scatter([lr_opt], [loss_opt], s = 90, marker = "*", color = color, edgecolor = INK, linewidth = 0.6, zorder = 4)
    ax.annotate(f"{run}\nbest LR ≈ {lr_opt:.1e}\nloss ≈ {loss_opt:.4f}", (lr_opt, loss_opt),
                xytext = (12, 28 - 70 * i), textcoords = "offset points", fontsize = 8, color = color,
                arrowprops = dict(arrowstyle = "-", color = INK2, lw = 0.8))

    for lr, loss in points:
        print(f"{run} lr {lr:.0e}: {loss:.4f}")
    print(f"{run} fit: best LR {lr_opt:.2e}, loss {loss_opt:.4f}")

all_lrs = sorted(all_lrs)
ax.set_xscale("log")
ax.set_xticks(all_lrs)
ax.set_xticklabels([f"{lr:.0e}".replace("e-0", "e-") for lr in all_lrs])
ax.minorticks_off()
ax.set_xlabel("Learning rate (log scale)", color = INK2)
ax.set_ylabel(f"Final {TAG}", color = INK2)
ax.set_title("R6 LR sweep: final loss vs learning rate (dashed = parabola fit, star = fitted optimum)", color = INK, fontsize = 10, loc = "left")
ax.grid(True, color = GRID, lw = 0.8)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color(GRID)
ax.tick_params(colors = INK2, labelsize = 9)
ax.legend(frameon = False, fontsize = 8, labelcolor = INK2, loc = "upper left")
fig.tight_layout()
fig.savefig(OUT)
print(f"saved: {OUT}")
