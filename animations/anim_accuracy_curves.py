"""Accuracy curves revealed task by task (mean +/- std over seeds).

Input : the per-task CSV exports written by export_csv.py (committed in repro/results/, so no raw run files needed).
        When a variant appears in several CSVs, the FIRST file listed is used (so list the ablation CSV before s10).
Output: GIF for the README (+ optional MP4) and a static PNG of the final frame.

Run from lop/permuted_mnist:
    python repro/animations/anim_accuracy_curves.py --csv repro/results/s10_per_task_accuracy.csv --seeds 10 \
        --keys bp cbp --gif repro/results/s10_bp_vs_cbp.gif --png repro/results/s10_bp_vs_cbp_anim.png
    python repro/animations/anim_accuracy_curves.py --csv repro/results/abl4_per_task_accuracy.csv \
        repro/results/s10_per_task_accuracy.csv --seeds 5 --keys bp cbp cbp_random cbp_most_useful cbp_random_outgoing \
        --title "Ablation, replacement rate 1e-4" --gif repro/results/abl4_ablation.gif --png repro/results/abl4_ablation_anim.png
(--data file.npz with arrays (seeds, tasks) per method still works.)

--ddof 1 (default) = sample std, as in your results PDF; 0 = population std. State which one you used in the report.
The last-10-task mean shown in the legend is computed from the same arrays, so it matches the figure.
"""
import argparse, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None); ap.add_argument("--csv", nargs="+", default=None)
ap.add_argument("--seeds", type=int, default=None, help="use seeds 0..N-1 (default: all in the file)")
ap.add_argument("--keys", nargs="+", default=None)
ap.add_argument("--gif", default="accuracy_curves.gif"); ap.add_argument("--png", default="accuracy_curves.png")
ap.add_argument("--mp4", default=None); ap.add_argument("--fps", type=int, default=10)
ap.add_argument("--step", type=int, default=1, help="reveal this many tasks per frame")
ap.add_argument("--ddof", type=int, default=1); ap.add_argument("--last", type=int, default=10)
ap.add_argument("--title", default="Online Permuted MNIST"); ap.add_argument("--ymin", type=float, default=None)
a = ap.parse_args()

def from_csv(files, n):
    import csv
    got = {}
    for f in files:
        tab = {}
        for r in csv.DictReader(open(f)):
            tab.setdefault(r["variant"], {}).setdefault(int(r["seed"]), {})[int(r["task"])] = float(r["accuracy_percent"])
        for v, seeds in tab.items():
            if v in got: continue
            use = sorted(seeds)[:n] if n else sorted(seeds)
            T = min(len(seeds[s_]) for s_ in use)
            got[v] = np.array([[seeds[s_][t] for t in range(T)] for s_ in use]); print(f"{v}: seeds {use} from {f}")
    return got
if a.csv: d = from_csv(a.csv, a.seeds)
elif a.data: d = dict(np.load(a.data))
else: raise SystemExit("give --csv or --data")
if a.seeds and a.data: d = {k_: v[:a.seeds] for k_, v in d.items()}
keys = a.keys or list(d)
missing = [k_ for k_ in keys if k_ not in d]
if missing: raise SystemExit(f"not found: {missing}; available: {list(d)}")
fixed = {"bp": "#d62728", "cbp": "#1f77b4"}; tab = plt.get_cmap("tab10"); extra = iter([2, 4, 1, 6, 8, 9, 5, 7])   # skips tab10 blue/red so bp=red, cbp=blue stay unique
col = {k: fixed.get(k) or tab(next(extra)) for k in keys}
for k in keys:
    assert d[k].ndim == 2, f"{k}: expected (seeds, tasks), got {d[k].shape}"
mean = {k: d[k].mean(0) for k in keys}; std = {k: d[k].std(0, ddof=a.ddof) if d[k].shape[0] > 1 else np.zeros(d[k].shape[1]) for k in keys}
T = len(next(iter(mean.values()))); x = np.arange(1, T + 1)
lastm = {k: (d[k][:, -a.last:].mean(1).mean(), d[k][:, -a.last:].mean(1).std(ddof=a.ddof)) for k in keys}
lo = a.ymin if a.ymin is not None else np.floor(min((mean[k] - std[k]).min() for k in keys) / 5) * 5 - 2
hi = min(100, np.ceil(max((mean[k] + std[k]).max() for k in keys) / 2) * 2 + 1)

fig, ax = plt.subplots(figsize=(8, 4.6))
lines, bands, dots = {}, {}, {}
for k in keys:
    lab = f"{k}  (last {a.last}: {lastm[k][0]:.2f} ± {lastm[k][1]:.2f}, n={d[k].shape[0]})"
    lines[k], = ax.plot([], [], color=col[k], lw=2, label=lab, ls="--" if k == "cbp_no_bias_corr" else "-"); dots[k], = ax.plot([], [], "o", color=col[k])
ax.set_xlim(1, T); ax.set_ylim(lo, hi); ax.set_xlabel("task number"); ax.set_ylabel("accuracy on the task (%)")
ax.set_title(a.title + " – mean ± std over seeds"); ax.grid(alpha=.3); ax.legend(loc="lower right", fontsize=8)
readout = ax.text(0.02, 0.04, "", transform=ax.transAxes, fontsize=9, bbox=dict(fc="white", ec="0.8"))
fig.tight_layout()

def draw(n):
    for b in bands.values(): b.remove()
    bands.clear()
    for k in keys:
        lines[k].set_data(x[:n], mean[k][:n]); dots[k].set_data([x[n-1]], [mean[k][n-1]])
        bands[k] = ax.fill_between(x[:n], (mean[k]-std[k])[:n], (mean[k]+std[k])[:n], color=col[k], alpha=.2, lw=0)
    readout.set_text(f"task {n}: " + "   ".join(f"{k} {mean[k][n-1]:.1f}%" for k in keys))

frames = sorted(set(list(range(1, T + 1, a.step)) + [T]))
anim = FuncAnimation(fig, lambda i: draw(frames[i]), frames=len(frames), interval=1000 // a.fps)
anim.save(a.gif, writer=PillowWriter(fps=a.fps)); print("wrote", a.gif)
if a.mp4: anim.save(a.mp4, writer=FFMpegWriter(fps=a.fps)); print("wrote", a.mp4)
draw(T); fig.savefig(a.png, dpi=170); print("wrote", a.png)
