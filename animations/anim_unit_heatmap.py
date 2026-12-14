"""Hidden-unit activity over tasks, backprop vs continual backprop.

Input : two .npz files written by export_unit_activity.py (key 'active_frac', optional 'ages').
Output: a static figure for the PDF (heatmaps + dead-unit curve) and an animated GIF for the README.

    python repro/animations/anim_unit_heatmap.py --bp repro/results/act_bp_seed0.npz --cbp repro/results/act_cbp_seed0.npz \
        --layer 0 --png repro/results/unit_heatmap.png --gif repro/results/unit_activity.gif [--steps-per-task 60000] [--stride 1] [--fps 6]

Reading the plots: colour = fraction of the sample on which a unit is active (black = 0 = dead).
Green dots (if ages were logged) mark units re-initialised during the previous task.
"""
import argparse, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ap = argparse.ArgumentParser()
ap.add_argument("--bp", required=True); ap.add_argument("--cbp", required=True)
ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--png", default="unit_heatmap.png"); ap.add_argument("--gif", default="unit_activity.gif")
ap.add_argument("--fps", type=int, default=6); ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--steps-per-task", type=int, default=60000)
ap.add_argument("--bp-label", default="Backprop"); ap.add_argument("--cbp-label", default="Continual backprop")
a = ap.parse_args()

runs = {}
for lab, path in ((a.bp_label, a.bp), (a.cbp_label, a.cbp)):
    d = np.load(path)
    runs[lab] = dict(f=d["active_frac"][:, a.layer, :], ages=d["ages"][:, a.layer, :] if "ages" in d.files else None)
T, U = next(iter(runs.values()))["f"].shape
dead = {k: (v["f"] == 0).mean(1) * 100 for k, v in runs.items()}            # % dead units per task
colors = {a.bp_label: "#d62728", a.cbp_label: "#1f77b4"}

# ------------------------------- static figure for the PDF -------------------------------------------------
fig = plt.figure(figsize=(10, 6.2)); gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 1])
for c, (lab, v) in enumerate(runs.items()):
    ax = fig.add_subplot(gs[0, c])
    order = np.argsort(-v["f"].mean(0))                                      # same idea for both: most active units on top
    im = ax.imshow(v["f"][:, order].T, aspect="auto", cmap="magma", vmin=0, vmax=1, interpolation="nearest",
                   extent=[0, T, U, 0])
    ax.set_title(f"{lab}: {dead[lab][-1]:.0f}% dead units at the last task", fontsize=10)
    ax.set_xlabel("task"); ax.set_ylabel("hidden unit (sorted by mean activity)" if c == 0 else "")
cax = fig.add_axes([0.92, 0.55, 0.012, 0.33]); fig.colorbar(im, cax=cax, label="fraction of sample\nwhere unit is active")
ax = fig.add_subplot(gs[1, :])
for lab in runs: ax.plot(dead[lab], color=colors[lab], label=lab)
ax.set_xlabel("task"); ax.set_ylabel("dead units (%)"); ax.legend(); ax.grid(alpha=.3)
fig.suptitle(f"Hidden layer {a.layer}: unit activity over tasks (one run each)", fontsize=11)
fig.subplots_adjust(left=0.07, right=0.9, top=0.86, bottom=0.08, hspace=0.35, wspace=0.12)
fig.savefig(a.png, dpi=170); plt.close(fig); print("wrote", a.png)

# ------------------------------- animation ------------------------------------------------------------------
cols = int(np.ceil(np.sqrt(U))); rows = int(np.ceil(U / cols))
def grid(v):
    g = np.full(rows * cols, np.nan); g[:U] = v; return g.reshape(rows, cols)
cmap = plt.get_cmap("magma").copy(); cmap.set_bad("white")
fig = plt.figure(figsize=(9, 6)); gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1])
ims, dots, txts = {}, {}, {}
for c, (lab, v) in enumerate(runs.items()):
    ax = fig.add_subplot(gs[0, c]); ims[lab] = ax.imshow(grid(v["f"][0]), cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(lab, fontsize=10, color=colors[lab])
    txts[lab] = ax.text(0.5, -0.07, "", transform=ax.transAxes, ha="center", fontsize=9)
    dots[lab] = ax.scatter([], [], s=45, c="#2ca02c", edgecolors="white", linewidths=.8)
axl = fig.add_subplot(gs[1, :]); marks = {}
for lab in runs:
    axl.plot(dead[lab], color=colors[lab], label=lab, alpha=.9)
    marks[lab], = axl.plot([], [], "o", color=colors[lab])
axl.set_xlim(0, T - 1); axl.set_ylim(0, max(5, max(d.max() for d in dead.values()) * 1.1))
axl.set_xlabel("task"); axl.set_ylabel("dead units (%)"); axl.legend(loc="upper left"); axl.grid(alpha=.3)
fig.suptitle(f"Hidden layer {a.layer}: black = dead unit, bright = active"
             + ("   (green dot = re-initialised in the previous task, shown when few are)" if any(v["ages"] is not None for v in runs.values()) else ""), fontsize=9)
fig.subplots_adjust(left=0.08, right=0.97, top=0.9, bottom=0.1, hspace=0.35)
frames = list(range(0, T, a.stride))
def update(t):
    for lab, v in runs.items():
        ims[lab].set_data(grid(v["f"][t])); txts[lab].set_text(f"task {t}: {dead[lab][t]:.0f}% dead")
        if v["ages"] is not None and t > 0:
            idx = np.where(v["ages"][t] < a.steps_per_task)[0]
            few = len(idx) <= 0.3 * U                      # dots only help when few units were replaced
            dots[lab].set_offsets(np.c_[idx % cols, idx // cols] if (few and len(idx)) else np.empty((0, 2)))
            txts[lab].set_text(f"task {t}: {dead[lab][t]:.0f}% dead, {len(idx)}/{U} units re-initialised in the previous task")
        marks[lab].set_data([t], [dead[lab][t]])
FuncAnimation(fig, update, frames=frames, interval=1000 // a.fps).save(a.gif, writer=PillowWriter(fps=a.fps))
print("wrote", a.gif)
