"""Static figure: hidden-unit activity over tasks, backprop vs continual backprop, all three hidden layers (seed 0).

Input : the two .npz files from export_unit_activity.py. Output: one PNG for the report.
Run from lop/permuted_mnist:
    python repro/animations/plot_unit_activity.py --bp repro/results/act_bp_seed0.npz --cbp repro/results/act_cbp_seed0.npz \
        --out repro/results/unit_activity_layers.png
Definitions (activity measured on 2,000 examples of each new task, before training on it, as in the paper):
  dead unit      = output 0 on all 2,000 examples
  nearly silent  = output > 0 on fewer than 1 % of them
  re-initialised = CBP unit whose age at the start of task t is below 60,000 steps (reset at least once during task t-1)
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BP, CBP = "#d62728", "#1f77b4"          # same colours as the accuracy figures
STYLES = ["-", "--", ":"]               # hidden layers 1, 2, 3


def draw(bp_path, cbp_path, steps_per_task=60000):
    bp, cbp = np.load(bp_path), np.load(cbp_path)
    frac = {"Backprop": bp["active_frac"], "Continual backprop": cbp["active_frac"]}
    col = {"Backprop": BP, "Continual backprop": CBP}
    T, L, U = frac["Backprop"].shape
    task = np.arange(1, T + 1)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True)
    panels = [("Dead units (%)", lambda f: (f == 0).mean(2) * 100, "Backprop's units die"),
              ("Nearly silent units (%)\n(active on < 1 % of inputs)", lambda f: (f < 0.01).mean(2) * 100, "Most of backprop's units fall nearly silent"),
              ("Mean fraction of inputs\non which a unit is active", lambda f: f.mean(2), "Backprop's units fire less and less")]
    for ax, (ylab, fn, title) in zip([axs[0, 0], axs[0, 1], axs[1, 0]], panels):
        for name, f in frac.items():
            v = fn(f)
            for l in range(L):
                ax.plot(task, v[:, l], color=col[name], ls=STYLES[l], lw=1.1)
        ax.set_ylabel(ylab); ax.set_title(title, loc="left")
        ax.margins(x=0.02, y=0.04)
    ax = axs[1, 1]
    rep = (cbp["ages"][1:] < steps_per_task).sum(2)     # (T-1, L)
    for l in range(L):
        ax.plot(task[1:], rep[:, l], color=CBP, ls=STYLES[l], lw=1.1)
    ax.set_ylabel("Units re-initialised\nduring the previous task"); ax.set_ylim(0, U * 0.5)
    ax.set_title("CBP resets a minority of units each task", loc="left")
    for ax in axs[1]:
        ax.set_xlabel("Task (activity measured before training on it)")
    # one key for colour (method) and one for line style (layer)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=BP, lw=1.6, label="Backprop"), Line2D([], [], color=CBP, lw=1.6, label="Continual backprop")]
    h += [Line2D([], [], color="0.3", ls=s, lw=1.2, label=f"hidden layer {i + 1}") for i, s in enumerate(STYLES)]
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bp", required=True); ap.add_argument("--cbp", required=True)
    ap.add_argument("--out", default="repro/results/unit_activity_layers.png")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
    draw(a.bp, a.cbp).savefig(a.out); print("wrote", a.out)
