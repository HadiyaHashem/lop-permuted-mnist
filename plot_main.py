"""Figure and summary for the main comparison: backprop vs continual backprop.

Run from lop/permuted_mnist:  python repro/plot_main.py --tag s10 --seeds 10
Writes repro/results/<tag>_bp_vs_cbp.png and prints the numbers for the table.
Online accuracy per task = mean accuracy over that task's 60,000 examples.
The band is +-1 sample standard deviation across seeds.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from curves import load_runs

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="s10")
ap.add_argument("--seeds", type=int, default=10)
args = ap.parse_args()

out_dir = Path(__file__).resolve().parent / "results"
out_dir.mkdir(exist_ok=True)

data = {}
plt.figure(figsize=(7, 4))
for name, d, col in [("Backprop", "bp", "C3"), ("Continual backprop", "cbp", "C0")]:
    m = load_runs(f"data/{args.tag}/{d}", args.seeds)
    data[d] = m
    mean, sd = m.mean(0), m.std(0, ddof=1)
    plt.plot(mean, color=col, label=name)
    plt.fill_between(range(m.shape[1]), mean - sd, mean + sd, color=col, alpha=0.2)
    first, last = m[:, :10].mean(1), m[:, -10:].mean(1)
    print(f"{name}: first 10 tasks {first.mean():.2f} +/- {first.std(ddof=1):.2f}   "
          f"last 10 tasks {last.mean():.2f} +/- {last.std(ddof=1):.2f}   (n={args.seeds}, sample SD)")
gap = data["cbp"][:, -10:].mean(1) - data["bp"][:, -10:].mean(1)
print(f"Paired gap (CBP - BP), last 10 tasks: {gap.mean():.2f} +/- {gap.std(ddof=1):.2f}; "
      f"min over seeds {gap.min():.2f}")
plt.xlabel("Task number")
plt.ylabel("Online accuracy (%)")
plt.legend()
plt.grid(axis="y")
out = out_dir / f"{args.tag}_bp_vs_cbp.png"
plt.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
