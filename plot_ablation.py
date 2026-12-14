"""Figure and summary for a CBP ablation experiment.

Run from lop/permuted_mnist:
    python repro/plot_ablation.py --tag abl4 --rate 1e-4
    python repro/plot_ablation.py --tag abl6 --rate 1e-6

The BP reference line comes from the main experiment (default data/s10/bp,
seeds 0..n-1), which uses the same seeds and settings. Writes
repro/results/<tag>_ablation.png and prints the last-10-task numbers.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from curves import load_runs

ORDER = ["cbp", "cbp_random", "cbp_most_useful", "cbp_random_outgoing", "cbp_no_bias_corr"]

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--rate", required=True, help="replacement rate, for the title")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--bp", default="data/s10/bp", help="folder holding the BP runs")
args = ap.parse_args()

out_dir = Path(__file__).resolve().parent / "results"
out_dir.mkdir(exist_ok=True)

runs = [("bp", args.bp)] + [(v, f"data/{args.tag}/{v}") for v in ORDER
                            if Path(f"data/{args.tag}/{v}/0/0").exists()]
ref = None
plt.figure(figsize=(8, 5))
for name, d in runs:
    m = load_runs(d, args.seeds)
    mean, sd = m.mean(0), m.std(0, ddof=1)
    plt.plot(mean, label=name, linestyle="--" if name == "cbp_no_bias_corr" else "-")
    plt.fill_between(range(m.shape[1]), mean - sd, mean + sd, alpha=0.2)
    last = m[:, -10:].mean(1)
    if name == "cbp":
        ref = last
    diff = "" if ref is None or name == "cbp" else f"   vs cbp {last.mean() - ref.mean():+.2f}"
    print(f"{name:22s} last 10 tasks: {last.mean():.2f} +/- {last.std(ddof=1):.2f}{diff}"
          f"   (n={args.seeds}, sample SD, from {d})")
plt.title(f"Replacement rate {args.rate}, seeds 0-{args.seeds - 1}")
plt.xlabel("Task number")
plt.ylabel("Online accuracy (%)")
plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
plt.grid(axis="y")
out = out_dir / f"{args.tag}_ablation.png"
plt.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
