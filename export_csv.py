"""Export per-task accuracy of every run of an experiment to a small CSV.

The raw run files are about 100 MB each, too large for GitHub; the CSV holds
everything the figures need. Run from lop/permuted_mnist:

    python repro/export_csv.py --tag s10 --seeds 10
    python repro/export_csv.py --tag abl4 --seeds 5
    python repro/export_csv.py --tag abl6 --seeds 5

Writes repro/results/<tag>_per_task_accuracy.csv
"""
import argparse
import csv
from pathlib import Path

from curves import task_curve

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--seeds", type=int, required=True)
args = ap.parse_args()

out = Path(__file__).resolve().parent / "results" / f"{args.tag}_per_task_accuracy.csv"
out.parent.mkdir(exist_ok=True)
rows = [("experiment", "variant", "seed", "task", "accuracy_percent")]
for variant_dir in sorted(Path(f"data/{args.tag}").iterdir()):
    for seed in range(args.seeds):
        path = variant_dir / "0" / str(seed)
        if not path.exists():
            continue
        for t, v in enumerate(task_curve(path)):
            rows.append((args.tag, variant_dir.name, seed, t, round(float(v), 4)))
with open(out, "w", newline="") as f:
    csv.writer(f).writerows(rows)
print(f"wrote {len(rows) - 1} rows to {out}")
