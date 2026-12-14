"""Write a "seed" into every run config in the given folders.

The seed is the run index taken from data_file: run file i -> seed i.
Usage: python repro/add_seeds.py runs/s10_bp runs/s10_cbp
"""
import glob
import json
import sys

for folder in sys.argv[1:]:
    for f in sorted(glob.glob(f"{folder}/*.json")):
        p = json.load(open(f))
        p["seed"] = int(p["data_file"].rstrip("/").split("/")[-1])
        json.dump(p, open(f, "w"), indent=4)
        print(f, "seed", p["seed"])
