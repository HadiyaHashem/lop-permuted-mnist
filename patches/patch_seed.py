"""Make online_expr.py honour an optional "seed" key in a run config.

Run from the root of the official repository (shibhansh/loss-of-plasticity):

    python lop/permuted_mnist/repro/patches/patch_seed.py

When a config contains "seed", Python's random, NumPy and PyTorch are seeded
with it before training. NumPy draws the task permutations; PyTorch draws the
initial weights and continual backprop's replacement weights. Seed i therefore
gives BP and CBP the same starting weights and the same task sequence.
Configs without "seed" run exactly as before. Safe to run twice.
"""
import sys

path = "lop/permuted_mnist/online_expr.py"
src = open(path).read()
if "params['seed']" in src:
    print("skip (already patched):", path)
    sys.exit(0)
old = "    online_expr(params)\n"
if src.count(old) != 1:
    sys.exit(f"ABORT: expected 1 match, found {src.count(old)}")
new = ("    if 'seed' in params:\n"
       "        import random, numpy, torch\n"
       "        random.seed(params['seed'])\n"
       "        numpy.random.seed(params['seed'])\n"
       "        torch.manual_seed(params['seed'])\n"
       "    online_expr(params)\n")
open(path, "w").write(src.replace(old, new))
print("patched:", path)
