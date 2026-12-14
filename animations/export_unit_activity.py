"""Convert a run file made with "log_unit_activity": true into the small .npz read by anim_unit_heatmap.py.
Run from lop/permuted_mnist:
    python repro/animations/export_unit_activity.py data/act/bp_0  repro/results/act_bp_seed0.npz
    python repro/animations/export_unit_activity.py data/act/cbp_0 repro/results/act_cbp_seed0.npz
"""
import pickle, sys, numpy as np
src, dst = sys.argv[1], sys.argv[2]
with open(src, "rb") as f: d = pickle.load(f)
if "unit_active_frac" not in d:
    sys.exit("No unit_active_frac in this run: apply patches/patch_activity_log.py and rerun with \"log_unit_activity\": true")
frac = d["unit_active_frac"].numpy(); ages = d["unit_ages"].numpy()
done = len(frac)
if "accuracies" in d:                                     # keep only the tasks that actually ran
    acc = d["accuracies"].numpy(); per = len(acc) // len(frac); done = int(np.count_nonzero(acc.reshape(len(frac), per).any(1)))
out = {"active_frac": frac[:done].astype(np.float32)}
if ages.any(): out["ages"] = ages[:done]
np.savez_compressed(dst, **out); print("wrote", dst, {k: v.shape for k, v in out.items()})
