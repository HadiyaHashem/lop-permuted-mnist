"""Opt-in patch: per-unit activity logging in lop/permuted_mnist/online_expr.py (for anim_unit_heatmap.py).

Run from the root of the official repository, after your seeding and ablation patches:
    python lop/permuted_mnist/repro/patches/patch_activity_log.py
It edits lop/permuted_mnist/online_expr.py in place (a backup is kept as online_expr.py.bak_activity).

What it adds: only if a config contains  "log_unit_activity": true , then at the start of every task, on the same 2,000
examples the official code already uses for ranks and dead units, it records for every hidden unit the fraction of
examples on which the unit is active (output > 0), and for CBP the unit's age. Saved in the run file as
'unit_active_frac' (tasks, layers, units) and 'unit_ages'. It draws no random numbers and does not touch training, so
a seeded run with logging gives the same accuracies as the same run without it. Configs without the key are unchanged.
"""
import pathlib, shutil, sys
p = pathlib.Path("lop/permuted_mnist/online_expr.py")
if not p.exists(): sys.exit("Run this from the root of the loss-of-plasticity repository.")
s = p.read_text()
if "unit_active_frac" in s: sys.exit("Already patched.")
edits = [
 ("    dead_neurons = torch.zeros((int(total_examples/rank_measure_period), num_hidden_layers), dtype=torch.float)\n",
  "    dead_neurons = torch.zeros((int(total_examples/rank_measure_period), num_hidden_layers), dtype=torch.float)\n"
  "    log_unit_activity = params.get('log_unit_activity', False)\n"
  "    unit_active_frac = torch.zeros((int(total_examples/rank_measure_period), num_hidden_layers, num_features), dtype=torch.float)\n"
  "    unit_ages = torch.zeros((int(total_examples/rank_measure_period), num_hidden_layers, num_features), dtype=torch.long)\n", 1),
 ("                    dead_neurons[new_idx][rep_layer_idx] = (m[rep_layer_idx].abs().sum(dim=0) == 0).sum()\n",
  "                    dead_neurons[new_idx][rep_layer_idx] = (m[rep_layer_idx].abs().sum(dim=0) == 0).sum()\n"
  "                    if log_unit_activity:\n"
  "                        unit_active_frac[new_idx][rep_layer_idx] = (m[rep_layer_idx] > 0).float().mean(dim=0).cpu()\n"
  "                        if agent_type == 'cbp' and getattr(learner, 'gnt', None) is not None:\n"
  "                            unit_ages[new_idx][rep_layer_idx] = learner.gnt.ages[rep_layer_idx].long().cpu()\n", 1),
 ("        'dead_neurons': dead_neurons.cpu(),\n",
  "        'dead_neurons': dead_neurons.cpu(),\n"
  "        **({'unit_active_frac': unit_active_frac.cpu(), 'unit_ages': unit_ages.cpu()} if log_unit_activity else {}),\n", 2),
]
for old, new, count in edits:
    n = s.count(old)
    if n == 0 or (count is not None and n != count):
        sys.exit(f"Could not find the expected line (found {n} times); paste online_expr.py into the chat:\n{old}")
    s = s.replace(old, new)
shutil.copy(p, str(p) + ".bak_activity"); p.write_text(s); print("patched", p)
