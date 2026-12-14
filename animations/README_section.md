## Animations

Made by the scripts in `animations/` from this repository's own runs and data. Nothing is copied from the paper.

| File (in `results/`) | Shows | Script | Needs |
|---|---|---|---|
| `s10_bp_vs_cbp.gif` | BP vs CBP accuracy, mean ± 1 sample SD over seeds 0–9, revealed task by task | `anim_accuracy_curves.py` | `results/s10_per_task_accuracy.csv` |
| `abl4_ablation.gif`, `abl6_ablation.gif` | The ablation variants, seeds 0–4 | `anim_accuracy_curves.py` | ablation CSV + s10 CSV (for BP) |
| `cbp_step_real.gif` | One CBP replacement in hidden layer 0 of the seed-0 CBP network after 3 tasks: real utilities and ages, the chosen units' incoming weights before/after (28×28), outgoing weights set to 0, measured change in output | `anim_cbp_real.py` | `data/mnist_` |
| `unit_activity.gif`, `unit_heatmap.png` | Fraction of inputs on which each hidden unit is active, task by task, BP vs CBP (seed 0); black = dead | `anim_unit_heatmap.py` | two extra 100-task runs with activity logging |
| `cbp_step.gif` | The same CBP step on a hand-made 3-4-2 network, illustrative numbers only | `anim_cbp_step.py` | nothing |

![BP vs CBP](results/s10_bp_vs_cbp.gif)
![One CBP step](results/cbp_step_real.gif)
![Unit activity](results/unit_activity.gif)

Run from `lop/permuted_mnist`, with the environment and `PYTHONPATH` set as above:

```sh
# accuracy curves (from the committed CSVs; seconds)
python repro/animations/anim_accuracy_curves.py --csv repro/results/s10_per_task_accuracy.csv --seeds 10 --keys bp cbp \
    --gif repro/results/s10_bp_vs_cbp.gif --png repro/results/s10_bp_vs_cbp_anim.png
python repro/animations/anim_accuracy_curves.py --csv repro/results/abl4_per_task_accuracy.csv repro/results/s10_per_task_accuracy.csv \
    --seeds 5 --keys bp cbp cbp_random cbp_most_useful cbp_random_outgoing --title "Ablation, replacement rate 1e-4" \
    --gif repro/results/abl4_ablation.gif --png repro/results/abl4_ablation_anim.png
python repro/animations/anim_accuracy_curves.py --csv repro/results/abl6_per_task_accuracy.csv repro/results/s10_per_task_accuracy.csv \
    --seeds 5 --keys bp cbp cbp_random cbp_most_useful cbp_random_outgoing cbp_no_bias_corr --title "Ablation, replacement rate 1e-6" \
    --gif repro/results/abl6_ablation.gif --png repro/results/abl6_ablation_anim.png

# one CBP step on the real network (about 2 minutes)
python repro/animations/anim_cbp_real.py --tasks 3 --layer 0 --n-replace 6 --check-csv repro/results/s10_per_task_accuracy.csv

# unit activity: two seeded 100-task runs with logging (about 1 hour), then the animation
(cd ../../ && python lop/permuted_mnist/repro/patches/patch_activity_log.py)   # once; the patch runs from the repository root
mkdir -p data/act
OMP_NUM_THREADS=1 python online_expr.py -c repro/animations/configs/act_bp.json  > data/act/bp.log  2>&1 &
OMP_NUM_THREADS=1 python online_expr.py -c repro/animations/configs/act_cbp.json > data/act/cbp.log 2>&1 &
wait
python repro/animations/export_unit_activity.py data/act/bp_0  repro/results/act_bp_seed0.npz
python repro/animations/export_unit_activity.py data/act/cbp_0 repro/results/act_cbp_seed0.npz
python repro/animations/anim_unit_heatmap.py --bp repro/results/act_bp_seed0.npz --cbp repro/results/act_cbp_seed0.npz \
    --layer 0 --png repro/results/unit_heatmap.png --gif repro/results/unit_activity.gif
```

`anim_cbp_real.py` repeats the seeded CBP run's random draws in the same order and runs on one thread like the runs, so it
retraces `s10` CBP seed 0 exactly; `--check-csv` prints its per-task accuracy next to the run's. The activity-logging patch
is opt-in (`"log_unit_activity": true`) and draws no random numbers: a logged run gives bit-identical accuracies and ranks
to the same seed without logging (checked on a 2-task test), so the logged runs are `s10` seed 0 again with extra output.
