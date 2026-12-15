# Loss of plasticity on Online Permuted MNIST: seeded reproduction and ablation

This repository reproduces one result of Dohare et al., *Loss of plasticity in deep continual learning* (Nature 632, 768–774, 2024): **online accuracy over tasks on Online Permuted MNIST, backprop (BP) vs continual backprop (CBP)**. It also adds a four-variant ablation of CBP at two replacement rates, and a look inside the networks at how their hidden units behave over the tasks.

It does not reimplement the method. It runs the authors' public code ([shibhansh/loss-of-plasticity](https://github.com/shibhansh/loss-of-plasticity), MIT licence) as the reference implementation and adds:

- three small opt-in patches to that code: run seeding, an `ablation` switch, and per-unit activity logging;
- configs, run scripts, plotting scripts and animations for the experiments;
- the results: figures, animations, summary numbers and per-task accuracy for every run.

![BP vs CBP, revealed task by task](results/s10_bp_vs_cbp.gif)

## Exact reproducibility

On the same machine and software versions, and **with one thread (`OMP_NUM_THREADS=1`)**, a rerun reproduces a run exactly (verified: the same seed run twice on different days, and the unit-activity runs against `s10` seed 0). `launch_runs.sh` sets this for you. If you run `online_expr.py` directly without it, PyTorch may use several threads, and the same seed then gives slightly different numbers (about 0.1 points after one task in a test). On other hardware or PyTorch versions, results may also differ slightly.

## Setup

Tested on macOS (Apple M4, CPU only) with conda and Python 3.10. Any machine with Python 3.8–3.10 and the packages in `requirements.txt` should work.

```sh
git clone https://github.com/shibhansh/loss-of-plasticity
cd loss-of-plasticity
git checkout 3138c5556859e0e2918d40f113b40699b6575cfa
git clone https://github.com/HadiyaHashem/lop-permuted-mnist lop/permuted_mnist/repro

conda create -n lop python=3.10 -y
conda activate lop
python -m pip install -r lop/permuted_mnist/repro/requirements.txt
python -m pip install -e .
export PYTHONPATH=$(pwd)
```

The commit is the version of the official code these results were produced with. The official `install.sh` also installs reinforcement-learning packages that this experiment doesn't need, so it isn't used here. If `import lop` fails after `pip install -e .`, the `PYTHONPATH` line fixes it. Set it again in every new terminal.

Apply the patches, from the repository root:

```sh
python lop/permuted_mnist/repro/patches/patch_ablation.py
python lop/permuted_mnist/repro/patches/patch_seed.py
python lop/permuted_mnist/repro/patches/patch_activity_log.py
python -m py_compile lop/algos/gnt.py lop/algos/cbp.py lop/permuted_mnist/online_expr.py && echo OK
```

Each patch reports the files it changes and is safe to run twice. Configs without `seed`, `ablation` or `log_unit_activity` behave exactly as in the original code.

Download MNIST (about 200 MB, saved as `data/mnist_`):

```sh
cd lop/permuted_mnist
mkdir -p data
python load_mnist.py
```

## Reproducing the results

Every command below runs from `lop/permuted_mnist` with the `lop` environment active and `PYTHONPATH` set.

**1. Write the configs** (the committed `configs/` folder already holds them):
```sh
python repro/make_configs.py
```

**2. Prepare the seeded run files**, one experiment at a time:
```sh
sh repro/prepare_runs.sh s10
sh repro/prepare_runs.sh abl4
sh repro/prepare_runs.sh abl6
```
These create `runs/<tag>_<variant>/<seed>.json` and the output folders under `data/<tag>/`. The official `multi_param_expr.py` they call runs `rm -r --force` on the output folder. macOS's `rm` rejects that flag and prints an error that can be ignored. On Linux it deletes earlier results for that experiment.

**3. Launch** one experiment in the background, 6 runs at a time, one thread each:
```sh
sh repro/launch_runs.sh s10 6
```
Run it once per experiment, and start the next only after the previous one has finished. The runs keep going if the terminal closes, but pause while the machine sleeps; on a Mac, run `caffeinate -dims` in another terminal. Stop everything with `pkill -f online_expr.py`. The official code can't resume, so a stopped run starts again from task 0.

**4. Check progress:**
```sh
sh repro/check_runs.sh s10
```
An experiment is finished when every run shows `100 tasks done`, there are no tracebacks, and no training processes are left.

**5. Figures, summary numbers and CSV exports** (written to `repro/results/`):
```sh
python repro/plot_main.py --tag s10 --seeds 10 | tee repro/results/s10_summary.txt
python repro/plot_ablation.py --tag abl4 --rate 1e-4 | tee repro/results/abl4_summary.txt
python repro/plot_ablation.py --tag abl6 --rate 1e-6 | tee repro/results/abl6_summary.txt
python repro/export_csv.py --tag s10 --seeds 10
python repro/export_csv.py --tag abl4 --seeds 5
python repro/export_csv.py --tag abl6 --seeds 5
```
Numbers are the mean over seeds of each run's average online accuracy over tasks 91–100, ± the sample standard deviation across seeds. Shaded bands in the figures are ± 1 sample SD per task (the paper's figures shade ± 1 standard error).

**6. Unit activity** (two extra 100-task runs, about 40 minutes in parallel):
```sh
mkdir -p data/act
caffeinate -i sh -c 'OMP_NUM_THREADS=1 python online_expr.py -c repro/animations/configs/act_bp.json > data/act/bp.log 2>&1 & OMP_NUM_THREADS=1 python online_expr.py -c repro/animations/configs/act_cbp.json > data/act/cbp.log 2>&1 & wait'
python repro/animations/export_unit_activity.py data/act/bp_0  repro/results/act_bp_seed0.npz
python repro/animations/export_unit_activity.py data/act/cbp_0 repro/results/act_cbp_seed0.npz
python repro/animations/plot_unit_activity.py --bp repro/results/act_bp_seed0.npz --cbp repro/results/act_cbp_seed0.npz \
    --out repro/results/unit_activity_layers.png
```
(Drop `caffeinate -i` on Linux.) These are the `s10` seed-0 settings with logging switched on. The logging draws no random numbers, so their accuracies must equal `s10` seed 0 at every step, which they do.

**7. Animations:** see [Animations](#animations).

## Animations
### Ablation, replacement rate 1e-4

![Ablation, replacement rate 1e-4](results/abl4_ablation.gif)

### Ablation, replacement rate 1e-6

![Ablation, replacement rate 1e-6](results/abl6_ablation.gif)

### One CBP step on the real network

![One CBP step on the real network](results/cbp_step_real.gif)

### Unit activity, hidden layer 1

![Unit activity, hidden layer 1](results/unit_activity.gif)


```sh
# run from lop/permuted_mnist with the lop environment active and PYTHONPATH set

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

# unit activity (needs the act runs, step 6 above)
python repro/animations/anim_unit_heatmap.py --bp repro/results/act_bp_seed0.npz --cbp repro/results/act_cbp_seed0.npz \
    --layer 0 --png repro/results/unit_heatmap.png --gif repro/results/unit_activity.gif
```

## Repository layout

```
patches/patch_ablation.py          adds the optional "ablation" setting (3 files)
patches/patch_seed.py              makes online_expr.py honour a "seed" key
patches/patch_activity_log.py      optional per-unit activity logging ("log_unit_activity")
make_configs.py                    writes configs/ for s10, abl4, abl6
configs/                           the generated configs
add_seeds.py                       writes seed i into run file i
prepare_runs.sh                    configs -> seeded run files
launch_runs.sh                     background launch, N runs in parallel, one thread each
check_runs.sh                      progress, crashes, running processes
curves.py                          loads per-task accuracy from run files
plot_main.py                       BP vs CBP figure and summary
plot_ablation.py                   ablation figure and summary
export_csv.py                      per-task accuracy of every run as CSV
animations/anim_accuracy_curves.py accuracy curves revealed task by task (GIF), from the CSVs
animations/anim_cbp_real.py        one CBP step on the real seed-0 network (GIF)
animations/anim_unit_heatmap.py    unit activity heatmap and animation (layer 1)
animations/plot_unit_activity.py   unit activity, all three layers (figure)
animations/export_unit_activity.py run file -> small .npz for the unit-activity plots
animations/anim_cbp_step.py        the CBP step on a hand-made toy network (illustration only)
animations/configs/                configs for the two unit-activity runs
results/                           figures, animations, summaries, CSVs, activity .npz files
```

## Citation

```bibtex
@article{dohare2024loss,
  title   = {Loss of plasticity in deep continual learning},
  author  = {Dohare, Shibhansh and Hernandez-Garcia, J. Fernando and Lan, Qingfeng and Rahman, Parash and Mahmood, A. Rupam and Sutton, Richard S.},
  journal = {Nature},
  volume  = {632},
  number  = {8026},
  pages   = {768--774},
  year    = {2024},
  doi     = {10.1038/s41586-024-07711-7}
}
```

```
