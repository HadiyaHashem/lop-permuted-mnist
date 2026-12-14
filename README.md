# Loss of plasticity on Online Permuted MNIST: seeded reproduction and ablation

This repository reproduces one result of Dohare et al., *Loss of plasticity in deep continual learning* (Nature 632, 768–774, 2024): **online accuracy over tasks on Continual Permuted MNIST, backprop (BP) vs continual backprop (CBP)**. It also adds a four-variant ablation of CBP at two replacement rates.

It does not reimplement the method. It runs the authors' public code ([shibhansh/loss-of-plasticity](https://github.com/shibhansh/loss-of-plasticity), MIT licence) as the reference implementation and adds:

- two small patches to that code: run seeding, and an optional `ablation` switch;
- configs, run scripts and plotting scripts for three seeded experiments;
- the results: figures, summary numbers and per-task accuracy for every run.

## Experiments

All runs use the same scaled-down setting: 100 permuted-MNIST tasks of 60,000 examples, seen one at a time (batch size 1, one pass), a network of 3 hidden layers × 100 ReLU units, and plain SGD with step size 0.01. CBP uses decay rate 0.99, maturity threshold 100 and the `adaptable_contribution` utility.

| Tag | What | Variants | Seeds | Runs |
|---|---|---|---|---|
| `s10` | Main comparison | BP, CBP (replacement rate 1e-4) | 0–9 | 20 |
| `abl4` | CBP ablation, rate 1e-4 | cbp, cbp_random, cbp_most_useful, cbp_random_outgoing | 0–4 | 20 |
| `abl6` | CBP ablation, rate 1e-6 | as `abl4`, plus cbp_no_bias_corr | 0–4 | 25 |

Ablation variants:

| Variant | Change from CBP |
|---|---|
| `cbp_random` | Replaces randomly chosen mature units (`"util_type": "random"`, no patch needed) |
| `cbp_most_useful` | Replaces the highest-utility mature units instead of the lowest |
| `cbp_random_outgoing` | New units get random outgoing weights instead of zero |
| `cbp_no_bias_corr` | Skips the next-layer bias adjustment on replacement |

The ablation plots use BP from `s10` (seeds 0–4) as the reference line, since it has identical seeds and settings.

**Seeding.** Run *i* uses seed *i* for Python, NumPy and PyTorch. So BP seed *i*, CBP seed *i* and every ablation variant's seed *i* start from the same initial weights and see the same sequence of task permutations. On the same machine and software versions, a rerun reproduces the run exactly (verified, see Results). On other hardware or PyTorch versions, results may differ slightly.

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

Apply the two patches, from the repository root:

```sh
python lop/permuted_mnist/repro/patches/patch_ablation.py
python lop/permuted_mnist/repro/patches/patch_seed.py
python -m py_compile lop/algos/gnt.py lop/algos/cbp.py lop/permuted_mnist/online_expr.py && echo OK
```

Each patch prints `patched:` for each file it changes, and is safe to run twice. Configs without `seed` or `ablation` behave exactly as in the original code.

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
Numbers are the mean over seeds of each run's average online accuracy over tasks 91–100, ± the sample standard deviation across seeds. Shaded bands in the figures are ± 1 sample SD per task.

**Compute.** On an Apple M4 (4 performance + 6 efficiency cores, CPU only), single runs measured about 4,500 iterations/s for BP and 2,500 for CBP, so one 100-task run (6 million steps) takes about 22 minutes for BP and 40 for CBP. With 6 runs in parallel, each run slows down; six runs finished in about an hour, so a 20-run experiment takes about 4–5 hours.

## Results

All numbers are mean ± sample SD across seeds of each run's average online accuracy over the given tasks.

**Main comparison (`s10`, 10 seeds).** BP loses about 8 points over 100 tasks, while CBP stays flat. CBP ends above BP on every seed. See `results/s10_bp_vs_cbp.png`.

| Method | Tasks 1–10 (%) | Tasks 91–100 (%) |
|---|---|---|
| BP | 91.41 ± 0.10 | 83.25 ± 0.64 |
| CBP (rate 1e-4) | 92.32 ± 0.07 | 92.28 ± 0.05 |

Paired gap, CBP minus BP over tasks 91–100, per seed: 9.03 ± 0.64 points (smallest over the 10 seeds: 7.90).

**Ablation (5 seeds, tasks 91–100).** BP is `s10` seeds 0–4. See `results/abl4_ablation.png` and `results/abl6_ablation.png`.

| Variant | Rate 1e-4 | vs CBP | Rate 1e-6 | vs CBP |
|---|---|---|---|---|
| bp | 83.30 ± 0.72 | −8.97 | 83.30 ± 0.72 | −7.65 |
| cbp | 92.27 ± 0.02 | — | 90.95 ± 0.06 | — |
| cbp_random | 86.83 ± 0.06 | −5.45 | 90.54 ± 0.20 | −0.41 |
| cbp_most_useful | 81.38 ± 0.27 | −10.90 | 89.07 ± 0.08 | −1.88 |
| cbp_random_outgoing | 91.56 ± 0.05 | −0.71 | 90.81 ± 0.13 | −0.14 |
| cbp_no_bias_corr | not run (no-op, see below) | — | 90.95 ± 0.06 | 0.00 |

Every CBP variant avoids the decay seen with BP, at both rates. The variants differ in the level they settle at. At rate 1e-4, replacing random or most-useful units costs 5.5 and 10.9 points against utility-based replacement, and random outgoing weights cost 0.7 points. At rate 1e-6, where about 100 times fewer units are replaced, each gap shrinks by a factor of 5–13 and the order stays the same. This is consistent with the cost of a replacement scheme growing with the number of units it replaces. The −0.14 at 1e-6 is about one SD and should be read as uncertain.

**Reproducibility check.** CBP seed 0 appears in both `s10` and `abl4` with identical settings. The two runs were made separately, on different days, and produced identical accuracy at every one of the 6 million steps, as well as identical rank, weight-magnitude and dead-unit statistics. The run files differ byte-for-byte only in serialization details. So the `abl4` CBP runs duplicate `s10` CBP seeds 0–4.

## Notes on the official code

Found while running it. Line numbers refer to the commit above.

- **The bias correction never takes effect.** `GnT.test_features` sets a replaced unit's running mean activation to zero (`lop/algos/gnt.py`, line 174). `gen_new_features` then adds `outgoing weight × mean activation` to the next layer's bias, which is always zero. A seeded one-task run at rate 1e-4 gave bit-identical accuracies with and without the correction, as did the 1e-6 experiment above. That is why `cbp_no_bias_corr` matches `cbp` exactly, and why it isn't run at 1e-4.
- **The maturity threshold is ignored.** `online_expr.py` reads it only if the config has a key `maturity_threshold`, then takes the value of `mt`. The configs contain only `mt`, so the default (100) is always used. Here that equals the configured value, so it makes no difference.
- **`accumulate` is hard-coded.** It is set to `True` for CBP in `online_expr.py`, so the config value has no effect.
- **No seeding, no resume.** The original code sets no seed, so runs aren't reproducible without `patches/patch_seed.py`. A stopped run restarts from task 0. Results are checkpointed every `num_tasks / 10` tasks.
- **macOS quirks.** `multi_param_expr.py` uses `rm -r --force` (GNU only) and a non-recursive `mkdir`. `prepare_runs.sh` creates the output folders itself.
- **README file name.** The official README calls the training script `expr.py`. It's actually `online_expr.py`.
- **CPU fallback.** The code only checks for CUDA, so on a Mac it runs on the CPU whatever `use_gpu` says.

## Repository layout

```
patches/patch_ablation.py   adds the optional "ablation" setting (3 files)
patches/patch_seed.py       makes online_expr.py honour a "seed" key
make_configs.py             writes configs/ for s10, abl4, abl6
configs/                    the generated configs
add_seeds.py                writes seed i into run file i
prepare_runs.sh             configs -> seeded run files
launch_runs.sh              background launch, N runs in parallel
check_runs.sh               progress, crashes, running processes
curves.py                   loads per-task accuracy from run files
plot_main.py                BP vs CBP figure and summary
plot_ablation.py            ablation figure and summary
export_csv.py               per-task accuracy of every run as CSV
results/                    figures, summaries, CSVs
```

## Acknowledgements

The training code, network and continual backprop implementation are by Dohare et al. ([MIT licence](https://github.com/shibhansh/loss-of-plasticity/blob/main/LICENSE)). The scripts in this repository were written with help from an AI assistant (Claude, Anthropic).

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
