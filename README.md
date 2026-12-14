# Loss of plasticity on Online Permuted MNIST: seeded reproduction and ablation

This repository reproduces one result of Dohare et al., *Loss of plasticity in deep continual learning* (Nature 632, 768–774, 2024): **online accuracy over tasks on Continual Permuted MNIST, backprop (BP) vs continual backprop (CBP)**. It also adds a four-variant ablation of CBP at two replacement rates.

It does not reimplement the method. It runs the authors' public code ([shibhansh/loss-of-plasticity](https://github.com/shibhansh/loss-of-plasticity), MIT licence) as the reference implementation and adds:

- two small patches to that code: run seeding, and an optional `ablation` switch;
- configs, run scripts and plotting scripts for three seeded experiments;
- the results: figures, summary numbers and per-task accuracy for every run.

There are three seeded experiments: `s10`, the main BP vs CBP comparison (10 seeds), and `abl4` and `abl6`, ablations of CBP at replacement rates 1e-4 and 1e-6 (5 seeds each). All use 100 tasks, 3 hidden layers of 100 units and SGD with step size 0.01. The settings, findings and notes on the official code are in the accompanying report.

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
