"""Write the experiment configs used for the seeded runs into repro/configs/.

Run from lop/permuted_mnist:  python repro/make_configs.py

Experiments (all: Online Permuted MNIST, 100 tasks of 60,000 examples,
3 hidden layers of 100 ReLU units, plain SGD with step size 0.01, batch size 1):

    s10   main comparison: BP and CBP (replacement rate 1e-4), seeds 0-9
    abl4  CBP ablation at replacement rate 1e-4, seeds 0-4
    abl6  CBP ablation at replacement rate 1e-6, seeds 0-4

Each config's data_dir is relative to lop/permuted_mnist.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "configs"

BASE = {"num_tasks": 100, "use_gpu": 0, "to_log": True, "num_features": 100,
        "num_hidden_layers": 3, "opt": "sgd", "step_size": 0.01}


def bp(seeds):
    return {**BASE, "num_runs": seeds, "agent": "bp", "weight_decay": 0}


def cbp(seeds, rate):
    return {**BASE, "num_runs": seeds, "agent": "cbp", "accumulate": True,
            "util_type": "adaptable_contribution", "replacement_rate": rate,
            "decay_rate": 0.99, "mt": 100}


def ablation_set(seeds, rate, with_bias_variant):
    c = cbp(seeds, rate)
    out = {
        "cbp": c,
        "cbp_random": {**c, "util_type": "random"},
        "cbp_most_useful": {**c, "ablation": "replace_most_useful"},
        "cbp_random_outgoing": {**c, "ablation": "random_outgoing"},
    }
    if with_bias_variant:
        out["cbp_no_bias_corr"] = {**c, "ablation": "no_bias_correction"}
    return out


EXPERIMENTS = {
    "s10": {"bp": bp(10), "cbp": cbp(10, 1e-4)},
    "abl4": ablation_set(5, 1e-4, with_bias_variant=False),
    "abl6": ablation_set(5, 1e-6, with_bias_variant=True),
}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for tag, variants in EXPERIMENTS.items():
        for name, p in variants.items():
            p = {**p, "data_dir": f"data/{tag}/{name}/"}
            path = OUT / f"{tag}_{name}.json"
            path.write_text(json.dumps(p, indent=2) + "\n")
            print("wrote", path.relative_to(OUT.parent.parent))
