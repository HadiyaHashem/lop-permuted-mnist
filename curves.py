"""Load per-task online accuracy curves from the official code's run files."""
import pickle

import numpy as np

EXAMPLES_PER_TASK = 60000


def task_curve(path):
    """Accuracy (%) per task for one run, cut to the tasks completed so far."""
    with open(path, "rb") as f:
        a = pickle.load(f)["accuracies"].numpy() * 100
    c = a[: len(a) // EXAMPLES_PER_TASK * EXAMPLES_PER_TASK].reshape(-1, EXAMPLES_PER_TASK).mean(1)
    done = np.nonzero(c)[0]
    return c[: done.max() + 1] if len(done) else c[:0]


def load_runs(folder, seeds):
    """Array of shape (seeds, tasks) for runs folder/0/0 .. folder/0/<seeds-1>."""
    cs = [task_curve(f"{folder}/0/{i}") for i in range(seeds)]
    k = min(len(c) for c in cs)
    return np.array([c[:k] for c in cs])
