"""One continual-backprop step, shown on a network trained on Online Permuted MNIST with the OFFICIAL code.

Run from lop/permuted_mnist (lop environment active, PYTHONPATH set, MNIST downloaded as data/mnist_):
    python repro/animations/anim_cbp_real.py --tasks 3 --layer 0 --n-replace 6

What it does
  1. Rebuilds exactly what online_expr.py does for a seeded CBP run: seed -> DeepFFNN (784-100x3-10) -> ContinualBackprop
     (SGD 0.01, rate 1e-4, decay 0.99, maturity 100, adaptable_contribution, accumulate) -> the same permutation and
     shuffling calls per task. It trains for --tasks tasks of --steps-per-task examples. With the defaults
     (seed 0, 60,000 steps per task) it should end in the same state as your s10 CBP seed-0 run at the start of task
     --tasks + 1. To check, compare the per-task accuracies it prints with results/s10_per_task_accuracy.csv
     (variant cbp, seed 0); pass --check-csv to do it automatically.
  2. Reads the real state of CBP's generate-and-test object (gnt): each unit's bias-corrected utility and age.
  3. Animates one replacement of the --n-replace lowest-utility mature units of one hidden layer, the way
     gnt.gen_new_features does it: incoming weights redrawn from U(-b, b) with gnt.bounds, bias 0, outgoing weights 0
     (the next-layer bias adjustment is a no-op in the official code, so it is not applied).
     In the real run CBP replaces about one unit of this layer every ~1/(rate x mature units) steps; here several
     are shown together for illustration. The caption says so.
  4. Measures on the MNIST test set (with the current task's permutation) how much the output changes.
Every number in the figure comes from this run. Nothing is typed in by hand.
--synthetic replaces MNIST by random FAKE data (pipeline test only, never for the report).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")       # your runs use one thread; float results depend on it
import argparse, csv, io, math, pickle, random, textwrap
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.animation import FuncAnimation, PillowWriter
from torch.nn.functional import softmax
from lop.nets.deep_ffnn import DeepFFNN
from lop.algos.cbp import ContinualBackprop

ap = argparse.ArgumentParser()
ap.add_argument("--mnist", default="data/mnist_"); ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tasks", type=int, default=3)
ap.add_argument("--steps-per-task", type=int, default=60000)
ap.add_argument("--step-size", type=float, default=0.01); ap.add_argument("--rate", type=float, default=1e-4)
ap.add_argument("--decay", type=float, default=0.99); ap.add_argument("--maturity", type=int, default=100)
ap.add_argument("--width", type=int, default=100); ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--layer", type=int, default=0); ap.add_argument("--n-replace", type=int, default=6)
ap.add_argument("--check-csv", default=None, help="results/s10_per_task_accuracy.csv to compare per-task accuracy")
ap.add_argument("--gif", default="repro/results/cbp_step_real.gif"); ap.add_argument("--png", default="repro/results/cbp_step_real_keyframes.png")
ap.add_argument("--fps", type=int, default=6)
a = ap.parse_args()
torch.set_num_threads(1)

# ----------------------------- same order of random draws as the seeded online_expr.py -----------------------
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
net = DeepFFNN(input_size=784, num_features=a.width, num_outputs=10, num_hidden_layers=a.layers)
learner = ContinualBackprop(net=net, step_size=a.step_size, opt="sgd", loss="nll", replacement_rate=a.rate,
                            maturity_threshold=a.maturity, decay_rate=a.decay, util_type="adaptable_contribution",
                            accumulate=True, device="cpu")
if a.synthetic:
    print("*** SYNTHETIC FAKE DATA: pipeline test only, never use in the report ***")
    g = torch.Generator().manual_seed(123); w = torch.randn(784, 10, generator=g)
    x = torch.rand(60000, 784, generator=g) * (torch.rand(1, 784, generator=g) > .6); y = (x @ w).argmax(1)
    x_test = torch.rand(2000, 784, generator=g) * (x[0] > -1); y_test = (x_test @ w).argmax(1)
else:
    with open(a.mnist, "rb") as f: x, y, x_test, y_test = pickle.load(f)
perm_total = torch.arange(784); accs = []
for task in range(a.tasks):
    p = np.random.permutation(784); x = x[:, p]; perm_total = perm_total[p]
    d = np.random.permutation(60000); x, y = x[d], y[d]
    correct = 0
    for s in range(a.steps_per_task):
        i = s % 60000
        loss, out = learner.learn(x=x[i:i + 1], target=y[i:i + 1])
        correct += int(softmax(out, dim=1).argmax(1).item() == y[i].item())
    accs.append(100 * correct / a.steps_per_task); print(f"task {task}: online accuracy {accs[-1]:.4f}%")
if a.check_csv:
    ref = {int(r["task"]): float(r["accuracy_percent"]) for r in csv.DictReader(open(a.check_csv))
           if r["variant"] == "cbp" and int(r["seed"]) == a.seed}
    for t, v in enumerate(accs):
        print(f"task {t}: this script {v:.4f}%   your run {ref.get(t, float('nan')):.4f}%   diff {v - ref.get(t, float('nan')):+.4f}")

# ----------------------------- real CBP state of one layer ---------------------------------------------------
gnt, l = learner.gnt, a.layer; assert 0 <= l < a.layers
U = gnt.bias_corrected_util[l].detach().clone(); A = gnt.ages[l].detach().clone().long(); nU = len(U)
mature = A > a.maturity; cand = torch.where(mature)[0]
chosen = cand[torch.argsort(U[cand])[:a.n_replace]].tolist(); k = len(chosen)
lin, nxt = gnt.net[l * 2], gnt.net[l * 2 + 2]; b = gnt.bounds[l]
X_ev = x_test[:, perm_total]; Y_ev = y_test
with torch.no_grad():
    out_b, feats = net.predict(X_ev); acc_b = (out_b.argmax(1) == Y_ev).float().mean().item() * 100
    act_frac = (feats[l][:, chosen] > 0).float().mean().item() * 100
    W_in_old = lin.weight.data.clone(); W_out_old = nxt.weight.data.clone()
    W_in_new = W_in_old.clone(); W_in_new[chosen] = torch.empty(k, lin.in_features).uniform_(-b, b)
    lin.weight.data.copy_(W_in_new); lin.bias.data[chosen] = 0; nxt.weight.data[:, chosen] = 0
    out_a, _ = net.predict(X_ev); acc_a = (out_a.argmax(1) == Y_ev).float().mean().item() * 100
dlogit = (out_a - out_b).abs().mean().item(); scale = out_b.abs().mean().item()
every = 1 / (a.rate * int(mature.sum())) if int(mature.sum()) else float("inf")
print(f"layer {l}: units {chosen}, utilities {[round(U[u].item(), 5) for u in chosen]}, ages {[A[u].item() for u in chosen]}")
print(f"mature {int(mature.sum())}/{nU}; chosen units active on {act_frac:.1f}% of test inputs; "
      f"mean|dlogit| {dlogit:.4f} (mean|logit| {scale:.3f}); test acc {acc_b:.2f}% -> {acc_a:.2f}%")

# ----------------------------- drawing ------------------------------------------------------------------------
side = int(round(math.sqrt(lin.in_features))); square = side * side == lin.in_features
def img(w): return w.reshape(side, side).numpy() if square else w[None, :].numpy()
order = np.argsort(-U.numpy()); pos = {u: r for r, u in enumerate(order)}; cpos = [pos[u] for u in chosen]
fake = "   [FAKE DATA - pipeline test]" if a.synthetic else ""
fig = plt.figure(figsize=(11, 6.4))
gs = fig.add_gridspec(3, k, height_ratios=[1.2, 1.0, 0.9], top=0.9, bottom=0.17, hspace=0.75, wspace=0.12, left=0.06, right=0.98)
axb = fig.add_subplot(gs[0, :]); base = ["#9ecae1" if mature[u] else "#bdbdbd" for u in order]
bars = axb.bar(range(nU), U.numpy()[order], color=base); axb.set_xlim(-1, nU)
mk, = axb.plot([], [], "v", color="#2ca02c", ms=9, clip_on=False)
axb.set_ylabel("utility\n(bias-corrected)"); axb.set_xlabel(f"the {nU} units of hidden layer {l}, sorted by utility (grey = younger than the maturity threshold)")
imgs, axi = [], []
for j, u in enumerate(chosen):
    ax = fig.add_subplot(gs[1, j]); imgs.append(ax.imshow(img(W_in_old[u]), cmap="RdBu_r", vmin=-b, vmax=b, aspect="equal" if square else "auto"))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"unit {u} (age {A[u].item()})", fontsize=8); axi.append(ax)
axi[0].set_ylabel("incoming\nweights", fontsize=8)
axo = fig.add_subplot(gs[2, :]); outn = W_out_old[:, chosen].abs().sum(0).numpy(); ob = axo.bar(np.arange(k), outn, color="#fd8d3c")
axo.set_xticks(np.arange(k)); axo.set_xticklabels([f"unit {u}" for u in chosen], fontsize=8)
axo.set_ylabel("sum |outgoing w|", fontsize=8); axo.set_ylim(0, outn.max() * 1.25 if outn.max() > 0 else 1)
cap = fig.text(0.5, 0.05, "", ha="center", va="center", fontsize=9.5)
fig.suptitle(f"One CBP step on the network after {a.tasks} permuted-MNIST tasks (official code, seed {a.seed}, hidden layer {l}){fake}", fontsize=10)
caps = [
 f"1. Each unit's utility: running average (decay {a.decay}) of |activation - its mean| x mean|outgoing w| / mean|incoming w| (the code's 'adaptable contribution').",
 f"2. Only units older than the maturity threshold ({a.maturity} steps) may be replaced: {int(mature.sum())} of {nU} here (grey bars are protected).",
 f"3. Pick the {k} lowest-utility mature units (green). They fire on {act_frac:.1f}% of test inputs. In the run, about one unit of this layer is replaced every ~{every:.0f} steps; {k} are shown together here.",
 f"4. Redraw their incoming weights from the initial distribution U(-{b:.3f}, {b:.3f}) (before -> after).",
 "5. Set their outgoing weights to 0 and reset their age and utility, so they restart fresh and protected.",
 f"6. Effect on {len(Y_ev)} test inputs: mean |change in logits| {dlogit:.4f} (mean |logit| {scale:.2f}); accuracy {acc_b:.2f}% -> {acc_a:.2f}%.",
]
sched = [(0, 3), (1, 3), (2, 4), (3, 8), (4, 6), (5, 6)]
frames = [(c, f / max(n - 1, 1)) for c, n in sched for f in range(n)]
def draw(fi):
    c, p = frames[fi]; cap.set_text(textwrap.fill(caps[c], 140))
    for r, (bar, col) in enumerate(zip(bars, base)): bar.set_color("#2ca02c" if c >= 2 and r in cpos else col)
    mk.set_data(cpos if c >= 2 else [], [U.max().item() * 0.04] * len(cpos) if c >= 2 else [])
    mix = p if c == 3 else (1.0 if c > 3 else 0.0)
    for j, u in enumerate(chosen):
        imgs[j].set_data(img((1 - mix) * W_in_old[u] + mix * W_in_new[u]))
        for sp in axi[j].spines.values(): sp.set_edgecolor("#2ca02c" if c >= 2 else "black"); sp.set_linewidth(2.5 if c >= 2 else 0.8)
    shrink = p if c == 4 else (1.0 if c > 4 else 0.0)
    for j, bar in enumerate(ob): bar.set_height(outn[j] * (1 - shrink))
FuncAnimation(fig, draw, frames=len(frames), interval=1000 // a.fps).save(a.gif, writer=PillowWriter(fps=a.fps)); print("wrote", a.gif)
tiles = []
for c, p in [(2, 0.0), (3, 1.0), (5, 1.0)]:
    draw(frames.index((c, p))); buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110); buf.seek(0); tiles.append(mpimg.imread(buf))
kf = plt.figure(figsize=(11, 6.4 * 3))
for r, t_ in enumerate(tiles):
    ax = kf.add_subplot(3, 1, r + 1); ax.imshow(t_); ax.axis("off")
kf.subplots_adjust(0, 0, 1, 1, 0, 0); kf.savefig(a.png, dpi=110); print("wrote", a.png)
