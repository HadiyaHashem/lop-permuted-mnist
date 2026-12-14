"""Animation of ONE continual-backpropagation (CBP) replacement step on a toy network.

Mechanism follows Dohare et al. (2024), Nature 632, 768-774 (Methods): contribution utility (eq. 1),
maturity threshold m, replacement of the lowest-utility MATURE unit, new input weights redrawn,
outgoing weights set to zero, utility and age reset.
All numbers are toy values chosen to illustrate the mechanism. They are NOT experimental data.

Run:  python anim_cbp_step.py          -> cbp_step.gif and cbp_step_keyframes.png
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation, PillowWriter

ETA, M = 0.99, 100                      # decay rate and maturity threshold (paper: 0.99 and 100 in the MNIST runs)
rng = np.random.default_rng(3)

# ---- toy network: 3 inputs -> 4 hidden ReLU units -> 2 outputs -------------------------------------------------
W1 = np.array([[0.9, -0.7, 0.2, 0.5], [0.4, 0.8, -0.3, 0.6], [-0.5, 0.3, 0.7, -0.4]])   # (in, hidden)
b1 = np.array([0.1, 0.0, 0.0, 0.0])
W2 = np.array([[0.9, -0.8], [0.6, 0.5], [0.05, -0.04], [0.0, 0.0]])                      # (hidden, out)
age = np.array([420, 310, 250, 40])     # unit 3 was replaced 40 steps ago: zero outgoing weights, not yet mature
relu = lambda z: np.maximum(z, 0)

# running-average utility, eq. (1): u <- eta*u + (1-eta) * |h| * sum_k |w_out|
u = np.zeros(4)
for _ in range(500):
    x = rng.normal(size=3)
    h = relu(x @ W1 + b1)
    u = ETA * u + (1 - ETA) * np.abs(h) * np.abs(W2).sum(axis=1)
x0 = np.array([1.0, 0.5, -0.3])
out = lambda W1_, W2_: relu(x0 @ W1_ + b1) @ W2_

eligible = age > M
r = int(np.argmin(np.where(eligible, u, np.inf)))        # lowest-utility mature unit
new_in = rng.uniform(-0.8, 0.8, size=3)                  # stands in for a fresh draw from the initial distribution
y_before = out(W1, W2)

# ---- build the sequence of states -----------------------------------------------------------------------------
S = []
def add(n, cap, W1_, W2_, u_, age_, prot=(), sel=None, new=None):
    for _ in range(n):
        S.append(dict(cap=cap, W1=W1_.copy(), W2=W2_.copy(), u=u_.copy(), age=age_.copy(), prot=set(prot), sel=sel, new=new))

prot = set(np.where(~eligible)[0])
add(8, "1. Every hidden unit has a utility: running average of |activation| x sum of |outgoing weights|", W1, W2, u, age)
add(8, f"2. Only units older than m = {M} steps are eligible. Unit 3 (age {age[3]}) is protected, although its utility is 0", W1, W2, u, age, prot=prot)
add(8, f"3. Among eligible units, pick the lowest utility: unit {r}", W1, W2, u, age, prot=prot, sel=r)
for t in np.linspace(0, 1, 14):
    W1n = W1.copy(); W1n[:, r] = (1 - t) * W1[:, r] + t * new_in
    add(1, f"4. Redraw unit {r}'s INPUT weights at random (as at initialization)", W1n, W2, u, age, prot=prot, sel=r)
W1new = W1n
for t in np.linspace(0, 1, 14):
    W2n = W2.copy(); W2n[r, :] = (1 - t) * W2[r, :]
    add(1, f"5. Set its OUTGOING weights to zero: the new unit cannot change the network's output yet", W1new, W2n, u, age, prot=prot, sel=r)
W2new = W2n
u2, age2 = u.copy(), age.copy(); u2[r] = 0; age2[r] = 0
y_after = out(W1new, W2new)
add(14, f"6. Reset utility and age of unit {r} to 0: protected for the next {M} steps. Output before {np.round(y_before,3)} -> after {np.round(y_after,3)}",
    W1new, W2new, u2, age2, prot=prot | {r}, new=r)

# ---- drawing ----------------------------------------------------------------------------------------------------
xs = {0: 0.0, 1: 1.0, 2: 2.0}
ys_in, ys_h, ys_out = [2.5, 1.5, 0.5], [3.0, 2.0, 1.0, 0.0], [2.5, 0.5]
def edge(ax, p, q, w):
    if abs(w) < 1e-6: ax.plot(*zip(p, q), color="#bbbbbb", lw=0.6, ls=":", zorder=1)
    else: ax.plot(*zip(p, q), color="#1f77b4" if w > 0 else "#d62728", lw=0.5 + 3.5 * min(abs(w), 1.0), alpha=0.75, zorder=1)
def draw(axn, axb, st):
    axn.clear(); axb.clear()
    for i in range(3):
        for j in range(4): edge(axn, (0, ys_in[i]), (1, ys_h[j]), st["W1"][i, j])
    for j in range(4):
        for k in range(2): edge(axn, (1, ys_h[j]), (2, ys_out[k]), st["W2"][j, k])
    for i, y in enumerate(ys_in): axn.add_patch(Circle((0, y), 0.17, fc="#eeeeee", ec="k", zorder=3)); axn.text(0, y, f"x{i}", ha="center", va="center", fontsize=8, zorder=4)
    for k, y in enumerate(ys_out): axn.add_patch(Circle((2, y), 0.17, fc="#eeeeee", ec="k", zorder=3)); axn.text(2, y, f"y{k}", ha="center", va="center", fontsize=8, zorder=4)
    cols = []
    for j, y in enumerate(ys_h):
        fc, ec, hatch, lw = "#f7f7f7", "k", None, 1.0
        if j in st["prot"]: fc, hatch = "#d9d9d9", "///"
        if st["sel"] == j: ec, lw = "#ff7f0e", 3.5
        if st["new"] == j: fc, ec, lw, hatch = "#c7e9c0", "#2ca02c", 3.0, "///"
        axn.add_patch(Circle((1, y), 0.22, fc=fc, ec=ec, lw=lw, hatch=hatch, zorder=3))
        axn.text(1, y, f"h{j}", ha="center", va="center", fontsize=9, weight="bold", zorder=4)
        axn.text(1.3, y + 0.28, f"age {int(st['age'][j])}", fontsize=7, va="center", color="#444444", bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9), zorder=5)
        cols.append("#c7e9c0" if st["new"] == j else "#ff7f0e" if st["sel"] == j else "#9ecae1")
    axn.set_xlim(-0.4, 2.7); axn.set_ylim(-0.6, 3.5); axn.set_aspect("equal"); axn.axis("off")
    axb.bar(range(4), st["u"], color=cols, ec="k"); axb.set_ylim(0, max(u) * 1.2)
    for j in range(4): axb.text(j, st["u"][j] + max(u) * 0.02, f"{st['u'][j]:.2f}", ha="center", fontsize=8)
    axb.set_xticks(range(4)); axb.set_xticklabels([f"h{j}" for j in range(4)]); axb.set_ylabel("utility"); axb.set_title("Utility per hidden unit (toy values)", fontsize=9)
fig, (axn, axb) = plt.subplots(1, 2, figsize=(9, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
cap = fig.text(0.5, 0.03, "", ha="center", fontsize=8.5)
fig.subplots_adjust(bottom=0.2, top=0.95, left=0.03, right=0.97)
import textwrap
def update(i):
    draw(axn, axb, S[i]); cap.set_text(textwrap.fill(S[i]["cap"], 105))
anim = FuncAnimation(fig, update, frames=len(S), interval=170)
anim.save("cbp_step.gif", writer=PillowWriter(fps=6))
# keyframes for the PDF (static): selection, after reinit of inputs, final
idx = [23, 37, len(S) - 1]
short = ["Pick the lowest-utility eligible unit", "Redraw its input weights", "Zero outgoing weights; reset age and utility"]
kf, kax = plt.subplots(2, 3, figsize=(12, 6.4), gridspec_kw=dict(height_ratios=[1.35, 1]))
for c, i in enumerate(idx):
    draw(kax[0, c], kax[1, c], S[i]); kax[0, c].set_title(f"{c+1}. " + short[c], fontsize=9)
kf.tight_layout(); kf.savefig("cbp_step_keyframes.png", dpi=170)
print("selected unit:", r, "| utilities:", np.round(u, 3), "| ages:", age, "| output before/after:", np.round(y_before, 3), np.round(y_after, 3))
