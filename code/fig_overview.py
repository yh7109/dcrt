"""Figure 1: pipeline schematic (left) and real p_hat(k|q) curves of an easy and a hard query (right)."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import dcrt as D  # noqa: E402
from analyze import AXIS, C, FIG, INK, INK2, MUTED  # noqa: E402
from run_experiments import COMPACT, load_config  # noqa: E402

ds, r, alpha = "scifact", "bge", 0.1
X, S, K, CW, parts, meta, rr, nr = load_config(ds, r, "hit")
cc = [i for i, c in enumerate(meta["cols"]) if c in COMPACT]
rng = np.random.default_rng(0)
perm = rng.permutation(len(K))
a, b = int(0.4 * len(K)), int(0.7 * len(K))
sp = D.Split(X, S, K, perm[:a], perm[a:b], perm[b:])
rm = D.RelModel(sp, rr, 0, cols=cc)
E = -D.take_at(D.envelope(rm.P_ca), K[sp.ca])
c = -D.conformal_quantile(E, alpha)
kh = D.prefix_from_envelope(D.envelope(rm.P_te), c)
cfk = int(D.conformal_quantile(K[sp.ca], alpha))
# pick a confidently easy and a hard covered test query
te = sp.te
easy = te[np.argmin(np.where(kh <= 2, -rm.P_te[:, 0], np.inf))]
hard_cands = np.where((kh >= 15) & (kh <= 40) & (K[te] > 5) & (K[te] <= kh))[0]
hard = te[hard_cands[np.argmax(kh[hard_cands])]] if len(hard_cands) else te[np.argmax(kh)]
pe, ph = rm.predict([easy])[0], rm.predict([hard])[0]

fig = plt.figure(figsize=(5.6, 5.0))
axl = fig.add_axes([0.0, 0.53, 1.0, 0.47])
axl.axis("off")
axl.set_xlim(-0.2, 10.2)
axl.set_ylim(0, 6)
boxes = [
    (0.0, 4.0, 2.5, 1.5, "Query $q$\n+ retriever or\nre-ranker\n(top-$N$ list)"),
    (3.0, 4.0, 3.0, 1.5, "Features\nquery-level QPP\n$\\mathbf{u}(q)$, rank-level\n$\\mathbf{v}_k(q)$"),
    (6.5, 4.0, 3.5, 1.5, "Monotone GBDT\n$\\hat p(k\\mid x)\\approx P(K^\\star{=}k\\mid X{=}x)$\nnon-increasing in $k$"),
    (6.5, 1.4, 3.5, 1.8, "Conformal calibration\non $n$ labelled queries:\n$\\hat\\tau$ (DCRT), or one $\\hat\\tau_b$\nper difficulty group\n(DCRT-M)"),
    (3.0, 1.4, 3.0, 1.8, "Cut-off $\\hat T(x)=\\max\\{1,$\n$|\\{k:\\hat p(k\\mid x)\\geq -\\hat\\tau\\}|\\}$\nwith guarantee\n$P(K^\\star\\leq \\hat T(x))\\geq 1-\\alpha$"),
    (0.0, 1.4, 2.5, 1.8, "LLM context:\ntop-$\\hat T(x)$\npassages"),
]
for x, y, w, h, t in boxes:
    axl.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                 fc="#f4f7fc", ec=C["blue"], lw=1.0))
    axl.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.6, color=INK, linespacing=1.25)
arrows = [((2.5, 4.75), (3.0, 4.75)), ((6.0, 4.75), (6.5, 4.75)), ((8.25, 4.0), (8.25, 3.2)),
          ((6.5, 2.3), (6.0, 2.3)), ((3.0, 2.3), (2.5, 2.3))]
for p0, p1 in arrows:
    axl.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, color=INK2, lw=1.0))
axl.text(-0.1, 0.55, "(a) DCRT pipeline", fontsize=8.5, color=INK, fontweight="bold")

ax = fig.add_axes([0.13, 0.07, 0.84, 0.36])
ks = np.arange(1, 51)
ax.plot(ks, pe[:50], color=C["blue"], lw=2, label=f"Easy query ($\\hat T$={int(kh[np.where(te == easy)[0][0]])})")
ax.plot(ks, ph[:50], color=C["orange"], lw=2, label=f"Hard query ($\\hat T$={int(kh[np.where(te == hard)[0][0]])})")
ax.axhline(c, color=INK2, lw=1, ls="--")
ax.text(50, c * 1.15, "calibrated threshold $-\\hat\\tau$", ha="right", va="bottom", fontsize=7.2, color=INK2)
ax.axvline(cfk, color=MUTED, lw=1, ls=":")
ax.text(cfk + 0.8, 0.15, f"CF-$k$ = {cfk}", fontsize=7.2, color=MUTED, rotation=90, va="center")  # empty band above the curves
for q, col in ((easy, C["blue"]), (hard, C["orange"])):
    kk = int(K[q])
    p = (pe if q == easy else ph)[kk - 1]
    ax.plot([kk], [p], "o", ms=5, mfc="white", mec=col, mew=1.5)
ax.plot([], [], "o", ms=5, mfc="white", mec=INK2, mew=1.5, ls="none", label="True stopping depth $K^\\star$")
ax.set_yscale("log")
ax.set_xlabel("Rank $k$")
ax.set_ylabel("$\\hat p(k\\mid x)$ (log scale)")
ax.legend(fontsize=7.2, loc="upper right")
ax.set_title("(b) Learned stopping-depth pmf (SciFact, BGE)", fontsize=8.5, loc="left", color=INK, fontweight="bold")
fig.savefig(FIG / "overview.pdf")
fig.savefig(FIG / "overview.png", dpi=200)
print("easy", easy, K[easy], "hard", hard, K[hard], "c", c, "cfk", cfk)
