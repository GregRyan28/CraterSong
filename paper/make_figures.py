"""Rebuild the paper's figures and print its main numbers.

Run from the repository root: python paper/make_figures.py
"""
from pathlib import Path
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, ".")
from cratersong import Air, Crater, DepthFinder, response

HERE = Path(__file__).parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, INK, MUTE, GRID = "#2a78d6", "#d95926", "#1a1a19", "#5e5e5a", "#e4e4e0"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTE,
    "ytick.color": MUTE, "axes.linewidth": .7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "legend.frameon": True, "legend.edgecolor": "none", "legend.framealpha": 1, "legend.borderpad": .2, "legend.fontsize": 8, "savefig.dpi": 300, "savefig.bbox": "tight"})
read = lambda p: np.loadtxt(p, delimiter=",", skiprows=1)
letter = lambda a, s: a.text(-.02, 1.05, s, transform=a.transAxes, fontweight="bold", fontsize=11, ha="right")
v = read("examples/villarrica_profile.csv")

# Figure 1: Villarrica, shape and pitch at each depth
fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3), gridspec_kw=dict(width_ratios=(1, 1.5), wspace=.35))
a.fill_betweenx(v[:, 0], -v[:, 1], v[:, 1], color="#dbe8f7", lw=0)
for s in (-1, 1):
    a.plot(s * v[:, 1], v[:, 0], color=INK, lw=1.2)
a.set(ylim=(200, 0), xlim=(-125, 125), xlabel="Distance from axis (m)", ylabel="Depth below rim (m)")
a.axhspan(60, 160, color=ORANGE, alpha=.13, lw=0)
a.text(38, 110, "lava depths\ntested", ha="left", va="center", fontsize=7.5, color=MUTE)
letter(a, "A")
air = Air(340**2 / (1.4 * 287) - 273.15)
d, D = read("tests/data/cres_villarrica.csv"), np.array([60, 80, 100, 120, 140, 160])
sim = np.array([.86, .94, .88, .80, .69, .605])
puff = 1 / (1 + (2 * np.pi * d[:, 0] * .3) ** 2)
top = lambda y: d[(y * puff).argmax(), 0]
V = Crater(v[:, 0], v[:, 1], None, air)
cres = np.array([top(d[:, i]) for i in range(1, 7)])
new = np.array([top(abs(response(V.with_floor(z), d[:, 0], air=air))) for z in D])
b.plot(D, cres, "--s", color=ORANGE, lw=1.6, ms=5, label="CRes (plane waves)")
b.plot(D, new, "-", color=BLUE, lw=1.8, label="multimodal (this study)")
b.plot(D, sim, "o", color=INK, ms=5, label="wave simulation")
b.set(xlabel="Lava depth below rim (m)", ylabel="Peak frequency (Hz)", ylim=(.5, 1.25))
b.grid(axis="y", color=GRID, lw=.6); b.legend(loc="upper right"); letter(b, "B")
fig.savefig(OUT / "figure1.png"); plt.close(fig)
print("Fig 1 error %, CRes", np.round(100 * (cres / sim - 1)), "multimodal", np.round(100 * (new / sim - 1), 1))

# Figure 2: peak-frequency error for nine shapes at six depths
e = read("tests/data/error_map.csv")
key, keep = set(), []
for i, (sh, wall, z) in enumerate(e[:, :3]):           # lava above the shaft: shapes with one wall slope coincide
    h = (1 - sh) * np.tan(np.radians(wall))
    k = (wall, z, "slope" if z <= h + 1e-3 else sh)
    keep.append(k not in key); key.add(k)
e = e[np.array(keep)]
tie = np.abs(e[:, 4]) > .4
print("Fig 2:", len(e), "distinct combinations,", tie.sum(), "with two near-equal peaks left out")
e = e[~tie]
fig, a = plt.subplots(figsize=(4.6, 3))
R = np.unique(e[:, 2]); x = np.arange(len(R))
for k, col, m, name, dx in ((5, ORANGE, "s", "plane waves", -.13), (4, BLUE, "o", "multimodal (this study)", .13)):
    for i, r in enumerate(R):
        y = 100 * np.abs(e[e[:, 2] == r, k])
        a.plot(np.full(len(y), i + dx), y, m, color=col, ms=4.5, mec="white", mew=.5, label=name if i == 0 else None)
        print(f"  {name}, depth/rim {r:g}: n {len(y)}, median {np.median(y):.1f}%, worst {y.max():.1f}%")
a.set_xticks(x, [f"{r:g}" for r in R])
a.set(xlabel="Lava depth / rim radius", ylabel="Peak-frequency error (%)", ylim=(0, 30))
a.grid(axis="y", color=GRID, lw=.6); a.legend(loc="upper right")
fig.savefig(OUT / "figure2.png"); plt.close(fig)

# Figure 3: hidden craters
h = np.genfromtxt(HERE / "data/hidden_craters_results.csv", delimiter=",", names=True)
fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3), gridspec_kw=dict(wspace=.32))
g = np.linspace(0, 100, 101)
for n, col, ls, name in (("flat_wave_error", ORANGE, "--", "plane waves"), ("multimodal_error", BLUE, "-", "multimodal (this study)")):
    a.plot(g, [100 * np.mean(100 * h[n] <= q) for q in g], ls, color=col, lw=1.8, label=name)
a.set(xlabel="Error in best-fit depth (% of true depth)", ylabel="Craters within that error (%)", xlim=(0, 100), ylim=(0, 102))
a.axvline(20, color=MUTE, lw=.8, ls=":"); a.grid(axis="y", color=GRID, lw=.6); a.legend(loc="lower right"); letter(a, "A")


def wilson(k, n, z=1.96):
    p, q = k / n, z * z / n
    c, w = (p + q / 2) / (1 + q), z * np.sqrt(p * (1 - p) / n + q / (4 * n)) / (1 + q)
    return 100 * (c - w), 100 * (c + w)


for i, name in enumerate(("Reliable", "Approximate", "Unreliable")):
    m = h["verdict_0yes_1roughly_2no"] == i
    k, n = int(np.sum(h["multimodal_error"][m] < .2)), int(m.sum())
    lo, hi = wilson(k, n); y = 100 * k / n
    b.bar(i, y, .56, color=BLUE)
    b.errorbar(i, y, [[y - lo], [hi - y]], color=INK, lw=1, capsize=3)
    b.text(i, 4, f"{y:.0f}%", ha="center", color="white", fontweight="bold", fontsize=9)
    print(f"Fig 3 {name}: {k}/{n} within 20% ({y:.0f}%, {lo:.0f}-{hi:.0f}), range width {100 * np.median(h['multimodal_range_over_depth'][m]):.0f}% of depth")
b.set_xticks(range(3), [f"{s}\n(n = {int(np.sum(h['verdict_0yes_1roughly_2no'] == i))})" for i, s in enumerate(("Reliable", "Approximate", "Unreliable"))])
b.set(ylabel="Best-fit depth within 20% of truth (%)", ylim=(0, 105)); b.grid(axis="y", color=GRID, lw=.6); letter(b, "B")
fig.savefig(OUT / "figure3.png"); plt.close(fig)

# Figure 4: Villarrica recordings, both solvers
r = read("tests/data/villarrica_2015_recorded.csv")
fig, ax = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True, gridspec_kw=dict(wspace=.1))
for a, s, name, l in ((ax[0], "multimodal", "Multimodal (this study)", "A"), (ax[1], "1d", "Plane waves", "B")):
    F = DepthFinder(Crater(v[:, 0], v[:, 1]), air=Air(14.5), temps=(0, 25, 50, 75, 100), solver=s)
    for i, col, ls, n, old in ((1, BLUE, "-", "26 February 2015", 117), (2, ORANGE, "--", "1 March 2015", 68)):
        q = F.fit(r[:, 0], r[:, i])
        a.fill_between(q.depth, 100 * q.probability, color=col, alpha=.18, lw=0)
        a.plot(q.depth, 100 * q.probability, ls, color=col, lw=1.8, label=n)
        a.plot(old, 21.8, "v", color=col, ms=6, clip_on=False)
        print("Fig 4", s, n, [(round(x), round(y)) for x, y, _ in q.ranges], f"misfit {q.misfit:.3f}")
    a.set(xlabel="Lava depth below rim (m)", xlim=(20, 190), ylim=(0, 23)); a.set_title(name, fontsize=9)
    a.grid(axis="y", color=GRID, lw=.6); letter(a, l)
ax[0].set_ylabel("Probability per 4 m of depth (%)"); ax[0].legend(loc="upper left", bbox_to_anchor=(0, .9))
fig.savefig(OUT / "figure4.png"); plt.close(fig)

# Figure 5: Kilauea prediction
k = read("examples/kilauea_2018/prediction.csv")
fig, a = plt.subplots(figsize=(4.6, 3))
for nested, col, name in ((1, BLUE, "pit inside Halema\u02bbuma\u02bbu"), (0, ORANGE, "pit alone")):
    c, w = (k[(k[:, 0] == nested) & (k[:, 1] == t)] for t in (15, 100))
    a.fill_between(c[:, 2], c[:, 3], w[:, 3], color=col, alpha=.2, lw=0)
    a.plot(c[:, 2], c[:, 3], "-" if nested else "--", color=col, lw=1.8, label=name)
a.set(xlabel="Lava depth below pit rim (m)", ylabel="Predicted peak frequency (Hz)", xlim=(0, 300), ylim=(0, .8))
a.grid(axis="y", color=GRID, lw=.6); a.legend(loc="lower left")
fig.savefig(OUT / "figure5.png"); plt.close(fig)
