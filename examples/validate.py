"""Rerun the checks in the README and rebuild its figures. Takes about 10 minutes.

Run from the repository root: python examples/validate.py
"""
from pathlib import Path
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cratersong import Air, Crater, DepthFinder, response
sys.path.insert(0, "tests")
from test_cratersong import SimAir, exam_two

BG, INK, MUTE, BLUE, ORANGE = "#1a1a19", "#ffffff", "#c3c2b7", "#3987e5", "#d95926"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
    "axes.edgecolor": "#383835", "font.size": 12.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 14, "axes.titlelocation": "left", "axes.titlepad": 14})
read = lambda p: np.loadtxt(p, delimiter=",", skiprows=1)
v = read("examples/villarrica_profile.csv")

# 1. pitch at Villarrica: CRes, cratersong, and a full wave simulation
fig, ax = plt.subplots(2, 2, figsize=(14.5, 11), gridspec_kw=dict(wspace=.24, hspace=.36))
a = ax[0, 0]
d, D = read("tests/data/cres_villarrica.csv"), np.array([60, 80, 100, 120, 140, 160])
sim = np.array([.86, .94, .88, .80, .69, .605])
puff = 1 / (1 + (2 * np.pi * d[:, 0] * .3) ** 2)
top = lambda y: d[(y * puff).argmax(), 0]
cres = np.array([top(d[:, i]) for i in range(1, 7)])
V = Crater(v[:, 0], v[:, 1], None, SimAir())
new = np.array([top(abs(response(V.with_floor(z), d[:, 0], air=SimAir()))) for z in D])
print("Villarrica pitch error, CRes %:", np.round(100 * (cres / sim - 1)), " cratersong %:", np.round(100 * (new / sim - 1), 1))
a.plot(D, cres, "-s", color=ORANGE, lw=2, ms=7, mec=BG, label="CRes, the published model")
a.plot(D, new, "-", color=BLUE, lw=2, label="cratersong")
a.plot(D, sim, "o", color=INK, ms=8, mec=BG, label="full wave simulation")
a.set(xlabel="Lava depth below the rim (m)", ylabel="Loudest pitch (Hz)", ylim=(.5, 1.22), title="Villarrica's funnel: the pitch at each lava depth")
a.legend(frameon=False, labelcolor=INK, loc="upper right", fontsize=11)

# 2. the same across 54 shapes
a, e = ax[0, 1], read("tests/data/error_map.csv")
e = e[np.abs(e[:, 4]) < .4]                       # leaves out one crater with two equal notes
R = np.unique(e[:, 2]); x = np.arange(len(R))
for k, col, name, dx in ((5, ORANGE, "flat-wave model", -.13), (4, BLUE, "cratersong", .13)):
    for i, r in enumerate(R):
        y = 100 * np.abs(e[e[:, 2] == r, k])
        a.plot(np.full(len(y), i + dx), y, "o", color=col, ms=7, mec=BG, alpha=.85, label=name if i == 0 else None)
        print(f"{name}, depth/rim {r}: median {np.median(y):.1f}%, worst {y.max():.0f}%")
a.set_xticks(x, [f"{r:g}" for r in R])
a.set(xlabel="Lava depth divided by rim radius", ylabel="Pitch error (%, either way)", ylim=(0, 30), title="Nine crater shapes: errors shrink in deep craters")
a.legend(frameon=False, labelcolor=INK, loc="upper right", fontsize=11)

# 3. does the trust check come true?
a, t = ax[1, 0], read("tests/data/trust_check.csv")
yes, no = (t[:, 0] >= .9) & (t[:, 1] <= .5), (t[:, 0] < .6) | (t[:, 1] > 1)
groups = ((yes, "Trust it"), (~yes & ~no, "Roughly"), (no, "Don't"))
for i, (m, name) in enumerate(groups):
    y = 100 * np.mean(t[m, 2] < .2)
    a.bar(i, y, .56, color=BLUE)
    a.text(i, y + 2, f"{y:.0f}%", ha="center", color=INK)
    print(f"trust check, {name}: {m.sum()} craters, {np.sum(t[m, 2] < .2)} within 20%, typical range {100 * np.median(t[m, 3]):.0f}% of depth, held truth {int(t[m, 4].sum())}")
a.set_xticks(range(3), [f"{n}\n({m.sum()} craters)" for m, n in groups])
a.set(ylabel="Answer within 20% of the true depth (%)", ylim=(0, 108), title="The trust check, scored on 144 hidden craters")

# 4. real recordings
a, r = ax[1, 1], read("tests/data/villarrica_2015_recorded.csv")
F = DepthFinder(Crater(v[:, 0], v[:, 1]), air=Air(14.5), temps=(0, 25, 50, 75, 100))
for i, col, n in ((1, BLUE, "26 February 2015"), (2, ORANGE, "1 March 2015")):
    q = F.fit(r[:, 0], r[:, i])
    a.fill_between(q.depth, 100 * q.probability, color=col, alpha=.25, lw=0)
    a.plot(q.depth, 100 * q.probability, color=col, lw=2, label=n)
    print(n, q)
print(F.what_changed((r[:, 0], r[:, 1]), (r[:, 0], r[:, 2])))
a.invert_xaxis()
a.set(xlabel="Lava depth below the rim (m), rising to the right", ylabel="Probability per 4 m step (%)", xlim=(190, 20), ylim=(0, None), title="Real recordings: Villarrica's lava rose before it erupted")
a.legend(frameon=False, labelcolor=INK, loc="upper right", fontsize=11)
fig.savefig("media/validation.png", dpi=100, bbox_inches="tight")

if "--quick" not in sys.argv:
    for name in ("hidden_recordings.npz", "hidden_shallow.npz"):
        for s in ("multimodal", "1d"):
            print(name, s, "range held the truth %d of 48, typical width %.0f%% of the depth" % (lambda h, w: (h, 100 * w))(*exam_two(name, s)))
