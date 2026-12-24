"""Rebuild the figure and sounds: run from the repository root."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from cratersong import Air, Crater, audio, fdtd

out = Path("media"); out.mkdir(exist_ok=True)
g = np.loadtxt("examples/villarrica_profile.csv", delimiter=",", skiprows=1)
air = Air(0.0)
V = Crater(g[:, 0], g[:, 1], 140, Air(0.0))
BG, INK, MUTE, BLUE, RED = "#1a1a19", "#ffffff", "#c3c2b7", "#3987e5", "#e66767"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
    "axes.edgecolor": "#383835", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(11, 7.4)); ax = [ax]

s = fdtd.simulate(V, air, sigma=0.3, t_end=4.3, snapshots=(4.2,))
P = s["snaps"][0]; P = np.hstack([P[:, ::-1], P]); x = np.r_[-s["r"][::-1], s["r"]]
glow = LinearSegmentedColormap.from_list("g", ["#cde2fb", BLUE, "#12305a", BG, "#5a1f1f", RED, "#ffe0d8"])
glow.set_bad("#383835")
lim = np.nanpercentile(abs(P), 99.0)
sg = np.sign(P) * np.sqrt(np.minimum(abs(P) / lim, 1))
ax[0].pcolormesh(x, s["z"], sg, cmap=glow, vmin=-1, vmax=1, shading="nearest", rasterized=True)
ax[0].set(xlim=(-700, 700), ylim=(-140, 800), aspect="equal", xlabel="Distance from crater centre (m)", ylabel="Height above rim (m)")
ax[0].set_title("One puff of gas leaves the crater (simulated)", loc="left", fontsize=15, color=INK)
ax[0].text(-690, 765, "red: high pressure   blue: low pressure   colour stretched", fontsize=11, color=MUTE)

fig.savefig(out / "wave.png", dpi=120, bbox_inches="tight")

y = audio.rising_lake(V, np.linspace(140, 92, 60), minutes=90, rate=0.12, air=air)
print("rising lake, s:", audio.write(out / "villarrica_rising_300x.wav", y, 40.0, 300))
wide = Crater.cylinder(100, 200, gas=Air(0.0)); slim = Crater.cylinder(20, 300, gas=Air(0.0))
for n, c, sp in (("villarrica", V, 300), ("wide_pit", wide, 300), ("narrow_shaft", slim, 300)):
    audio.write(out / f"ir_{n}_{sp}x.wav", audio.impulse(c, seconds=300, sigma=0.12, air=air), 40.0, sp)
