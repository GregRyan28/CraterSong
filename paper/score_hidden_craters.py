"""Score both crater models and the trust check on the 144 hidden craters.

Uses the saved spectra in data/hidden_craters.npz. The depth search covers the
whole mapped crater. Run from the repository root.
"""
from multiprocessing import Pool
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from cratersong import Air, Crater, DepthFinder, pitch, trust

HERE = Path(__file__).parent
H = np.load(HERE / "data/hidden_craters.npz")
H = {k: H[k] for k in H.files}


def one(i):
    f, amp, D = H["f"], H["amp"][i], H["depth"][i]
    ok = np.isfinite(H["z"][i])
    crater = Crater(H["z"][i][ok], H["r"][i][ok])
    p, zmax, out = pitch(f, amp, (0.12, 4))[0], crater.depth[-1], []
    for solver in ("multimodal", "1d"):
        x = DepthFinder(crater, depths=np.linspace(max(5, 0.05 * zmax), zmax, 72), air=Air(10.0),
                        band=(max(0.08, p / 2), min(4.4, p * 4)), solver=solver).fit(f, amp)
        out += [any(a <= D <= b for a, b, _ in x.ranges), sum(b - a for a, b, _ in x.ranges) / D, abs(x.best / D - 1)]
    t = trust(crater, [D], air=Air(10.0), seed=i)
    return out + [t.close[0], t.width[0] / D, ("yes", "roughly", "no").index(t.verdict[0])]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 144
    with Pool() as pool:
        r = np.array(pool.map(one, range(n), chunksize=2), float)
    saved = np.genfromtxt(HERE / "data/hidden_craters_results.csv", delimiter=",", skip_header=1)[:n, 11:]
    print("largest difference from the saved results:", np.abs(r - saved).max(0).round(3))
    for name, k in (("multimodal", 0), ("flat-wave", 3)):
        print(f"{name}: range held the truth {int(r[:, k].sum())}/{n}, width {100 * np.median(r[:, k + 1]):.0f}% of depth, "
              f"best within 20%: {int((r[:, k + 2] < 0.2).sum())}/{n}")
    for v, name in enumerate(("yes", "roughly", "no")):
        m = r[:, 8] == v
        print(f"check said {name}: {m.sum()} craters, {int((r[m, 2] < 0.2).sum())} within 20%")
