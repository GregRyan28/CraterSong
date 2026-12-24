"""Can sound tell you the lava depth in this crater, before you trust it?

For each lava depth, cratersong makes several pretend recordings with random gas
temperature, puff length, energy loss, noise and a slightly wrong crater map,
then tries to get the depth back without being told any of them. The verdict
depends on how often the answer lands close to the truth and how wide its range is.
"""
from dataclasses import dataclass
import numpy as np
from .infer import DepthFinder, pitch
from .model import Air, Crater, response as flat_wave
from .multimodal import mouth, response, response_at_depths

CLOSE = 0.2                     # "close" means within 20% of the true depth
GOOD, FAIR = 0.9, 0.6           # how often it must be close to earn each verdict
NARROW, WIDE = 0.5, 1.0         # and how wide the 90% range may be, as a fraction of the depth


@dataclass
class Trust:
    depth: np.ndarray
    pitch: np.ndarray            # Hz
    q: np.ndarray
    close: np.ndarray            # chance the best answer is within 20%
    width: np.ndarray            # typical 90% range, m
    twins: np.ndarray            # chance of being left with two separate answers
    flat_wave_depth: np.ndarray  # what the flat-wave method would say, m (nan: no match)

    @property
    def verdict(self):
        return ["yes" if c >= GOOD and w <= NARROW else "roughly" if c >= FAIR and w <= WIDE else "no"
                for c, w in zip(self.close, self.width / self.depth)]

    def __str__(self):
        s = ["depth  pitch     Q  within 20%  90% range  two answers  flat-wave pitch gives  trust it?"]
        for d, f, q, c, w, t, o, v in zip(self.depth, self.pitch, self.q, self.close, self.width, self.twins,
                                          self.flat_wave_depth, self.verdict):
            q = f"{q:5.1f}" if np.isfinite(q) else "    -"
            o = f"{o:.0f} m ({100 * (o / d - 1):+.0f}%)" if np.isfinite(o) else "no match"
            s.append(f"{d:4.0f} m  {f:4.2f} {q}  {100 * c:9.0f}%  {w:7.0f} m  {100 * t:10.0f}%  {o:21}  {v}")
        v = self.verdict
        s.append(f"\nOf {len(v)} depths: trust {v.count('yes')}, treat {v.count('roughly')} as rough, "
                 f"don't trust {v.count('no')}.")
        return "\n".join(s)


def flat_wave_depths(crater, depths, pitches, f, shape, air):
    """Depth the flat-wave (1D) model gives for each pitch: the match nearest the truth."""
    fine = np.linspace(max(5, 0.05 * crater.floor), crater.depth[-1], 160)
    F1 = np.array([f[(np.abs(flat_wave(crater.with_floor(d), f, air=air, dz=3.0)) * shape).argmax()] for d in fine])
    out = np.full(len(depths), np.nan)
    for i, (d, p) in enumerate(zip(depths, pitches)):
        x = np.log(F1 / p)
        cross = np.flatnonzero((x[1:] * x[:-1] <= 0) & (np.abs(x[1:] - x[:-1]) < 0.2))
        if cross.size:
            a, b = np.abs(x[cross]), np.abs(x[cross + 1])
            z = fine[cross] + (fine[1] - fine[0]) * a / np.maximum(a + b, 1e-12)
            out[i] = z[np.abs(z - d).argmin()]
    return out


def two_answers(fit, depth):
    """True when a second range, well apart from the first, holds at least a tenth."""
    r = [x for x in fit.ranges if x[2] > 0.1]
    return any(b[0] - a[1] > 0.1 * depth for a, b in zip(r, r[1:]))


def trust(crater, depths=None, air=None, temps=(0, 25, 50, 75, 100, 150, 200), source=(0.05, 0.5),
          loss=(0.0, 0.2), scatter=0.12, background=0.05, map_error=0.04, repeats=12, seed=0):
    """Check a crater at each lava depth. Returns a Trust.

    The pretend recordings draw gas temperature from the range of `temps`, puff
    length (s) and energy loss from the ranges given. `scatter` and `background`
    are the raggedness of a real spectrum and its noise floor (fractions).
    """
    air = air or Air()
    zmax = crater.floor
    if depths is None:
        depths = np.linspace(max(15, 0.15 * zmax), 0.8 * zmax, 12)
    depths = np.asarray(depths, float)
    f = np.geomspace(0.03, min(8.0, 15.5 * air.c / (2 * np.pi * mouth(crater))), 700)
    mid = Crater(crater.depth, crater.radius, None, Air(float(np.mean((min(temps), max(temps)))), crater.gas.pressure))
    puff = 1 / (1 + (2 * np.pi * f * np.sqrt(source[0] * source[1])) ** 2)
    P = np.array([pitch(f, np.abs(y) * puff, (f[0], f[-1]))
                  for y in response_at_depths(mid, f, depths, air=air, loss=np.mean(loss))])
    flat = flat_wave_depths(mid, depths, P[:, 0], f, puff, air)
    rng, finders = np.random.default_rng(seed), {}
    close, width, twins = (np.empty(len(depths)) for _ in range(3))
    for i, d in enumerate(depths):
        got = []
        for _ in range(repeats):
            s = np.exp(rng.uniform(*np.log(source)))
            c = Crater(crater.depth, crater.radius * (1 + map_error * rng.normal()), None,
                       Air(rng.uniform(min(temps), max(temps)), crater.gas.pressure)).with_floor(d)
            g = f[f < 15.0 * air.c / (2 * np.pi * mouth(c))]
            y = np.abs(response(c, g, air=air, loss=rng.uniform(*loss))) / (1 + (2 * np.pi * g * s) ** 2)
            k = round(2 * np.log2(g[y.argmax()]))        # similar pitches share a finder
            if k not in finders:
                finders[k] = DepthFinder(crater, depths=np.linspace(max(5, 0.08 * zmax), crater.depth[-1], 60),
                                         temps=temps, air=air, band=(2.0 ** (k / 2) / 2.2, 2.0 ** (k / 2) * 4))
            F = finders[k]
            h = np.linspace(F.band[0], min(F.band[1], g[-1]), 120)
            y = np.interp(h, g, y / y.max())
            rough = np.convolve(rng.normal(size=len(h) + 2), np.ones(3) / 3**0.5, "valid")
            y = np.hypot(y * np.exp(scatter * rough), background * np.abs(rng.normal(size=len(h))) * (h[0] / h) ** 0.5)
            x = F.fit(h, y)
            got.append((abs(x.best / d - 1) < CLOSE, sum(b - a for a, b, _ in x.ranges), two_answers(x, d)))
        close[i], width[i], twins[i] = np.mean([q[0] for q in got]), np.median([q[1] for q in got]), np.mean([q[2] for q in got])
    return Trust(depths, P[:, 0], P[:, 1], close, width, twins, flat)
