"""Work backwards when the crater's shape is not known.

Sound scales with size: a crater twice as big plays the same tune an octave
lower. So one library of crater *shapes*, each tried at every *size*, covers
everything. Shapes are funnels: a sloping top above a straight shaft, which
includes plain pits (no slope) and plain cones (no shaft).

Give whatever you know as a value or a (low, high) range. The answer lists every
quantity with a 90% range, says which ones the sound told you about, and which
measurement would help most.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from .model import Air, Crater
from .infer import MODEL_PITCH, MODEL_Q
from .multimodal import response

NAMES = {"depth": "lava depth below the rim (m)", "rim": "rim radius (m)", "shaft": "shaft radius (m)",
         "slope_depth": "depth where the slope meets the shaft (m)", "gas_temp": "gas temperature (deg C)",
         "source": "length of the gas puffs (s)"}
SHORT = {"depth": "the lava depth", "rim": "the rim radius", "shaft": "the shaft radius",
         "slope_depth": "where the slope meets the shaft", "gas_temp": "the gas temperature",
         "source": "the puff length"}
LIMITS = {"depth": (10, 1500), "rim": (10, 400), "shaft": (1, 400), "slope_depth": (0, 1500),
          "gas_temp": (-20, 400), "source": (0.03, 1.5)}
KA = np.geomspace(0.03, 14.0, 110)
FILE = Path(__file__).with_name("shapes.npz")
LO = np.array([np.log(0.4), np.log(0.06), 0.0, 0.93])      # log depth/rim, log shaft/rim, slope fraction, sound speed ratio
HI = np.array([np.log(8.0), 0.0, 1.0, 1.55])


def _tune(p):
    """Loudness against ka for one shape (rim radius 100 m)."""
    ratio, shaft, slope, kappa = np.exp(p[0]), np.exp(p[1]), p[2], p[3]
    air = Air(0.0)
    gas = Air(273.15 * kappa**2 - 273.15)
    D, h = 100 * ratio, 100 * ratio * slope
    if h < 1:
        c = Crater([0, D], [100 * shaft] * 2, gas=gas)      # a straight pit: the shaft is the rim
        c = Crater([0, D], [100, 100], gas=gas) if shaft > 0.98 else Crater([0, 1, D], [100, 100 * shaft, 100 * shaft], gas=gas)
    elif D - h < 1:
        c = Crater([0, D], [100, 100 * shaft], gas=gas)
    else:
        c = Crater([0, h, D], [100, 100 * shaft, 100 * shaft], gas=gas)
    f = KA * air.c / (2 * np.pi * 100)
    return np.abs(response(c, f, air=air, dz=max(2.0, D / 150)))


def build(n=8192, workers=2):
    """Make the shape library that ships with the package."""
    from multiprocessing import Pool
    p = qmc.scale(qmc.Sobol(4, seed=1).random(n), LO, HI)
    with Pool(workers) as pool:
        g = np.array(pool.map(_tune, p, chunksize=32))
    np.savez_compressed(FILE, p=p.astype(np.float32), g=np.log(g).astype(np.float16))


@lru_cache(maxsize=1)
def _library():
    d = np.load(FILE)
    return d["p"].astype(float), np.exp(d["g"].astype(float))


@dataclass
class Answer:
    ranges: dict                 # name: (low, middle, high)
    learned: dict                # name: how much the sound narrowed it, 0 to 1
    next_step: list              # (name, depth range if you knew it / depth range now)
    misfit: float
    samples: dict
    weight: np.ndarray
    warnings: list = field(default_factory=list)

    def __str__(self):
        out = []
        for k, (a, m, b) in self.ranges.items():
            if self.learned[k] is None:
                note = "you gave this"
            else:
                note = ("the sound pins this down" if self.learned[k] > 0.6 else
                        "the sound narrows this" if self.learned[k] > 0.25 else "the sound says little about this")
            fmt = "{:.2f}" if k == "source" else "{:.0f}"
            out.append(f"{NAMES[k]:44s} {fmt.format(a):>6s} to {fmt.format(b):<6s} {note}")
        if self.next_step:
            k, r = self.next_step[0]
            out.append(f"most useful thing to measure next: {SHORT[k]} "
                       f"(would cut the depth range by about {100 * (1 - r):.0f}%)" if r < 0.9 else
                       "no single extra measurement would help much")
        return "\n".join(out + ["warning: " + w for w in self.warnings])


def solve(f=None, amp=None, pitch=None, q=None, air=None, band=(0.3, 5.0),
          pitch_error=0.03, q_error=0.25, seed=0, **known):
    """Work out a crater from its sound.

    Give a spectrum (f, amp), or just a `pitch` in Hz and optionally `q`.
    Known quantities: depth, rim, shaft, slope_depth, gas_temp, source, each a
    number (taken as +-5%) or a (low, high) pair.
    """
    bad = set(known) - set(LIMITS)
    if bad:
        raise ValueError(f"unknown measurement {sorted(bad)[0]!r}: use {', '.join(LIMITS)}")
    air = air or Air()
    lim = {}
    for k, v in known.items():
        if v is None:
            continue
        if np.ndim(v) == 0:
            pad = 15.0 if k == "gas_temp" else 0.05 * abs(v)
            v = (v - pad, v + pad)
        lim[k] = (float(min(v)), float(max(v)))
        if lim[k][1] < LIMITS[k][0] or lim[k][0] > LIMITS[k][1]:
            raise ValueError(f"{SHORT[k]} is outside what this tool covers {LIMITS[k]}")
    if (f is None) == (pitch is None):
        raise ValueError("give either a spectrum or a pitch")

    P, G = _library()
    t0 = air.temp_c + 273.15
    rng = np.random.default_rng(seed)
    n_size, n_src = 40, 8
    rim_lim = lim.get("rim", LIMITS["rim"])

    def weigh(P, G):
        n = len(P)
        lo, hi = np.log(max(rim_lim[0], 1.0)), np.log(rim_lim[1])
        if "depth" in lim and "rim" not in lim:            # size set by the depth instead
            lo, hi = np.maximum(lo, np.log(lim["depth"][0]) - P[:, 0]), np.minimum(hi, np.log(lim["depth"][1]) - P[:, 0])
        rim = np.exp(lo + (hi - lo) * rng.random((n_size, n))).T        # n, size
        src_lim = lim.get("source", LIMITS["source"])
        src = np.exp(rng.uniform(*np.log(np.maximum(src_lim, 1e-3)), (n, n_size, n_src)))
        D = rim * np.exp(P[:, :1])
        S = {"depth": D, "rim": rim, "shaft": rim * np.exp(P[:, 1:2]), "slope_depth": D * P[:, 2:3],
             "gas_temp": np.broadcast_to(t0 * P[:, 3:4] ** 2 - 273.15, rim.shape)}
        ok = np.ones(rim.shape, bool) & (np.asarray(hi > lo).reshape(-1, 1) if np.ndim(hi) else True)
        for k, s in S.items():
            a, b = lim.get(k, LIMITS[k])
            ok &= (s >= a - 1e-9) & (s <= b + 1e-9)
        i, j = np.nonzero(ok)
        if not len(i):
            return None
        S = {k: np.repeat(s[i, j], n_src) for k, s in S.items()}
        S["source"] = src[i, j].ravel()
        return i, rim[i, j], src[i, j], S

    got = weigh(P, G)
    if got is None or len(got[0]) < 3000:                 # tight limits: make shapes to order
        extra = _to_order(lim, air, rng, 400)
        P, G = extra, np.array([_tune(p) for p in extra])
        got = weigh(P, G)
        if got is None:
            raise ValueError("no crater shape fits those measurements together: check them")
    i, rim, src, S = got
    lg, lk = np.log(G), np.log(KA)
    step = lk[1] - lk[0]

    def tune(freq, i, rim):
        x = (np.log(2 * np.pi * freq * rim[:, None] / air.c) - lk[0]) / step
        k = np.clip(x.astype(int), 0, len(KA) - 2)
        w = np.clip(x, -0.5, len(KA) - 0.5) - k
        return np.exp(lg[i[:, None], k] * (1 - w) + lg[i[:, None], k + 1] * w), (x > len(KA)).any(1)

    warn, sse_all, misfit = [], [], float("nan")
    if f is not None:
        f, amp = np.asarray(f, float), np.abs(np.asarray(amp))
        m = (f >= band[0]) & (f <= band[1])
        if m.sum() < 8:
            raise ValueError("fewer than 8 spectrum points in the band: use a longer window")
        fd, y = f[m], amp[m] / amp[m].max()
        best = (np.inf, None)
        for s in range(0, len(i), 4000):
            c = slice(s, s + 4000)
            M, off = tune(fd, i[c], rim[c])
            A = M[:, None, :] / (1 + (2 * np.pi * fd * src[c][..., None]) ** 2)
            k = (A @ y) / np.sum(A * A, -1)
            r = y - k[..., None] * A
            e = np.sum(r * r, -1); e[off] = 1e9
            u = np.unravel_index(e.argmin(), e.shape)
            if e[u] < best[0]:
                best = (e[u], r[u])
            sse_all.append(e.ravel())
        sse, r = np.concatenate(sse_all), best[1]
        rho = np.clip(np.sum(r[1:] * r[:-1]) / np.sum(r * r), 0, 0.98)
        n_eff = max(len(y) * (1 - rho) / (1 + rho), 4.0)
        from .infer import _confidence
        logw = _confidence(sse, len(y), n_eff)
        misfit = float(np.sqrt(sse.min() / len(y)))
        if misfit > 0.15:
            warn.append("poor fit: the sound may not be crater resonance")
    else:
        g = np.geomspace(pitch / 5, pitch * 3, 140)
        logw = []
        for s in range(0, len(i), 4000):
            c = slice(s, s + 4000)
            M, off = tune(g, i[c], rim[c])
            A = M[:, None, :] / (1 + (2 * np.pi * g * src[c][..., None]) ** 2)
            k = A.argmax(-1)
            l = -0.5 * (np.log(g[k] / pitch) / np.hypot(pitch_error, MODEL_PITCH)) ** 2
            if q is not None:
                peak = np.take_along_axis(A, k[..., None], -1)
                above = A > peak / np.sqrt(2)
                n = np.arange(len(g))
                left = np.where(~above & (n < k[..., None]), n, -1).max(-1)
                right = np.where(~above & (n > k[..., None]), n, len(g)).min(-1)
                Q = g[k] / (g[np.minimum(right, len(g) - 1)] - g[np.maximum(left, 0)])
                l = l - 0.5 * (np.log(Q / q) / np.hypot(q_error, MODEL_Q)) ** 2
                l[(left < 0) | (right >= len(g))] = -1e9
            l[off] = -1e9
            logw.append(l.ravel())
        logw = np.concatenate(logw)
        logw -= logw.max()
    w = np.exp(logw)
    w /= w.sum()
    ess = 1 / np.sum(w**2)
    if ess < 60:
        warn.append("only a few shapes fit, so these ranges are rough")

    def span(x, w):
        o = x.argsort(); c = np.cumsum(w[o]); c /= c[-1]
        return tuple(float(x[o][min(np.searchsorted(c, s), len(o) - 1)]) for s in (0.05, 0.5, 0.95))

    flat = np.full(len(w), 1 / len(w))
    ranges, learned = {}, {}
    for k in NAMES:
        ranges[k] = span(S[k], w)
        a, _, b = span(S[k], flat)
        width = lambda r: np.log((r[-1] + 5) / (r[0] + 5)) if k != "gas_temp" else r[-1] - r[0]
        learned[k] = None if k in lim else float(np.clip(1 - width(ranges[k]) / width((a, b)), 0, 1))
    now = ranges["depth"][2] - ranges["depth"][0]
    steps = []
    if "depth" not in lim:
        for k in ("rim", "shaft", "slope_depth", "gas_temp"):
            if k in lim and lim[k][1] - lim[k][0] < 0.12 * max(abs(lim[k][1]), 1) :
                continue
            o = S[k].argsort(); c = np.cumsum(w[o]); part = np.minimum((c * 8).astype(int), 7)
            wd = [(lambda r: r[2] - r[0])(span(S["depth"][o][part == b], w[o][part == b]))
                  for b in range(8) if w[o][part == b].sum() > 0]
            steps.append((k, float(np.mean(wd) / now)))
        steps.sort(key=lambda t: t[1])
    return Answer(ranges, learned, steps, misfit, S, w, warn)


def _to_order(lim, air, rng, n):
    """Shapes drawn inside tight limits."""
    out, t0 = [], air.temp_c + 273.15
    for _ in range(400):
        p = LO + (HI - LO) * rng.random((4000, 4))
        a, b = (np.log(v) for v in lim.get("rim", LIMITS["rim"]))
        rim = np.exp(rng.uniform(a, b, 4000))
        if "gas_temp" in lim:
            p[:, 3] = np.sqrt((rng.uniform(*lim["gas_temp"], 4000) + 273.15) / t0)
        if "depth" in lim:
            p[:, 0] = np.log(rng.uniform(*lim["depth"], 4000) / rim)
        if "shaft" in lim:
            p[:, 1] = np.log(np.maximum(rng.uniform(*lim["shaft"], 4000), 0.1) / rim)
        D = rim * np.exp(p[:, 0])
        if "slope_depth" in lim:
            p[:, 2] = rng.uniform(*lim["slope_depth"], 4000) / D
        S = {"depth": D, "shaft": rim * np.exp(p[:, 1]), "slope_depth": D * p[:, 2], "gas_temp": t0 * p[:, 3] ** 2 - 273.15}
        ok = np.all((p >= LO - 1e-9) & (p <= HI + 1e-9), axis=1)
        for k, v in S.items():
            u = lim.get(k, LIMITS[k]); ok &= (v >= u[0]) & (v <= u[1])
        out.append(p[ok])
        if sum(map(len, out)) >= n:
            break
    p = np.concatenate(out)[:n]
    if len(p) < 20:
        raise ValueError("no crater shape fits those measurements together: check them")
    return p
