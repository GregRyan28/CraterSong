"""From a recording to a lava-lake depth, with uncertainty.

Needs a measured crater shape. Every depth, gas temperature and source length
in the search ranges is compared with the recorded spectrum, and the answer is
a probability for each depth. A funnel-shaped crater can give the same pitch at
two depths; when the spectrum cannot tell them apart, both are reported.
"""
from dataclasses import dataclass
import numpy as np
from scipy.signal import detrend, find_peaks, welch
from .model import Air, Crater, response as response_1d
from .multimodal import mouth, response_at_depths


def spectrum(pressure, fs, window=20.0):
    """Amplitude spectrum of a recording by averaging overlapping windows (s)."""
    pressure = np.asarray(pressure, float)
    n = min(int(window * fs), len(pressure))
    f, p = welch(detrend(pressure), fs, nperseg=n)
    return f, np.sqrt(p)


def pitch(f, amp, band=(0.3, 5.0)):
    """Peak frequency and quality factor (peak / half-power width).

    Q is nan when the half-power width runs outside the band.
    """
    f, amp = np.asarray(f, float), np.abs(np.asarray(amp))
    m = (f >= band[0]) & (f <= band[1])
    f, y = f[m], amp[m]
    i = int(y.argmax())
    h = y[i] / np.sqrt(2)
    lo, hi = np.flatnonzero(y[:i] < h), np.flatnonzero(y[i:] < h)
    if not (lo.size and hi.size):
        return f[i], np.nan
    a, b = lo[-1], i + hi[0]
    fa = np.interp(h, [y[a], y[a + 1]], [f[a], f[a + 1]])
    fb = np.interp(-h, [-y[b - 1], -y[b]], [f[b - 1], f[b]])
    return f[i], f[i] / (fb - fa)


def overtones(f, amp, band=(0.3, 5.0), prominence=0.15):
    """Other clear peaks besides the loudest: list of frequencies in Hz.

    `prominence` is how far a peak must stand above its surroundings, as a
    fraction of the loudest.
    """
    f, amp = np.asarray(f, float), np.abs(np.asarray(amp))
    m = (f >= band[0]) & (f <= band[1])
    f, y = f[m], amp[m] / amp[m].max()
    k, _ = find_peaks(y, prominence=prominence)
    return [float(f[i]) for i in k if i != y.argmax()]


# Set on 24 simulated craters, then checked on 24 others (see README). MODEL_ERROR
# is the allowance for the model itself being slightly wrong.
MODEL_ERROR = 0.06
# The same allowance for typed-in numbers: how far pitch and Q have been off on
# real craters (Villarrica 3%, Erebus 4%, Cotopaxi 7%; Q up to 50%).
MODEL_PITCH = 0.05
MODEL_Q = 0.3


@dataclass
class Fit:
    depth: np.ndarray           # candidate depths, m
    probability: np.ndarray     # sums to 1
    ranges: list                # (low, high, probability): 90% credible set
    best: float                 # single best-fitting depth
    temp_c: float               # gas temperature of the best fit
    source: float               # source length of the best fit, s
    loss: float                 # energy lost inside the crater, best fit
    misfit: float               # rms, as a fraction of the spectral peak
    f: np.ndarray
    data: np.ndarray
    model: np.ndarray
    warnings: list

    def __str__(self):
        r = " or ".join(f"{a:.0f}-{b:.0f} m ({100 * p:.0f}%)" for a, b, p in self.ranges)
        s = f"lava lake depth below the rim, 90% range: {r}; best fit {self.best:.0f} m"
        return "\n".join([s] + ["warning: " + w for w in self.warnings])


@dataclass
class Change:
    p_same: float
    p_lava: float
    p_gas: float
    rise_low: float             # metres the lava rose (negative: fell)
    rise: float
    rise_high: float
    p_up: float                 # chance it rose, if the lava moved

    def __str__(self):
        n = {"the lava moved": self.p_lava, "the gas changed temperature": self.p_gas,
             "only the gas puffs changed": self.p_same}
        pc = lambda v: "over 99%" if v > 0.99 else "under 1%" if v < 0.01 else f"{100 * v:.0f}%"
        s = "; ".join(f"{k} {pc(v)}" for k, v in sorted(n.items(), key=lambda t: -t[1]))
        up = self.p_up >= 0.5
        lo, hi = (self.rise_low, self.rise_high) if up else (-self.rise_high, -self.rise_low)
        return (f"{s}\nif the lava moved: it {'rose' if up else 'fell'} by about {abs(self.rise):.0f} m "
                f"(90% range {lo:.0f} to {hi:.0f} m), {pc(max(self.p_up, 1 - self.p_up))} sure of the direction")


def _confidence(sse, n, n_eff):
    """Log-probability of each candidate from its squared misfit."""
    floor = n * MODEL_ERROR**2
    return -0.5 * n_eff * np.log((sse + floor) / (sse.min() + floor))


class DepthFinder:
    """Pre-computes a crater's sound for every depth, then fits recordings fast.

    band: frequencies used, Hz. Keep it above any high-pass filter applied to
    the data and below about 4x the pitch.
    """

    def __init__(self, crater, depths=None, temps=(0, 25, 50, 75, 100, 150, 200),
                 sources=None, band=(0.5, 3.0), air=None, solver="multimodal", nf=120,
                 losses=(0.0, 0.05, 0.1, 0.2)):
        self.crater, self.air = crater, air or Air()
        top = 15.5 * self.air.c / (2 * np.pi * mouth(crater))         # the solver's limit
        self.band = band = (band[0], min(band[1], top))
        if band[1] < 1.5 * band[0]:
            raise ValueError(f"this crater is too wide for that band: sound above {top:.2f} Hz is out of reach")
        zmax = crater.depth[-1]
        self.depths = np.asarray(depths if depths is not None
                                 else np.arange(max(20, 0.1 * zmax), zmax + 0.1, 4.0), float)
        if self.depths.max() > zmax * 1.001:
            raise ValueError("depths go below the bottom of this crater shape: extend the shape first")
        self.temps = np.asarray(temps, float)
        self.sources = np.geomspace(0.03, 1.0, 15) if sources is None else np.asarray(sources, float)
        self.f = np.linspace(*band, nf)
        self.losses = np.asarray(losses, float)
        g = np.empty((len(self.depths), len(self.temps), len(self.losses), nf))
        for j, t in enumerate(self.temps):
            c = Crater(crater.depth, crater.radius, None, Air(t, crater.gas.pressure))
            for m, loss in enumerate(self.losses):
                if solver == "1d":
                    y = [response_1d(c.with_floor(d), self.f, air=self.air, dz=2.0, loss=loss) for d in self.depths]
                else:
                    y = response_at_depths(c, self.f, self.depths, air=self.air, loss=loss)
                g[:, j, m] = np.abs(y)
        brune = 1 / (1 + (2 * np.pi * self.f * self.sources[:, None]) ** 2)
        lib = g[:, :, :, None, :] * brune                 # depth, temp, loss, source, f
        self.lib = lib.reshape(lib.shape[:2] + (-1, nf))  # depth, temp, (loss, source), f

    def _kind(self, l):
        m, n = divmod(int(l), len(self.sources))
        return dict(source=float(self.sources[n]), loss=float(self.losses[m]))

    def _compare(self, f, amp):
        """Residuals, squared error, best cell and independent sample count."""
        f, amp = np.asarray(f, float), np.abs(np.asarray(amp))
        m = (f >= self.band[0]) & (f <= self.band[1])
        if m.sum() < 8:
            raise ValueError("fewer than 8 spectrum points in the band: use a longer window")
        fd, y = f[m], amp[m] / amp[m].max()
        k = np.clip(np.searchsorted(self.f, fd) - 1, 0, len(self.f) - 2)
        s = (fd - self.f[k]) / (self.f[k + 1] - self.f[k])
        M = self.lib[..., k] * (1 - s) + self.lib[..., k + 1] * s
        scale = (M @ y) / np.sum(M * M, axis=-1)
        res = y - scale[..., None] * M
        sse = np.sum(res**2, axis=-1)
        i, j, l = np.unravel_index(sse.argmin(), sse.shape)
        r = res[i, j, l]
        rho = np.clip(np.sum(r[1:] * r[:-1]) / np.sum(r * r), 0, 0.98)
        n_eff = max(len(y) * (1 - rho) / (1 + rho), 4.0)  # neighbours are not independent
        return fd, y, M, scale, sse, (i, j, l), _confidence(sse, len(y), n_eff)

    def _like(self, f, amp):
        return np.exp(self._compare(f, amp)[-1])

    def fit(self, f, amp):
        """Fit an amplitude spectrum sampled at frequencies f."""
        fd, y, M, scale, sse, (i, j, l), logp = self._compare(f, amp)
        p = np.exp(logp).sum(axis=(1, 2))
        p /= p.sum()
        warn = []
        rng = self._ranges(p)
        if len(rng) > 1:
            warn.append("more than one depth fits this sound")
        if p[0] > 0.02 or p[-1] > 0.02:
            warn.append("the answer reaches the edge of the depths searched")
        rms = np.sqrt(sse.min() / len(y))
        if rms > 0.15:
            warn.append("poor fit: the sound may not be crater resonance")
        if sum(b - a for a, b, _ in rng) > 0.5 * np.ptp(self.depths):
            warn.append("this recording barely constrains the depth")
        return Fit(self.depths, p, rng, self.depths[i], self.temps[j], **self._kind(l), misfit=rms,
                   f=fd, data=y, model=scale[i, j, l] * M[i, j, l], warnings=warn)

    def fit_pitch(self, hz, q=None, hz_error=0.03, q_error=0.25, others=()):
        """Fit just a pitch, and optionally how long it rings (Q).

        `others` are the frequencies of any other clear peaks (overtones). They
        can settle which of two depths is right.
        """
        if not self.band[0] * 1.5 < hz < self.band[1] / 1.5:
            raise ValueError("the pitch is too close to the edge of the band: widen `band`")
        g = np.geomspace(*self.band, 160)
        A = np.stack([np.interp(g, self.f, row) for row in self.lib.reshape(-1, len(self.f))])
        k = A.argmax(1); n = np.arange(len(g))
        logp = -0.5 * (np.log(g[k] / hz) / np.hypot(hz_error, MODEL_PITCH)) ** 2
        if q is not None:
            low = A < A[np.arange(len(A)), k][:, None] / np.sqrt(2)
            a = np.where(low & (n < k[:, None]), n, -1).max(1)
            b = np.where(low & (n > k[:, None]), n, len(g)).min(1)
            Q = g[k] / (g[np.minimum(b, len(g) - 1)] - g[np.maximum(a, 0)])
            logp = logp - 0.5 * (np.log(Q / q) / np.hypot(q_error, MODEL_Q)) ** 2
        for o in others:
            if not g[0] < o < g[-1]:
                continue
            top = np.zeros(A.shape, bool)
            top[:, 1:-1] = (A[:, 1:-1] > A[:, :-2]) & (A[:, 1:-1] >= A[:, 2:])
            off = np.where(top, np.abs(np.log(g / o)), np.inf).min(1)
            z2 = (off / np.hypot(hz_error, MODEL_PITCH)) ** 2
            logp = logp + np.log(0.9 * np.exp(-0.5 * z2) + 0.1 * 0.05)   # 1 in 10 may be a false peak
        logp = (logp - logp.max()).reshape(self.lib.shape[:3])
        p = np.exp(logp).sum(axis=(1, 2)); p /= p.sum()
        i, j, l = np.unravel_index(logp.argmax(), logp.shape)
        warn, rng = [], self._ranges(p)
        if len(rng) > 1:
            warn.append("more than one depth fits this sound")
        if p[0] > 0.02 or p[-1] > 0.02:
            warn.append("the answer reaches the edge of the depths searched")
        return Fit(self.depths, p, rng, self.depths[i], self.temps[j], **self._kind(l), misfit=float("nan"),
                   f=self.f, data=None, model=self.lib[i, j, l], warnings=warn)

    def fit_recording(self, pressure, fs, window=20.0):
        return self.fit(*spectrum(pressure, fs, window))

    def track(self, pressure, fs, every=600.0, window=20.0):
        """Fit a long recording piece by piece: list of (time in s, Fit)."""
        n = int(every * fs)
        return [(i / fs, self.fit_recording(pressure[i:i + n], fs, window))
                for i in range(0, len(pressure) - n + 1, n)]

    def what_changed(self, before, after):
        """Compare two spectra, each (f, amp): did the lava move, or something else?

        The gas puffs may always differ. Three explanations are weighed against
        each other: nothing else changed, the lava moved, the gas changed
        temperature. Returns a Change.
        """
        a, b = self._like(*before).mean(2), self._like(*after).mean(2)       # depth, temp
        e = np.array([np.mean(a * b), np.mean(a.mean(0) * b.mean(0)), np.mean(a.mean(1) * b.mean(1))])
        e /= e.sum()
        j = np.einsum("it,jt->ij", a, b); j /= j.sum()
        rise = np.subtract.outer(self.depths, self.depths).ravel()
        o = rise.argsort(); c = np.cumsum(j.ravel()[o])
        q = [float(rise[o][min(np.searchsorted(c, s), len(c) - 1)]) for s in (0.05, 0.5, 0.95)]
        return Change(*(float(v) for v in e), *q, float(j.ravel()[rise > 0].sum()))

    def _ranges(self, p, level=0.9):
        order = np.argsort(p)[::-1]
        keep = np.zeros(len(p), bool)
        keep[order[:np.searchsorted(np.cumsum(p[order]), level) + 1]] = True
        half = np.gradient(self.depths) / 2
        out, i = [], 0
        while i < len(p):
            if keep[i]:
                j = i
                while j + 1 < len(p) and keep[j + 1]:
                    j += 1
                out.append((self.depths[i] - half[i], self.depths[j] + half[j], p[i:j + 1].sum()))
                i = j
            i += 1
        return out


def listening_guide(crater, depths, source=0.3, air=None, fmin=0.05, fmax=6.0):
    """Is this crater worth listening to? Pitch, Q and pitch change per metre.

    Rows: depth, pitch (Hz), Q, change in pitch for a 10 m rise (%), and whether
    another depth gives the same pitch within 3%.
    """
    f = np.linspace(fmin, fmax, 1200)
    rows = []
    for d, y in zip(depths, np.abs(response_at_depths(crater, f, depths, air=air))):
        y = y / (1 + (2 * np.pi * f * source) ** 2)
        rows.append((d,) + pitch(f, y, (fmin, fmax)))
    a = np.array(rows, float)
    slope = -100 * 10 * np.gradient(a[:, 1], a[:, 0]) / a[:, 1]
    z = np.arange(a[0, 0], a[-1, 0] + 0.5)            # fine grid, so `depths` spacing is harmless
    fz = np.interp(z, a[:, 0], a[:, 1])
    twin = []
    for d, p in a[:, :2]:
        near = np.abs(fz / p - 1) < 0.03
        i = j = int(np.abs(z - d).argmin())
        while i > 0 and near[i - 1]:
            i -= 1
        while j < len(z) - 1 and near[j + 1]:
            j += 1
        near[i:j + 1] = False
        twin.append(near.any())
    return np.column_stack([a, slope, twin])
