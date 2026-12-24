"""Crater shapes, gas properties, and the quick flat-wave (1D) horn model.

The flat-wave model is kept for comparison: it gives almost the same answers as
the published CRes code. It is good in deep, narrow craters. In shallow flared
ones its pitch is off by up to about 25%: use multimodal.py there.

The crater is a horn: rigid walls, a volume source on the floor (the vent or
lava lake) and a flanged opening radiating into the atmosphere. Time convention
is exp(+i w t). See README for limits.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.special import j1, struve

GAMMA, R_AIR, P_ATM = 1.4, 287.0, 101325.0


def sound_speed(temp_c, gamma=GAMMA, r_gas=R_AIR):
    """Ideal-gas sound speed (m/s) at a temperature in deg C."""
    return np.sqrt(gamma * r_gas * (temp_c + 273.15))


@dataclass
class Air:
    temp_c: float = 15.0
    pressure: float = P_ATM

    @property
    def c(self):
        return sound_speed(self.temp_c)

    @property
    def rho(self):
        return self.pressure / (R_AIR * (self.temp_c + 273.15))


@dataclass
class Crater:
    """Radius profile: `depth` (m below the rim, increasing) and `radius` (m).

    `floor` is the depth of the lava lake; the profile is cut off there.
    """
    depth: np.ndarray
    radius: np.ndarray
    floor: float = None
    gas: Air = field(default_factory=lambda: Air(100.0))

    def __post_init__(self):
        self.depth = np.asarray(self.depth, float)
        self.radius = np.asarray(self.radius, float)
        if self.floor is None:
            self.floor = float(self.depth[-1])
        if self.depth[0] != 0 or np.any(np.diff(self.depth) <= 0):
            raise ValueError("depth must start at 0 (the rim) and increase")
        if np.any(self.radius <= 0):
            raise ValueError("radius must be positive")
        if not 0 < self.floor <= self.depth[-1]:
            raise ValueError("floor must lie between the rim and the deepest point")

    @classmethod
    def cylinder(cls, radius, depth, **kw):
        return cls([0, depth], [radius, radius], **kw)

    @classmethod
    def cone(cls, rim_radius, floor_radius, depth, **kw):
        return cls([0, depth], [rim_radius, floor_radius], **kw)

    @classmethod
    def funnel(cls, rim_radius, shaft_radius, flare_depth, depth, **kw):
        """Sloping upper crater above a vertical shaft."""
        return cls([0, flare_depth, depth], [rim_radius, shaft_radius, shaft_radius], **kw)

    def at(self, z):
        return np.interp(z, self.depth, self.radius)

    def with_floor(self, floor):
        return Crater(self.depth, self.radius, floor, self.gas)


def radiation_impedance(f, a, air):
    """p/U at a flanged circular opening (baffled piston)."""
    x = 2 * (2 * np.pi * f / air.c) * a
    return air.rho * air.c / (np.pi * a**2) * (1 - 2 * j1(x) / x + 2j * struve(1, x) / x)


def solve(crater, f, air=None, dz=1.0, loss=0.0):
    """Outlet flow, base pressure per unit base flow, and outlet impedance."""
    air = air or Air()
    f = np.asarray(f, float)
    n = max(int(np.ceil(crater.floor / dz)), 20)
    h = crater.floor / n
    z = (np.arange(n) + 0.5) * h
    k = 2 * np.pi * f / crater.gas.c * (1 - 0.5j * loss)
    ck, sk = np.cos(k * h), 1j * np.sin(k * h)
    ZL = radiation_impedance(f, crater.at(0.0), air)
    p, u = ZL.astype(complex), np.ones_like(ZL)      # start at rim, U = 1
    for a in crater.at(z):                            # march down to the floor
        zc = crater.gas.rho * crater.gas.c / (np.pi * a**2)
        p, u = ck * p + zc * sk * u, sk / zc * p + ck * u
    return 1 / u, p / u, ZL


def response(crater, f, distance=1000.0, air=None, dz=1.0, loss=0.0):
    """Far-field pressure per unit volume flow at the floor (Pa per m^3/s).

    Heard at ground level: a wide opening beams high notes upwards, so they are
    quieter from the side (the 2 J1(ka)/ka factor). With it, this model matches
    the published CRes code. The travel-time delay is left out.
    """
    air = air or Air()
    f = np.asarray(f, float)
    u, _, _ = solve(crater, f, air, dz, loss)
    ka = 2 * np.pi * f / air.c * crater.at(0.0)
    return 1j * f * air.rho * u / distance * 2 * j1(ka) / ka


def gaussian(f, sigma):
    """Spectrum magnitude of a Gaussian volume-flow pulse."""
    return np.exp(-0.5 * (2 * np.pi * np.asarray(f) * sigma) ** 2)


def peak(crater, air=None, sigma=0.0, fmin=0.02, fmax=None, n=6000):
    """First resonance: (frequency in Hz, quality factor from half-power width).

    Returns (nan, nan) if no peak exists. Q is nan when a half-power point is missing.
    """
    if fmax is None:
        fmax = 1.6 * crater.gas.c / (4 * crater.floor)
    f = np.linspace(fmin, fmax, n)
    s = np.abs(response(crater, f, air=air)) * gaussian(f, sigma)
    i = np.flatnonzero((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:])) + 1
    if not i.size:
        return np.nan, np.nan
    i = i[0]
    below = s < s[i] / np.sqrt(2)
    lo, hi = np.flatnonzero(below[:i]), np.flatnonzero(below[i:])
    q = f[i] / (f[i + hi[0]] - f[lo[-1]]) if lo.size and hi.size else np.nan
    return f[i], q
