"""Multimodal crater acoustics: the accurate solver.

The 1D horn model assumes flat wavefronts. In a flared crater they curve, and
the 1D pitch comes out too high. Here the pressure in each thin cylindrical
slice is a sum of Bessel modes (one flat, the rest curved), matched exactly at
every change of radius, with a full radiation-impedance matrix at the rim.

Method: Pagneux, Amir & Kergomard (1996) for the ducts and Zorumski (1973) for
the flanged radiation impedance. Time convention exp(+i w t). SI units.
"""
from functools import lru_cache
import numpy as np
from scipy.special import j0, j1, jn_zeros
from .model import Air


@lru_cache(maxsize=None)
def _gamma(n):
    g = np.concatenate([[0.0], jn_zeros(1, n - 1)]) if n > 1 else np.zeros(1)
    g.setflags(write=False)
    return g


def _overlap(b, g):
    """D_n(b) = int_0^1 x J0(g_n x) J0(b x) dx / J0(g_n); shape b.shape + (n,)."""
    b = np.asarray(b, float)[..., None]
    d = b**2 - g**2
    near = np.abs(d) < 1e-7 * np.maximum(g**2, 1e-3)
    out = np.where(near, 0.5 * j0(g), b * j1(b) / np.where(near, 1.0, d))
    return np.where((g == 0) & (b < 1e-4), 0.5, out)


@lru_cache(maxsize=None)
def _radiation_table(n):
    """Dimensionless flanged radiation impedance Z S/(rho c) on a grid of ka."""
    g = _gamma(n)
    ka = np.linspace(1e-3, 16.0, 1600)
    x, w = np.polynomial.legendre.leggauss(80)
    ph, wp = (x + 1) * np.pi / 4, w * np.pi / 4
    D = _overlap(ka[:, None] * np.sin(ph), g)
    R = np.einsum("q,kqm,kqn->kmn", wp * np.sin(ph), D, D)
    # evanescent part: kappa*a = sqrt(ka^2 + t^2), integrated over t = 0..T
    edges = np.concatenate([np.arange(0, 40, 2.0), np.arange(40, 400.1, 3.0)])
    xg, wg = np.polynomial.legendre.leggauss(8)
    half = np.diff(edges)[:, None] / 2
    t = (edges[:-1, None] + half + half * xg).ravel()
    wt = (half * wg).ravel()
    X = np.empty_like(R)
    for i, k in enumerate(ka):
        D = _overlap(np.sqrt(k * k + t * t), g)
        X[i] = (D * wt[:, None]).T @ D / k
        X[i] += 1 / (2 * np.pi * edges[-1] ** 2) / k          # tail: D D ~ 1/(pi b^3)
    Z = 2 * ka[:, None, None] ** 2 * (R + 1j * X)
    Z.setflags(write=False)
    return ka, Z


def _radiation(ka, n):
    grid, Z = _radiation_table(n)
    if np.max(ka) > grid[-1]:
        raise ValueError("frequency too high for this crater (ka > 16)")
    ka = np.maximum(ka, grid[0])
    i = np.clip(np.searchsorted(grid, ka) - 1, 0, len(grid) - 2)
    s = ((ka - grid[i]) / (grid[i + 1] - grid[i]))[:, None, None]
    return (1 - s) * Z[i] + s * Z[i + 1]


def _match(a_small, a_big, g):
    """Mode matching matrix between two radii (rows: small, columns: big)."""
    b = a_small / a_big * g
    return (2 * _overlap(b, g) / j0(g)[:, None]).T


def mouth(crater, dz=2.0):
    """Radius used for the opening: the crater's radius just below the rim."""
    return crater.at(0.5 * min(dz, crater.floor))


def _march(crater, f, floors, air, dz, modes, vent, loss=0.0):
    """One pass from the rim down, giving the rim flow for every floor depth.

    Returns (rim radius, flow at the rim [floor, f, mode], pressure at the floor).
    """
    w = 2 * np.pi * f
    g = _gamma(modes)
    rho, c = crater.gas.rho, crater.gas.c
    k0 = w[:, None] / c * (1 - 0.5j * loss)               # sound fades as it travels
    eye = np.eye(modes)
    floors = np.asarray(floors, float)
    order = floors.argsort()
    a = prev = crater.at(0.5 * min(dz, floors.min()))     # first slice sets the mouth
    Z = air.rho * air.c / (np.pi * a * a) * _radiation(w / air.c * a, modes)
    T = np.broadcast_to(eye, Z.shape).astype(complex)
    U = np.empty((len(floors), len(f), modes), complex)
    P = np.empty_like(U)
    z = 0.0
    for q in order:
        n = max(int(np.ceil((floors[q] - z) / dz)), 1) if floors[q] > z else 0
        h = (floors[q] - z) / n if n else 0.0
        radii = crater.at(z + (np.arange(n) + 0.5) * h)
        runs = np.flatnonzero(np.r_[True, np.abs(np.diff(radii)) > 1e-9 * radii[1:]]) if n else []
        for k, i in enumerate(runs):
            a, length = radii[i], h * ((runs[k + 1] if k + 1 < len(runs) else n) - i)
            if a < prev * (1 - 1e-12):
                F = _match(a, prev, g)
                Z, T = F @ Z @ F.T, T @ F.T
            elif a > prev * (1 + 1e-12):
                F = _match(prev, a, g)
                Zn = np.linalg.inv(F.T @ np.linalg.solve(Z, np.broadcast_to(F, Z.shape)))
                T = T @ np.linalg.solve(Z, F @ Zn)
                Z = Zn
            kn = np.sqrt(k0**2 - (g / a) ** 2 + 0j)
            kn = np.where(kn.imag > 0, -kn, kn)           # evanescent modes decay
            kn = np.where(np.abs(kn) < 1e-9, 1e-9, kn)
            zc = w[:, None] * rho / (kn * np.pi * a * a)
            e = np.exp(-1j * kn * length)
            ZY = Z / zc[:, None, :]
            R = np.linalg.solve(ZY + eye, ZY - eye)
            Rb = e[:, :, None] * R * e[:, None, :]
            inv = np.linalg.inv(eye - Rb)
            T = T @ ((eye - R) / zc[:, :, None] * e[:, None, :] @ (inv * zc[:, None, :]))
            Z = (eye + Rb) @ (inv * zc[:, None, :])
            prev = a
        if vent is None or vent >= prev:
            s = np.zeros(modes); s[0] = 1.0
        else:
            b = g * vent / prev
            s = np.where(b == 0, 1.0, 2 * j1(b) / np.where(b == 0, 1, b)) / j0(g)
        U[q], P[q] = T @ s, Z @ s
        z = max(z, floors[q])
    return mouth(crater.with_floor(floors.min()), dz), U, P


def outlet_flow(crater, f, air=None, dz=2.0, modes=6, vent=None, loss=0.0):
    """Mode amplitudes of the flow through the rim per unit flow at the floor,
    and of the pressure on the floor.

    `vent` is the radius of the gas source; None means the whole floor. `loss` is
    the fraction of energy lost inside the crater per radian of oscillation (1/Q of
    everything except sound leaving the top). It is a fitted number, not derived.
    """
    f = np.atleast_1d(np.asarray(f, float))
    _, U, P = _march(crater, f, [crater.floor], air or Air(), dz, modes, vent, loss)
    return U[0], P[0]


def response_at_depths(crater, f, depths, distance=1000.0, air=None, dz=2.0, modes=6, loss=0.0):
    """Like response(), for many lava depths at once: shape (depth, f)."""
    air, f = air or Air(), np.atleast_1d(np.asarray(f, float))
    a, U, _ = _march(crater, f, depths, air, dz, modes, None, loss)
    D = 2 * _overlap(2 * np.pi * f / air.c * a, _gamma(modes))
    return 1j * f * air.rho / distance * np.sum(U * D, axis=2)


def response(crater, f, distance=1000.0, air=None, dz=2.0, modes=6, vent=None,
             elevation=0.0, loss=0.0):
    """Far-field pressure per unit volume flow at the floor (Pa per m^3/s).

    `elevation` is the angle of the receiver above the horizontal, in degrees.
    The travel-time delay is left out.
    """
    air = air or Air()
    f = np.asarray(f, float)
    ff = np.atleast_1d(f)
    U, _ = outlet_flow(crater, ff, air, dz, modes, vent, loss)
    b = 2 * np.pi * ff / air.c * mouth(crater, dz) * np.cos(np.radians(elevation))
    D = 2 * _overlap(b, _gamma(modes))
    out = 1j * ff * air.rho / distance * np.sum(U * D, axis=1)
    return out if f.ndim else out[0]


def ground_response(crater, f, distance, air=None, dz=2.0, modes=6, vent=None, loss=0.0):
    """Pressure at ground level `distance` m from the crater centre, near or far.

    Integrates over the crater mouth (Rayleigh integral), so it stays valid for
    sensors on the rim. Travel time is included. `distance` must exceed the rim
    radius.
    """
    air = air or Air()
    f = np.atleast_1d(np.asarray(f, float))
    a = mouth(crater, dz)
    if distance <= a:
        raise ValueError("the sensor must be outside the crater rim")
    U, _ = outlet_flow(crater, f, air, dz, modes, vent, loss)
    x, w = np.polynomial.legendre.leggauss(48)
    r, wr = (x + 1) / 2 * a, w / 2 * a
    th = (np.arange(128) + 0.5) * np.pi / 128
    R = np.sqrt(distance**2 + r[:, None] ** 2 - 2 * distance * r[:, None] * np.cos(th))
    g = _gamma(modes)
    psi = j0(g * r[:, None] / a) / j0(g)
    k = 2 * np.pi * f / air.c
    out = np.empty(len(f), complex)
    for i in range(len(f)):
        ring = 2 * np.pi * np.mean(np.exp(-1j * k[i] * R) / R, axis=1)
        out[i] = np.sum(wr * r * ring * (psi @ U[i]))
    return 1j * f * air.rho / (np.pi * a * a) * out


def loudest(crater, source=0.3, air=None, fmin=0.05, fmax=3.0, n=1500):
    """Loudest frequency (Hz) and Q for a puff of gas about `source` s long."""
    from .infer import pitch
    f = np.linspace(fmin, fmax, n)
    y = np.abs(response(crater, f, air=air)) / (1 + (2 * np.pi * f * source) ** 2)
    return pitch(f, y, (fmin, fmax))
