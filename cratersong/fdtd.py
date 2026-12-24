"""Axisymmetric wave simulation, used as an independent check on the solvers.

Solves the linear acoustic equations in (r, z) with no 1D assumption: rigid
crater walls, flat ground, sponge at the outer edges.
"""
import numpy as np
from .model import Air, GAMMA


def simulate(crater, air=None, sigma=0.3, t_end=20.0, dx=4.0, size=1800.0,
             receiver=600.0, snapshots=(), decay=0.0):
    """Return t, pressure at a ground receiver, base flow and any snapshots.

    `decay` makes sound inside the crater fade at this rate (1/s).
    """
    air = air or Air()
    nr, nd, nu = int(size / dx), int(round(crater.floor / dx)), int(size / dx)
    nz = nd + nu
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx - nd * dx            # z > 0 is sky
    open_ = np.ones((nz, nr), bool)
    open_[:nd] = r[None, :] < crater.at(-z[:nd])[:, None]
    rho = np.full((nz, nr), air.rho)
    rho[:nd] = crater.gas.rho
    K = GAMMA * air.pressure
    dt = 0.6 * dx / max(crater.gas.c, air.c) / np.sqrt(2)
    nt = int(t_end / dt)
    bz = np.where(open_[1:] & open_[:-1], 2 * dt / dx / (rho[1:] + rho[:-1]), 0)
    br = np.where(open_[:, 1:] & open_[:, :-1], dt / dx / rho[:, 1:], 0)
    rf = np.arange(1, nr) * dx
    n_sp = int(0.5 * size / dx)
    ramp = np.zeros((nz, nr))
    ramp[:, -n_sp:] = np.linspace(0, 1, n_sp) ** 3
    ramp[-n_sp:] = np.maximum(ramp[-n_sp:], (np.linspace(0, 1, n_sp) ** 3)[:, None])
    damp = np.exp(-dt * 8 * ramp)
    damp[:nd] *= np.exp(-dt * 2 * decay)               # only pressure is damped, so twice the rate
    p = np.zeros((nz, nr)); vz = np.zeros((nz + 1, nr)); vr = np.zeros((nz, nr + 1))
    base = open_[0]
    area = np.sum(2 * np.pi * r[base] * dx)
    rw = np.concatenate([[0], rf, [nr * dx]])
    t = np.arange(nt) * dt
    src = np.exp(-0.5 * ((t - 5 * sigma) / sigma) ** 2)
    ir = int(receiver / dx)
    out, snaps, want = np.zeros(nt), [], [int(s / dt) for s in snapshots]
    for n in range(nt):
        vz[1:-1] -= bz * (p[1:] - p[:-1])
        vr[:, 1:-1] -= br * (p[:, 1:] - p[:, :-1])
        vz[0, base] = src[n] / area
        div = (vz[1:] - vz[:-1]) / dx + (rw[1:] * vr[:, 1:] - rw[:-1] * vr[:, :-1]) / (r * dx)
        p -= dt * K * div
        p *= damp
        out[n] = p[nd, ir]
        if n in want:
            snaps.append(np.where(open_, p, np.nan).copy())
    return dict(t=t, p=out, source=src, snaps=snaps, r=r, z=z, dt=dt)


def spectrum(sim, f):
    """Receiver pressure over source flow, at frequencies f."""
    e = np.exp(-2j * np.pi * np.outer(f, sim["t"]))
    return np.abs(e @ sim["p"]) / np.abs(e @ sim["source"])
