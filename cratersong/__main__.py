"""Command line for cratersong. Run `cratersong COMMAND --help` for options."""
import argparse
import csv
import sys
import numpy as np
from . import (Air, Crater, DepthFinder, __version__, audio, listening_guide, load, loudest,
               solve as solve_, spectrum, trust as trust_)


def _crater(o, floor=None):
    s = load(o.crater, gas=Air(getattr(o, "gas_temp", 100.0)), extend=o.extend, scale=o.scale)
    if not o.crater.lower().endswith((".csv", ".txt")) or s.warnings:
        print(s, file=sys.stderr)
    c = s.crater
    return Crater(c.depth, c.radius, floor, c.gas)


def note(o):
    c, air = _crater(o, o.floor), Air(o.air_temp)
    f, q = loudest(c, o.source, air)
    print(f"loudest at {f:.2f} Hz, Q {q:.1f}; {f * o.speed:.0f} Hz when played {o.speed:g}x faster")
    if o.wav:
        audio.write(o.wav, audio.impulse(c, sigma=o.source, air=air), 40.0, o.speed)


def guide(o):
    c = _crater(o)
    t = listening_guide(c, np.arange(max(20, 0.1 * c.floor), c.floor + 0.1, o.step), o.source, Air(o.air_temp))
    print("depth_m  pitch_Hz     Q  change_per_10m_rise  another depth sounds the same?")
    for d, f, q, s, twin in t:
        print(f"{d:7.0f}  {f:8.2f}  {q:4.1f}  {s:+18.1f}%  {'yes' if twin else ''}")
    ok = np.mean((t[:, 2] > 2) & (np.abs(t[:, 3]) > 3))
    print(f"\n{100 * ok:.0f}% of these depths give a clear note (Q above 2) that moves with the lava.")


def trust(o):
    c = _crater(o)
    d = np.arange(max(15, 0.15 * c.floor), 0.9 * c.floor, o.step) if o.step else None
    print(trust_(c, d, Air(o.air_temp), temps=o.gas_temps))


def depth(o):
    y, fs = audio.load_recording(o.recording, o.fs)
    F = DepthFinder(_crater(o), band=tuple(o.band), air=Air(o.air_temp), temps=o.gas_temps)
    if not o.every:
        print(F.fit_recording(y, fs, o.window))
        return
    w = csv.writer(open(o.csv, "w", newline="") if o.csv else sys.stdout)
    w.writerow(["time_s", "best_depth_m", "ranges_90pct_m", "misfit", "warnings"])
    for t, r in F.track(y, fs, o.every, o.window):
        w.writerow([f"{t:.0f}", f"{r.best:.0f}", " or ".join(f"{a:.0f}-{b:.0f}" for a, b, _ in r.ranges),
                    f"{r.misfit:.3f}", "; ".join(r.warnings)])


def shape(o):
    c = _crater(o)
    print("depth_m,radius_m")
    for d, r in zip(c.depth, c.radius):
        print(f"{d:.1f},{r:.1f}")


def changed(o):
    F = DepthFinder(_crater(o), band=tuple(o.band), air=Air(o.air_temp), temps=o.gas_temps)
    S = [spectrum(*audio.load_recording(p, o.fs), o.window) for p in (o.before, o.after)]
    for n, x in zip(("before", "after"), S):
        print(f"{n}: {F.fit(*x)}")
    print(F.what_changed(*S))


def solve(o):
    known = {k: getattr(o, k) for k in ("depth", "rim", "shaft", "slope_depth", "gas_temp", "source")}
    known = {k: (v if len(v) == 2 else v[0]) for k, v in known.items() if v}
    if o.recording:
        f, a = spectrum(*audio.load_recording(o.recording, o.fs), o.window)
        print(solve_(f, a, band=tuple(o.band), air=Air(o.air_temp), **known))
    else:
        print(solve_(pitch=o.pitch, q=o.q, air=Air(o.air_temp), **known))


def app(o):
    from .app import run
    run(o.port, not o.no_browser)


def listen(o):
    y, fs = audio.load_recording(o.recording, o.fs)
    print(f"{audio.write(o.out, y, fs, o.speed):.1f} s written to {o.out}")


def main():
    p = argparse.ArgumentParser(prog="cratersong", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(required=True)

    def add(fn, text, profile=True):
        a = sub.add_parser(fn.__name__, help=text, description=text)
        a.set_defaults(run=fn)
        if profile:
            a.add_argument("crater", help="profile (csv), map (asc, tif), points (xyz) or 3D model (stl, obj)")
            a.add_argument("--extend", type=float, default=0.0, help="add this much straight shaft below the visible floor, m")
            a.add_argument("--scale", type=float, default=1.0, help="multiply lengths by this to get metres")
            a.add_argument("--air-temp", type=float, default=15.0, help="outside air, deg C")
        return a

    a = add(note, "What note does this crater play?")
    a.add_argument("--floor", type=float, help="depth of the lava lake or vent, m")
    a.add_argument("--gas-temp", type=float, default=100.0, help="crater gas, deg C")
    a.add_argument("--source", type=float, default=0.3, help="length of the gas puff, s")
    a.add_argument("--wav", help="save the sound here")
    a.add_argument("--speed", type=float, default=300, help="playback speed-up")
    a = add(guide, "Is this crater worth listening to? Pitch at every lava depth.")
    a.add_argument("--gas-temp", type=float, default=100.0)
    a.add_argument("--source", type=float, default=0.3)
    a.add_argument("--step", type=float, default=10.0, help="depth step, m")
    a = add(trust, "Can sound tell you the lava depth in this crater? Checked at each depth.")
    a.add_argument("--step", type=float, help="depth step, m (default: 12 depths)")
    a.add_argument("--gas-temps", type=float, nargs="+", default=[0, 25, 50, 75, 100, 150, 200],
                   help="crater gas temperatures to consider")
    a = add(depth, "How deep is the lava? Fits a recording, with uncertainty.")
    a.add_argument("recording", help=".wav, or text with one pressure value per line")
    a.add_argument("--fs", type=float, help="samples per second (text files)")
    a.add_argument("--band", type=float, nargs=2, default=(0.5, 3.0), metavar=("LOW", "HIGH"))
    a.add_argument("--gas-temps", type=float, nargs="+", default=[0, 25, 50, 75, 100, 150, 200],
                   help="crater gas temperatures to consider; give one if it is known")
    a.add_argument("--window", type=float, default=20.0, help="spectrum window, s")
    a.add_argument("--every", type=float, help="track: fit each chunk of this many seconds")
    a.add_argument("--csv", help="save the track here")
    a = add(changed, "Compare two recordings: did the lava move, or something else?")
    a.add_argument("before"); a.add_argument("after")
    a.add_argument("--fs", type=float); a.add_argument("--window", type=float, default=20.0)
    a.add_argument("--band", type=float, nargs=2, default=(0.5, 3.0), metavar=("LOW", "HIGH"))
    a.add_argument("--gas-temps", type=float, nargs="+", default=[0, 25, 50, 75, 100, 150, 200])
    add(shape, "Turn any crater file into a depth-radius profile.")
    a = add(solve, "No crater shape? Work backwards from a recording or typed-in numbers.", profile=False)
    a.add_argument("recording", nargs="?")
    a.add_argument("--pitch", type=float, help="Hz"); a.add_argument("--q", type=float, help="how long it rings")
    for k, h in (("depth", "lava depth, m"), ("rim", "rim radius, m"), ("shaft", "shaft radius, m"),
                 ("slope-depth", "depth where the slope meets the shaft, m"), ("gas-temp", "deg C"), ("source", "gas puff length, s")):
        a.add_argument("--" + k, type=float, nargs="+", help=h + ": a value, or low high")
    a.add_argument("--air-temp", type=float, default=15.0)
    a.add_argument("--fs", type=float); a.add_argument("--window", type=float, default=20.0)
    a.add_argument("--band", type=float, nargs=2, default=(0.3, 5.0), metavar=("LOW", "HIGH"))
    a = add(app, "Open the app in your browser (runs only on your computer).", profile=False)
    a.add_argument("--port", type=int, default=8765); a.add_argument("--no-browser", action="store_true")
    a = add(listen, "Speed up a real recording so you can hear it.", profile=False)
    a.add_argument("recording"); a.add_argument("out")
    a.add_argument("--fs", type=float); a.add_argument("--speed", type=float, default=300)
    o = p.parse_args()
    try:
        o.run(o)
    except (ValueError, OSError) as e:
        sys.exit(f"cratersong: {e}")


if __name__ == "__main__":
    main()
