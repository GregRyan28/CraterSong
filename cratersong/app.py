"""The cratersong app: a page served only to your own computer."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import webbrowser
import numpy as np
from . import Air, Crater, DepthFinder, audio, load, pitch, solve, spectrum, trust
from .backwards import NAMES

PAGE = Path(__file__).with_name("app.html")
CACHE = {}


def _file(d, folder):
    p = Path(folder) / Path(d["name"]).name
    p.write_bytes(base64.b64decode(d["data"]))
    return p


def _num(d, k):
    v = str(d.get(k) or "").strip()
    if not v:
        return None
    try:
        p = [float(x) for x in v.replace(" to ", " ").replace("–", " ").replace(",", " ").split()]
    except ValueError:
        raise ValueError(f"couldn't read {v!r}: type a number, or two numbers for a range")
    return p[0] if len(p) == 1 else (p[0], p[1])


def answer(d):
    """Everything the page can ask. Takes and returns plain dictionaries."""
    air = Air(_num(d, "air_temp") if _num(d, "air_temp") is not None else 15.0)
    fs, hz, q = _num(d, "fs"), _num(d, "pitch"), _num(d, "q")
    more = _num(d, "others")
    with tempfile.TemporaryDirectory() as t:
        rec = [audio.load_recording(_file(r, t), fs) for r in d.get("recordings", [])]
        shape = load(_file(d["crater"], t), extend=_num(d, "extend") or 0.0) if d.get("crater") else None
    if len(rec) > 1 and rec[0][1] != rec[1][1]:
        rec = [(y, r) for y, r in rec]
    if not rec and hz is None and shape is None:
        raise ValueError("give me something to work with: a crater, a recording, or a pitch")
    spec = [spectrum(y, r, min(40.0, len(y) / r / 3)) for y, r in rec]
    heard = [pitch(f, a, (0.1, min(8.0, f[-1]))) for f, a in spec] or ([(hz, q)] if hz else [])
    out = {"heard": [{"pitch": float(p), "q": None if k is None or np.isnan(k) else float(k)} for p, k in heard],
           "warnings": [], "text": []}
    lo, hi = (0.5 * min(p for p, _ in heard), 4 * max(p for p, _ in heard)) if heard else (0.5, 3.0)
    if shape is None:                                        # work backwards
        known = {k: _num(d, k) for k in ("depth", "rim", "shaft", "slope_depth", "gas_temp", "source")}
        a = solve(*spec[0], band=(lo, hi), air=air, **known) if spec else solve(pitch=hz, q=q, air=air, **known)
        out["mode"] = "backwards"
        out["ranges"] = {k: {"label": NAMES[k], "low": r[0], "mid": r[1], "high": r[2], "learned": a.learned[k]}
                         for k, r in a.ranges.items()}
        out["text"] = str(a).splitlines()[len(NAMES):]
        i = int(a.weight.argmax()); s = {k: float(v[i]) for k, v in a.samples.items()}
        h = min(max(s["slope_depth"], 1e-3), s["depth"])
        out["profile"] = [[0, s["rim"]], [h, s["shaft"]], [s["depth"], s["shaft"]]]
        out["floor"] = s["depth"]
        return out
    c = shape.crater
    out["warnings"] += shape.warnings
    out["profile"] = [[float(z), float(r)] for z, r in zip(c.depth, c.radius)]
    out["text"].append("crater from " + str(shape).splitlines()[0])
    if not heard:
        out["mode"], out["floor"] = "guide", float(c.floor)
        t = trust(c, np.linspace(max(15, 0.2 * c.floor), 0.9 * c.floor, 8), air=air, temps=(0, 50, 100, 150), repeats=8)
        out["trust"] = [{"depth": float(d), "pitch": float(p), "close": float(k), "width": float(w), "verdict": v}
                        for d, p, k, w, v in zip(t.depth, t.pitch, t.close, t.width, t.verdict)]
        out["text"].append("can sound tell you the lava depth here? " + str(t).splitlines()[-1])
        return out
    T = _num(d, "gas_temp")
    temps = ((0, 25, 50, 75, 100, 150, 200) if T is None else (T,) if np.ndim(T) == 0 else tuple(np.linspace(*T, 5)))
    key = (tuple(c.depth), tuple(c.radius), temps, round(lo, 3), round(hi, 3), air.temp_c, not spec)
    if key not in CACHE:
        CACHE.clear()
        CACHE[key] = DepthFinder(c, depths=np.linspace(max(10, 0.12 * c.floor), c.floor, 44), air=air,
                                 band=(lo, hi) if spec else (hz / 4, hz * 4), temps=temps)
    F = CACHE[key]
    fits = [F.fit(*s) for s in spec] if spec else [F.fit_pitch(hz, q, others=np.atleast_1d(more) if more else ())]
    out["mode"], out["floor"] = "depth", float(fits[0].best)
    out["fits"] = [{"best": float(x.best), "ranges": [[float(v) for v in r] for r in x.ranges],
                    "depth": x.depth.tolist(), "p": x.probability.tolist()} for x in fits]
    for x, n in zip(fits, ("before: ", "after: ") if len(fits) > 1 else ("",)):
        out["text"].append(n + str(x).splitlines()[0]); out["warnings"] += [w for w in x.warnings if w not in out["warnings"]]
    if len(spec) > 1:
        out["text"] += str(F.what_changed(spec[0], spec[1])).splitlines()
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        self._send(PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        host = self.headers.get("Origin", "")
        if host and not host.startswith(("http://127.0.0.1:", "http://localhost:")):
            self.send_error(403); return
        try:
            n = int(self.headers["Content-Length"])
            if n > 300e6:
                raise ValueError("that file is too big for the app: use the command line")
            r = answer(json.loads(self.rfile.read(n)))
        except Exception as e:
            r = {"error": str(e) or type(e).__name__}
        self._send(json.dumps(r).encode(), "application/json")

    def log_message(self, *a):
        pass


def run(port=8765, browser=True):
    s = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"cratersong is running at {url}  (close this window or press Ctrl+C to stop)")
    if browser:
        webbrowser.open(url)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
