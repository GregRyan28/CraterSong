"""Download the Kilauea 2018 test data and shrink it to one small file.

Run by double-clicking "Get Kilauea data (Windows).bat", or: python get_data.py
Everything is public. It makes kilauea_2018_small.zip next to this script.
Stopped halfway? Run it again: finished parts are kept.

- Lava level and crater shape: U.S. Geological Survey, doi 10.5066/P9MJY24N
- Lava level 2009-2018: U.S. Geological Survey, doi 10.5066/P9ULRPMM
- Infrasound: Hawaiian Volcano Observatory network (HV), from EarthScope
"""
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import zipfile
import numpy as np

SCIENCEBASE = os.environ.get("KIL_SCIENCEBASE", "https://www.sciencebase.gov/catalog/item/")
IRIS = os.environ.get("KIL_IRIS", "https://service.iris.edu/")
ITEMS = {"laser": "5d842627e4b0c4f70d071a23", "level": "5f8feb0e82ce06b040f1ffa4"}
HERE = Path(os.environ.get("KIL_OUT", Path(__file__).parent))
OUT, RAW = HERE / "small", HERE / "raw"
RATE = 10.0                                     # samples per second kept
DAYS = [datetime(2017, 9, 11)] + [datetime(2018, 4, 20) + timedelta(d) for d in range(22)]
KEEP = {datetime(2017, 9, 11), datetime(2018, 4, 26)}    # days whose full recording is kept
MAX_LINES = 150000


def get(url, tries=4):
    for k in range(tries):
        try:
            return urlopen(Request(url, headers={"User-Agent": "cratersong (research)"}), timeout=180)
        except HTTPError as e:
            if e.code in (204, 400, 404):       # no data, or the request was refused
                with open(OUT / "errors.txt", "a", encoding="utf-8") as f:
                    f.write(f"{e.code} {url}\n{e.read(400).decode(errors='replace')}\n")
                return None
            err = e
        except OSError as e:
            err = e
        time.sleep(3 * (k + 1))
    raise SystemExit(f"\nCould not reach {url.split('?')[0]}\n({err})\nCheck your internet and run it again.")


def thin(src, dst):
    """Keep the first 60 lines, then an even sample, so no guess about columns is needed."""
    with open(src, errors="replace") as f:
        n = sum(1 for _ in f)
    step = max(1, -(-n // MAX_LINES))
    with open(src, errors="replace") as f, open(dst, "w", encoding="utf-8") as g:
        g.write(f"# {src.name}: {n} lines, first 60 kept, then every {step}\n")
        for i, line in enumerate(f):
            if i < 60 or i % step == 0:
                g.write(line)


def usgs():
    for name, item in ITEMS.items():
        r = get(f"{SCIENCEBASE}{item}?format=json")
        if r is None:
            print(f"  {name}: not found, skipped")
            continue
        d = json.load(r)
        files = list(d.get("files", [])) + [f for x in d.get("facets", []) for f in x.get("files", [])]
        for f in files:
            n = Path(f["name"]).name
            dst = OUT / f"{name}__{n}"
            text = n.lower().endswith((".txt", ".csv", ".xml", ".md"))
            if dst.exists() or not text or f.get("size", 0) > 400e6:
                continue
            print(f"  {n} ({f.get('size', 0) / 1e6:.0f} MB)", flush=True)
            tmp = RAW / "part.tmp"
            with get(f["url"]) as r, open(tmp, "wb") as g:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    g.write(b)
            src = RAW / n
            tmp.replace(src)
            if "metadata" in n.lower() or n.lower().endswith((".xml", ".md")):
                dst.write_bytes(src.read_bytes())
            else:
                thin(src, dst)
            src.unlink()


def channels():
    q = urlencode(dict(net="HV", sta="NPT,AHUD", start="2017-09-01", end="2018-06-01", level="channel", format="text"))
    r = get(f"{IRIS}fdsnws/station/1/query?{q}")
    text = r.read().decode() if r else ""
    (OUT / "stations.txt").write_text(text, encoding="utf-8")
    got = set()
    for line in text.splitlines():
        p = line.split("|")
        if len(p) > 3 and not line.startswith("#") and p[3][1:2] == "D":      # ?D?: pressure sensors
            got.add((p[1], p[2].strip() or "--", p[3]))
    got = got or {("AHUD", "01", "BDF")}                                      # named in Thelen et al. 2022
    pick = []
    for s in ("NPT", "AHUD"):
        pick += sorted(g for g in got if g[0] == s)[:2]
    return pick


def read_ascii(text):
    """Join the pieces of an 'ascii1' reply into one evenly spaced day; gaps are nan."""
    y, fs, day, at = None, None, None, 0
    for line in text.splitlines():
        if line.startswith("TIMESERIES"):
            p = [v.strip() for v in line.split(",")]
            fs = float(next(v for v in p if v.endswith("sps")).split()[0])
            t = datetime.fromisoformat(next(v for v in p if v[4:5] == "-" and "T" in v)[:26].rstrip("Z"))
            if y is None:
                day = t.replace(hour=0, minute=0, second=0, microsecond=0)
                y = np.full(int(86400 * fs) + 5, np.nan, "f4")
            at = int(round((t - day).total_seconds() * fs))
        elif line.strip() and y is not None:
            v = [float(x) for x in line.split()]
            if 0 <= at and at + len(v) <= len(y):
                y[at:at + len(v)] = v
            at += len(v)
    return y, fs


def infrasound():
    for sta, loc, cha in channels():
        for day in DAYS:
            dst = OUT / f"sound_{sta}_{loc.strip('-')}_{cha}_{day:%Y%m%d}.npz"
            if dst.exists():
                continue
            q = urlencode(dict(net="HV", sta=sta, loc=loc, cha=cha, starttime=f"{day:%Y-%m-%dT00:00:00}",
                               endtime=f"{day + timedelta(1):%Y-%m-%dT00:00:00}", demean="true", decimate=RATE))
            for word in ("format", "output"):               # the service's own pages use both names
                r = get(f"{IRIS}irisws/timeseries/1/query?{q}&{word}=ascii1")
                if r:
                    break
            y, fs = read_ascii(r.read().decode()) if r else (None, None)
            print(f"  {sta} {cha} {day:%d %b %Y}: " + ("no data" if y is None else f"{100 * np.isfinite(y).mean():.0f}% of the day"), flush=True)
            if y is None:
                continue
            save = dict(rate=fs)
            n, w = int(600 * fs), int(40 * fs)              # 10 minute pieces, 40 s windows
            win = np.hanning(w)
            P = np.full((len(y) // n, w // 2 + 1), np.nan, "f4")
            for i in range(len(P)):
                c = [y[a:a + w] for a in range(i * n, (i + 1) * n - w + 1, w // 2)]
                c = [np.abs(np.fft.rfft((v - v.mean()) * win)) ** 2 for v in c if np.isfinite(v).all()]
                if len(c) > 8:
                    P[i] = np.median(c, 0)
            save.update(f=np.fft.rfftfreq(w, 1 / fs).astype("f4"), power=P)
            if day in KEEP:
                save["pressure_counts"] = y
            np.savez_compressed(dst, **save)


def main():
    OUT.mkdir(parents=True, exist_ok=True); RAW.mkdir(exist_ok=True)
    print("1 of 3: lava level and crater shape (about 220 MB, the slow part)")
    usgs()
    print("2 of 3: infrasound")
    infrasound()
    print("3 of 3: packing")
    z = HERE / "kilauea_2018_small.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(OUT.iterdir()):
            f.write(p, p.name)
    print(f"\nDone: {z} ({z.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
