"""Read a crater from almost any file and turn it into a radius profile.

Profiles   .csv .txt        two columns: depth_m, radius_m from the rim down
Points     .csv .txt .xyz   three columns: x, y, elevation (metres)
Grids      .asc .tif        elevation maps (GeoTIFF needs `pip install tifffile`)
Meshes     .stl .obj        3D models, z up, metres (use scale= for other units)

Real craters are not round. At each level the opening is replaced by the circle
with the same area, which is what matters for long sound waves. Anything hidden
under an overhang cannot be seen in a map and is left out: use a profile then.
"""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from .model import Air, Crater


@dataclass
class Shape:
    crater: Crater
    source: str
    rim_elevation: float = float("nan")
    rim_relief: float = 0.0             # rim height variation / depth
    stretch: float = 1.0                # longest / shortest width of the rim
    centre: tuple = (0.0, 0.0)
    warnings: list = field(default_factory=list)

    def __str__(self):
        c = self.crater
        s = (f"{self.source}: rim radius {c.radius[0]:.0f} m, depth {c.depth[-1]:.0f} m, "
             f"floor radius {c.radius[-1]:.0f} m")
        return "\n".join([s] + ["warning: " + w for w in self.warnings])


def load(path, gas=None, scale=1.0, centre=None, search=None, extend=0.0):
    """Read a crater file. `centre` (x, y) and `search` (m) help if the map has
    other hollows; `extend` adds a straight shaft below the visible floor (m)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".stl", ".obj"):
        g = _grid_from_mesh(*(_stl(path) if ext == ".stl" else _obj(path)), scale)
    elif ext == ".asc":
        g = _asc(path, scale)
    elif ext in (".tif", ".tiff"):
        g = _tif(path, scale)
    elif ext in (".csv", ".txt", ".xyz"):
        a = _table(path)
        if a.shape[1] == 2:
            s = Shape(Crater(*_clean(a * scale), gas=gas or Air(100.0)), path.name)
            return _extended(s, extend)
        g = _grid_from_points(a[:, :3] * scale)
    else:
        raise ValueError(f"can't read {ext or 'this'} files: use csv, txt, xyz, asc, tif, stl or obj")
    return _extended(from_grid(*g, gas=gas, centre=centre, search=search, source=path.name), extend)


def _extended(s, extend):
    if extend > 0:
        c = s.crater
        s.crater = Crater(np.r_[c.depth, c.depth[-1] + extend], np.r_[c.radius, c.radius[-1]], gas=c.gas)
    return s


def _clean(a):
    a = a[np.argsort(a[:, 0], kind="stable")]
    z, i = np.unique(a[:, 0], return_index=True)
    return z - z[0], a[i, 1]


def _table(path):
    rows = []
    for line in open(path, encoding="utf-8-sig"):
        p = line.replace(",", " ").replace(";", " ").replace("\t", " ").split()
        try:
            rows.append([float(v) for v in p])
        except ValueError:
            if rows:
                raise ValueError(f"{path.name}: couldn't read the line {line.strip()[:50]!r}")
    rows = [r for r in rows if r]
    n = {len(r) for r in rows}
    if len(n) != 1 or min(n) < 2 or len(rows) < 2:
        raise ValueError(f"{path.name}: expected two columns (depth, radius) or three (x, y, elevation)")
    return np.array(rows)


# ---- file readers: each returns x (1D), y (1D), Z[y, x] --------------------

def _asc(path, scale):
    head, n = {}, 0
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) == 2 and p[0][0].isalpha():
                head[p[0].lower()] = float(p[1]); n += 1
            else:
                break
    Z = np.loadtxt(path, skiprows=n, ndmin=2)[::-1]
    Z[Z == head.get("nodata_value", -9999)] = np.nan
    d = head["cellsize"]
    if d < 0.01:
        raise ValueError("this grid is in degrees: reproject it to metres first")
    return np.arange(Z.shape[1]) * d * scale, np.arange(Z.shape[0]) * d * scale, Z * scale


def _tif(path, scale):
    try:
        import tifffile
    except ImportError:
        raise ValueError("reading GeoTIFFs needs one more package: pip install tifffile")
    with tifffile.TiffFile(path) as t:
        page = t.pages[0]
        Z = np.squeeze(page.asarray()).astype(float)[::-1]
        size, nod = (page.tags[k].value if k in page.tags else None for k in (33550, 42113))
    if Z.ndim != 2:
        raise ValueError("expected a one-band elevation map")
    if size is None:
        raise ValueError("this TIFF has no pixel size: is it an elevation map?")
    dx, dy = size[:2]
    if dx < 0.01:
        raise ValueError("this map is in degrees: reproject it to metres first")
    if nod is not None:
        Z[Z == float(str(nod).strip("\x00 "))] = np.nan
    Z[Z < -1e4] = np.nan
    return np.arange(Z.shape[1]) * dx * scale, np.arange(Z.shape[0]) * dy * scale, Z * scale


def _stl(path):
    raw = path.read_bytes()
    n = int.from_bytes(raw[80:84], "little") if len(raw) > 84 else -1
    if len(raw) == 84 + 50 * n:
        d = np.frombuffer(raw, np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), offset=84)
        v = d["v"].reshape(-1, 3).astype(float)
    else:
        v = np.array([l.split()[1:4] for l in raw.decode("ascii", "replace").splitlines()
                      if l.strip().startswith("vertex")], float)
    if not len(v):
        raise ValueError(f"{path.name}: no triangles found")
    return v, np.arange(len(v)).reshape(-1, 3)


def _obj(path):
    v, tri = [], []
    for line in open(path):
        p = line.split()
        if p[:1] == ["v"]:
            v.append([float(q) for q in p[1:4]])
        elif p[:1] == ["f"]:
            i = [int(q.split("/")[0]) for q in p[1:]]
            i = [k - 1 if k > 0 else len(v) + k for k in i]
            tri += [[i[0], i[k], i[k + 1]] for k in range(1, len(i) - 1)]
    if not tri:
        raise ValueError(f"{path.name}: no faces found")
    return np.array(v, float), np.array(tri)


def _grid_from_mesh(v, tri, scale, n=240):
    """Height map: the highest surface over each grid point."""
    v = v * scale
    lo, hi = v.min(0), v.max(0)
    d = max(hi[0] - lo[0], hi[1] - lo[1]) / n
    x, y = np.arange(lo[0], hi[0] + d / 2, d), np.arange(lo[1], hi[1] + d / 2, d)
    Z = np.full((len(y), len(x)), -np.inf)
    for a, b, c in v[tri]:
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-12:
            continue                                      # vertical wall
        i0, i1 = np.searchsorted(x, [min(a[0], b[0], c[0]) - 1e-9, max(a[0], b[0], c[0]) + 1e-9])
        j0, j1 = np.searchsorted(y, [min(a[1], b[1], c[1]) - 1e-9, max(a[1], b[1], c[1]) + 1e-9])
        if i0 == i1 or j0 == j1:
            continue
        X, Y = np.meshgrid(x[i0:i1], y[j0:j1])
        s = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / det
        t = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / det
        z = a[2] + s * (b[2] - a[2]) + t * (c[2] - a[2])
        ok = (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9)
        w = Z[j0:j1, i0:i1]
        w[ok] = np.maximum(w[ok], z[ok])
    Z[~np.isfinite(Z)] = np.nan
    return x, y, Z


def _grid_from_points(p, n=240):
    lo, hi = p.min(0), p.max(0)
    side = max(hi[0] - lo[0], hi[1] - lo[1])
    spacing = np.sqrt((hi[0] - lo[0]) * (hi[1] - lo[1]) / len(p))
    d = max(side / n, spacing)
    x, y = np.arange(lo[0], hi[0] + d / 2, d), np.arange(lo[1], hi[1] + d / 2, d)
    X, Y = np.meshgrid(x, y)
    k = min(4, len(p))
    r, i = cKDTree(p[:, :2]).query(np.c_[X.ravel(), Y.ravel()], k=k)
    w = 1 / (r + 1e-3 * d) ** 2
    Z = np.sum(w * p[i, 2], 1) / w.sum(1)
    Z[r[:, 0] > 3 * d] = np.nan
    return x, y, Z.reshape(X.shape)


# ---- surface to profile ----------------------------------------------------

def from_grid(x, y, Z, gas=None, centre=None, search=None, source="grid", step=None):
    """Find the crater in an elevation map and measure its area at every level."""
    x, y, Z = np.asarray(x, float), np.asarray(y, float), np.asarray(Z, float)
    dx, dy = abs(x[1] - x[0]), abs(y[1] - y[0])
    X, Y = np.meshgrid(x, y)
    warn = []
    fine = np.where(np.isfinite(Z), Z, np.nanmax(Z))
    if centre is None:
        centre = _deepest_hollow(fine, X, Y)
    cx, cy = centre
    edge = min(cx - x.min(), x.max() - cx, cy - y.min(), y.max() - cy)
    search = min(search or edge, max(edge, 3 * max(dx, dy)))
    # the rim: the highest point looking outward in each direction
    th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    rr = np.arange(0, search, min(dx, dy) / 2)
    XI = (cx + np.outer(np.cos(th), rr) - x[0]) / (x[1] - x[0])
    YI = (cy + np.outer(np.sin(th), rr) - y[0]) / (y[1] - y[0])
    ray = ndimage.map_coordinates(fine, [YI, XI], order=1, mode="nearest")
    crest = _crest(ray)
    r_rim = ndimage.median_filter(rr[crest], 15, mode="wrap")
    z_rim = ray[np.arange(360), crest]
    floor = float(np.min(ray[:, rr <= max(np.median(r_rim) * 0.5, 2 * dx)]))
    level = float(np.median(z_rim))
    depth = level - floor
    if depth <= 2 * max(1e-9, np.nanstd(ray[:, :2])) or depth < 0.02 * np.median(r_rim):
        raise ValueError("no crater found: try giving centre=(x, y) and search=radius")
    if np.mean(crest >= len(rr) - 2) > 0.2:
        warn.append("the rim runs off the edge of the map")
    R = np.hypot(X - cx, Y - cy)
    A = np.mod(np.arctan2(Y - cy, X - cx), 2 * np.pi)
    inside = R <= np.interp(A, np.r_[th, 2 * np.pi], np.r_[r_rim, r_rim[0]])
    zi = np.sort(fine[inside])
    step = step or max(depth / 80, 0.5)
    zz = np.append(np.arange(0, depth, step), depth)
    # area of the opening at each level, from the heights inside the rim
    area = np.searchsorted(zi, level - zz + 1e-9, side="right") * dx * dy
    full = inside.sum() * dx * dy
    area[0] = max(area[0], 0.5 * (area[0] + full))        # part of the rim stands above its median
    radius = np.maximum(np.sqrt(area / np.pi), 0.5 * min(dx, dy))
    flat = np.searchsorted(zi, floor + 0.03 * depth) * dx * dy
    radius = np.maximum(np.maximum.accumulate(radius[::-1])[::-1], np.sqrt(flat / np.pi))
    relief = float(np.percentile(z_rim, 90) - np.percentile(z_rim, 10)) / depth
    width = r_rim[:180] + r_rim[180:]
    stretch = float(np.percentile(width, 95) / np.percentile(width, 5))
    if relief > 0.35:
        warn.append(f"the rim height varies by {100 * relief:.0f}% of the depth, so expect a less exact pitch")
    if stretch > 1.5:
        warn.append(f"the crater is {stretch:.1f} times longer than it is wide, so expect a less exact pitch")
    return Shape(Crater(zz, radius, gas=gas or Air(100.0)), source, level, relief, stretch, (cx, cy), warn)


def _deepest_hollow(Z, X, Y):
    """Fill the map with water; the crater is where the water is deepest."""
    from heapq import heapify, heappop, heappush
    k = max(1, int(np.ceil(max(Z.shape) / 150)))
    z = Z[::k, ::k]
    ny, nx = z.shape
    fill = np.full(z.shape, np.inf)
    edge = np.zeros(z.shape, bool); edge[[0, -1]] = True; edge[:, [0, -1]] = True
    fill[edge] = z[edge]
    q = [(z[j, i], j, i) for j, i in zip(*np.nonzero(edge))]
    heapify(q)
    while q:
        h, j, i = heappop(q)
        for a, b in ((j - 1, i), (j + 1, i), (j, i - 1), (j, i + 1)):
            if 0 <= a < ny and 0 <= b < nx and fill[a, b] == np.inf:
                fill[a, b] = max(h, z[a, b]); heappush(q, (fill[a, b], a, b))
    w = fill - z
    if w.max() <= 0:
        raise ValueError("no closed hollow in this map: give centre=(x, y)")
    lab, _ = ndimage.label(w > 0.5 * w.max())
    m = lab == lab[np.unravel_index(w.argmax(), w.shape)]
    low = m & (z <= z[m].min() + 0.1 * w.max())
    return float(X[::k, ::k][low].mean()), float(Y[::k, ::k][low].mean())


def _crest(ray):
    """First true summit going outward on each ray (stop once the ground has
    dropped well below it), so distant higher peaks are not mistaken for the rim."""
    out = np.empty(len(ray), int)
    for i, z in enumerate(ray):
        top = np.maximum.accumulate(z)
        rise = top - z[0]
        gone = np.flatnonzero((top - z > 0.15 * np.maximum(rise, 1e-9)) & (rise > 0.5 * (z.max() - z[0])))
        out[i] = int(z[:gone[0] + 1].argmax()) if gone.size else int(z.argmax())
    return out
