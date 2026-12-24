"""Every number quoted in the README is guarded here."""
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from cratersong import (Air, Crater, DepthFinder, audio, fdtd, ground_response,
                        listening_guide, loudest, overtones, pitch, response, trust)
from cratersong import model, multimodal

HERE = Path(__file__).parent
PROFILE = HERE.parent / "examples" / "villarrica_profile.csv"
A = Air(15.0)


def read(name):
    return np.loadtxt(HERE / "data" / name, delimiter=",", skiprows=1)


def villarrica(floor=None, gas=None):
    g = np.loadtxt(PROFILE, delimiter=",", skiprows=1)
    return Crater(g[:, 0], g[:, 1], floor, gas or Air(0.0))


class SimAir:                       # fixed properties used by the 3D simulations
    c, rho, pressure = 340.0, 1.22, 101325.0


# ---- physics ---------------------------------------------------------------

def test_narrow_pipe_matches_textbook():
    f = np.linspace(0.40, 0.43, 4000)
    y = abs(response(Crater.cylinder(5, 200, gas=A), f, air=A))
    assert f[y.argmax()] == pytest.approx(A.c / (4 * (200 + 8 * 5 / (3 * np.pi))), rel=2e-3)


def test_one_mode_radiation_is_a_piston():
    ka, Z = multimodal._radiation_table(6)
    exact = model.radiation_impedance(ka * A.c / (2 * np.pi), 1.0, A) * np.pi / (A.rho * A.c)
    np.testing.assert_allclose(Z[:, 0, 0], exact, rtol=1e-6)


@pytest.mark.parametrize("gas", [A, Air(200.0)])
def test_energy_in_equals_energy_radiated(gas):
    c, f = Crater.funnel(100, 30, 60, 150, gas=gas), np.linspace(0.1, 2.5, 60)
    U, P = multimodal.outlet_flow(c, f, A)
    a = multimodal.mouth(c)
    Z = A.rho * A.c / (np.pi * a * a) * multimodal._radiation(2 * np.pi * f / A.c * a, 6)
    out = np.einsum("fi,fij,fj->f", U.conj(), Z, U).real
    np.testing.assert_allclose(out, P[:, 0].real, rtol=1e-5)


def test_converged_in_modes_and_slices():
    f = np.linspace(0.2, 2.0, 80)
    a = abs(response(villarrica(120), f))
    b = abs(response(villarrica(120), f, modes=12, dz=0.5))
    assert np.max(abs(a / b - 1)) < 0.05


def test_near_field_tends_to_far_field():
    f = np.linspace(0.2, 2.0, 20)
    near = abs(ground_response(villarrica(120), f, 1e5, A))
    np.testing.assert_allclose(near, abs(response(villarrica(120), f, 1e5, A)), rtol=1e-3)


@pytest.mark.parametrize("floor", [100, 140])
def test_funnel_pitch_matches_wave_simulation(floor):
    c, f = villarrica(floor), np.linspace(0.2, 1.8, 600)
    s = fdtd.simulate(c, Air(0.0), sigma=0.15, t_end=20)
    w = model.gaussian(f, 0.3)
    sim = f[(fdtd.spectrum(s, f) * w).argmax()]
    assert f[(abs(response(c, f, 600, Air(0.0))) * w).argmax()] == pytest.approx(sim, rel=0.025)


# ---- other people's 3D simulations (infraFDTD) -----------------------------

@pytest.mark.parametrize("station", range(7))
def test_villarrica_3d_simulation(station):
    d, g = read("villarrica_3d_sim.csv"), read("villarrica_3d_profile.csv")
    f, c = d[:, 0], Crater(g[:, 0], g[:, 1], None, SimAir())
    mine = abs(ground_response(c, f, 97.0, SimAir())) * d[:, 1]
    r = np.log(mine / d[:, 2 + station])[f < 1.7]
    assert np.std(r) < 0.10                               # shape of the spectrum
    assert abs(mine.max() / d[:, 2 + station].max() - 1) < 0.25


def test_cone_3d_simulation():
    f, src, p = read("cone_3d_sim.csv").T
    c = Crater.cone(100, 10, 200, gas=SimAir())
    r = (abs(ground_response(c, f, 200.0, SimAir())) * src / p)[f < 0.9]
    np.testing.assert_allclose(r, 1, atol=0.06)


# ---- against the published flat-wave model (CRes) ---------------------------

def test_flat_wave_model_is_a_fair_stand_in_for_cres():
    d, c = read("cres_villarrica.csv"), villarrica(gas=SimAir())
    puff = 1 / (1 + (2 * np.pi * d[:, 0] * 0.3) ** 2)
    top = lambda y: d[(y * puff).argmax(), 0]
    for i, depth in enumerate((60, 80, 100, 120, 140, 160), 1):
        mine = abs(model.response(c.with_floor(depth), d[:, 0], air=SimAir()))
        assert top(mine) == pytest.approx(top(d[:, i]), rel=0.03)


def test_pitch_against_cres():
    """Truth: the wave simulation at 340 m/s, lava 60 to 160 m down."""
    d, c = read("cres_villarrica.csv"), villarrica(gas=SimAir())
    puff = 1 / (1 + (2 * np.pi * d[:, 0] * 0.3) ** 2)
    top = lambda y: d[(y * puff).argmax(), 0]
    for i, (depth, sim) in enumerate(((60, .86), (80, .94), (100, .88), (120, .80), (140, .69), (160, .605)), 1):
        assert abs(top(abs(response(c.with_floor(depth), d[:, 0], air=SimAir()))) / sim - 1) < 0.025
        assert abs(top(d[:, i]) / sim - 1) > 0.05


def test_error_map():
    """New solver against stored wave simulations of 54 craters, at least 1 rim radius deep."""
    e = read("error_map.csv")
    f = np.linspace(0.12, 3.2, 900)
    puff = 1 / (1 + (2 * np.pi * f * 0.15) ** 2)
    for shaft, wall, ratio, sim in e[e[:, 2] >= 1.5][:, :4]:
        h = max(100 * (1 - shaft) * np.tan(np.radians(wall)), 1.0)
        c = Crater([0, h, 900], [100, 100 * shaft, 100 * shaft], 100 * ratio, Air(50.0))
        y = abs(response(c, f, air=Air(10.0))) * puff
        near = abs(f / sim - 1) < 0.1                     # some have two almost equal notes
        k = np.flatnonzero(near)[y[near].argmax()]
        assert abs(f[k] / sim - 1) < 0.04 and y[k] > 0.8 * y.max()


# ---- craters in craters, energy loss, roaring ------------------------------

def test_crater_inside_a_crater_matches_wave_simulation():
    c = Crater([0, 38, 40, 130], [208, 200, 60, 60], None, A)
    f = np.linspace(0.2, 1.8, 200)
    w = model.gaussian(f, 0.15)
    s = fdtd.spectrum(fdtd.simulate(c, A, sigma=0.12, t_end=22, dx=5, size=1800, receiver=900), f) * w
    mine = abs(ground_response(c, f, 900, A, modes=10)) * w
    assert np.corrcoef(s, mine)[0, 1] > 0.98
    assert mine.max() == pytest.approx(s.max(), rel=0.1)


def test_energy_loss_matches_a_damped_wave_simulation():
    c, f = Crater.funnel(90, 30, 60, 150, gas=Air(50.0)), np.linspace(0.3, 1.2, 300)
    decay = 0.3
    s = pitch(f, fdtd.spectrum(fdtd.simulate(c, Air(10.0), sigma=0.1, t_end=16, decay=decay), f), (0.3, 1.2))
    m = pitch(f, abs(response(c, f, 600, Air(10.0), loss=2 * decay / (2 * np.pi * s[0]))), (0.3, 1.2))
    assert m[0] == pytest.approx(s[0], rel=0.03) and m[1] == pytest.approx(s[1], rel=0.1)


def exam_two(name, solver, n=None):
    """Simulated 20-minute recordings: puffs or steady roar, wind, energy loss, a
    slightly wrong map, and a third of them craters inside craters."""
    h, hits, widths = np.load(HERE / "data" / name), 0, []
    f = h["f"]
    for i, D in enumerate(h["depth"][:n]):
        ok = np.isfinite(h["z"][i])
        c = Crater(h["z"][i][ok], h["r"][i][ok])
        p = pitch(f, h["amp"][i], (0.12, 4))[0]
        F = DepthFinder(c, depths=np.linspace(max(0.25 * D, 8), min(1.9 * D, c.depth[-1]), 56), air=Air(10.0),
                        band=(max(0.08, p / 2), min(4.4, p * 4)), solver=solver)
        x = F.fit(f, h["amp"][i])
        hits += any(a <= D <= b for a, b, _ in x.ranges)
        widths.append(sum(b - a for a, b, _ in x.ranges) / D)
    return hits, np.median(widths)


def test_second_exam():
    """The first 18 of 48, to save time: python examples/validate.py runs them all."""
    hits, width = exam_two("hidden_recordings.npz", "multimodal", 18)
    assert hits >= 16 and width < 0.35


def test_trust_check():
    t = trust(villarrica(gas=Air(100.0)), [40, 150], air=A, temps=(0, 50, 100), repeats=6)
    assert t.verdict[0] == "no" and t.verdict[1] == "yes"
    assert "trust 1" in str(t)
    c = read("trust_check.csv")                           # 144 hidden craters: does the verdict come true?
    yes = (c[:, 0] >= 0.9) & (c[:, 1] <= 0.5)
    no = (c[:, 0] < 0.6) | (c[:, 1] > 1.0)
    right = lambda m: np.mean(c[m, 2] < 0.2)
    assert right(yes) > 0.9 > right(~yes & ~no) > 0.6 > right(no)


def test_overtones_narrow_the_answer():
    shape = lambda d: Crater([0, 30, 250], [50, 20, 20], d, Air(50.0))
    c, f = shape(180), np.linspace(0.1, 4.0, 1200)
    y = abs(response(c, f, air=A)) / (1 + (2 * np.pi * f * 0.05) ** 2)
    p, _ = pitch(f, y, (0.2, 4))
    high = overtones(f, y, (0.2, 4))
    assert high
    F = DepthFinder(shape(None), air=A, band=(p / 4, p * 4))
    size = lambda r: sum(b - a for a, b, _ in r.ranges)
    one, both = F.fit_pitch(p), F.fit_pitch(p, others=high)
    assert size(both) < size(one) and any(a <= 180 <= b for a, b, _ in both.ranges)


def test_depths_below_the_map_are_refused():
    with pytest.raises(ValueError):
        DepthFinder(villarrica(), depths=[100, 5000])


@pytest.fixture(scope="module")
def finders():
    g = read("villarrica_3d_profile.csv")
    c = Crater(np.r_[g[:, 0], 172], np.r_[g[:, 1], g[-1, 1]])
    kw = dict(band=(0.4, 2.0), air=Air(14.5), temps=(0, 14.5, 30, 50, 75, 100))
    return DepthFinder(c, **kw), DepthFinder(c, solver="1d", **kw)


@pytest.mark.parametrize("station", range(7))
def test_finds_known_depth(finders, station):
    d = read("villarrica_3d_sim.csv")
    good, old = (F.fit(d[:, 0], d[:, 2 + station]) for F in finders)
    inside = lambda r: any(a <= 92 <= b for a, b, _ in r.ranges)
    assert inside(good) and not inside(old)


# ---- real recordings -------------------------------------------------------

def test_villarrica_2015_lava_rise():
    d = read("villarrica_2015_recorded.csv")
    F = DepthFinder(villarrica(), air=Air(14.5), temps=(0, 25, 50, 75, 100))
    feb, mar = F.fit(d[:, 0], d[:, 1]), F.fit(d[:, 0], d[:, 2])
    assert feb.misfit < 0.06 and mar.misfit < 0.08
    assert 120 < feb.ranges[0][0] and feb.ranges[-1][1] < 155
    assert mar.ranges[-1][1] < 135 and mar.ranges[0][0] < 70


def test_etna_2021_note_collapses_in_the_flare():
    """Sciotto et al. 2022: 3 Hz with magma at 78 +- 8 m, then the note vanished."""
    air = Air(-7.5)
    etna = lambda d: Crater([0, 58, 320], [65, 10, 10], d, Air(200.0))
    f3, q3 = loudest(etna(80), 0.1, air, fmax=6)
    assert f3 == pytest.approx(3.0, rel=0.05) and q3 > 4
    assert loudest(etna(66), 0.1, air, fmax=6)[1] < 2


# ---- tools -----------------------------------------------------------------

def test_guide_flags_the_two_depth_trap():
    t = listening_guide(villarrica(gas=Air(100.0)), np.arange(40, 181, 10.0))
    assert t[t[:, 0] == 60, 4] and t[t[:, 0] == 130, 4] and not t[-1, 4]


def test_noise_is_not_mistaken_for_an_answer():
    y = np.random.default_rng(0).normal(size=6000)
    r = DepthFinder(villarrica(), air=A, temps=(0, 50, 100)).fit_recording(y, 10.0)
    assert r.warnings


def test_recording_round_trip(tmp_path):
    """Make noisy sound at a known depth, save it, and get the depth back."""
    y = audio.rising_lake(villarrica(150, Air(50.0)), [150], minutes=20, rate=0.3, fs=20.0, air=A)
    y += np.random.default_rng(1).normal(scale=0.1 * y.std(), size=len(y))
    p = tmp_path / "rec.txt"
    np.savetxt(p, y)
    out = subprocess.run([sys.executable, "-m", "cratersong", "depth", str(PROFILE), str(p), "--fs", "20",
                          "--gas-temps", "50"], capture_output=True, text=True, check=True).stdout
    print(out)
    lo, hi = out.split("range: ")[1].split(" m")[0].split("-")
    assert float(lo) <= 150 <= float(hi)


@pytest.mark.parametrize("bad", [([10, 0], [5, 5]), ([0, 10], [5, -1]), ([1, 10], [5, 5])])
def test_bad_profiles_rejected(bad):
    with pytest.raises(ValueError):
        Crater(*bad)


# ---- any crater file -------------------------------------------------------

from cratersong import load, shapes, solve                      # noqa: E402


def bowl(n=81, half=200.0, off=(0.0, 0.0)):
    """A cone-shaped crater, rim radius 100 m, depth 80 m, in a gentle hill."""
    x = np.linspace(-half, half, n)
    X, Y = np.meshgrid(x, x)
    r = np.hypot(X - off[0], Y - off[1])
    return x, x, np.where(r < 100, 1000 - 80 * (1 - r / 100), 1000 - 0.3 * (r - 100))


def write_mesh(path, x, y, Z):
    ny, nx = Z.shape
    v = np.array([(x[i], y[j], Z[j, i]) for j in range(ny) for i in range(nx)])
    q = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx - 1)]
    if path.suffix == ".obj":
        path.write_text("".join(f"v {a} {b} {c}\n" for a, b, c in v) + "".join("f " + " ".join(str(k + 1) for k in f) + "\n" for f in q))
    else:
        t = np.array([[v[a], v[b], v[c]] for f in q for a, b, c in (f[:3], (f[0], f[2], f[3]))], "<f4")
        d = np.zeros(len(t), np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
        d["v"] = t.reshape(len(t), 9)
        path.write_bytes(b"\0" * 80 + np.uint32(len(t)).tobytes() + d.tobytes())


@pytest.mark.parametrize("kind", ["asc", "xyz", "stl", "obj", "tif"])
def test_same_crater_from_every_format(tmp_path, kind):
    x, y, Z = bowl(off=(20.0, -10.0))
    p = tmp_path / f"c.{kind}"
    if kind == "asc":
        p.write_text(f"ncols {len(x)}\nnrows {len(y)}\nxllcorner 0\nyllcorner 0\ncellsize {x[1]-x[0]}\nNODATA_value -9999\n"
                     + "\n".join(" ".join(f"{v:.3f}" for v in row) for row in Z[::-1]))
    elif kind == "xyz":
        X, Y = np.meshgrid(x, y)
        np.savetxt(p, np.c_[X.ravel(), Y.ravel(), Z.ravel()])
    elif kind == "tif":
        t = pytest.importorskip("tifffile")
        t.imwrite(p, Z[::-1].astype("f4"), extratags=[(33550, 12, 3, (float(x[1] - x[0]),) * 2 + (0.0,), True)])
    else:
        write_mesh(p, x, y, Z)
    s = load(p)
    c = s.crater
    assert c.depth[-1] == pytest.approx(80, abs=5)
    assert c.radius[0] == pytest.approx(100, abs=6)
    assert c.at(40.0) == pytest.approx(50, abs=5)
    assert not s.warnings


def test_no_crater_is_an_error():
    x = np.linspace(0, 100, 50)
    with pytest.raises(ValueError):
        shapes.from_grid(x, x, np.add.outer(x, x))


def test_villarrica_straight_from_the_map():
    s = load(HERE.parent / "examples" / "villarrica_map.asc", gas=SimAir())
    d = read("villarrica_3d_sim.csv")
    f = np.linspace(0.3, 2.0, 400)
    src = np.interp(f, d[:, 0], d[:, 1])
    mine = f[(abs(ground_response(s.crater, f, 97.0, SimAir())) * src).argmax()]
    assert mine == pytest.approx(0.91, rel=0.04)


def test_erebus_lopsided_crater_from_the_map():
    d = np.load(HERE / "data" / "erebus_3d_sim.npz")
    s = shapes.from_grid(d["x"], d["y"], d["z"], gas=SimAir())
    mine = abs(ground_response(s.crater, d["f"], 1252.0, SimAir())) * d["source"]
    assert d["f"][mine.argmax()] == pytest.approx(d["f"][d["p"].argmax()], rel=0.07)


# ---- working backwards -----------------------------------------------------

@pytest.fixture(scope="module")
def exam():
    """24 random craters, simulated with fdtd.py, never used to adjust anything."""
    h = np.load(HERE / "data" / "hidden_craters.npz")
    f, air, known, unknown = np.arange(0.2, 4.01, 0.05), Air(10.0), 0, 0
    for i in range(24):
        amp, D = h["amp"][i], h["D"][i]
        p = pitch(f, amp, (0.2, 4))[0]
        band = (max(0.2, p / 2), min(4, p * 4))
        c = Crater(np.r_[h["z"][i], h["z"][i][-1] * 1.8], np.r_[h["r"][i], h["r"][i][-1]])
        x = DepthFinder(c, depths=np.linspace(0.15, 1.8, 42) * D, air=air, band=band).fit(f, amp)
        known += any(a <= D <= b for a, b, _ in x.ranges)
        r = solve(f, amp, air=air, band=band, rim=(0.93 * h["a"][i], 1.07 * h["a"][i]), gas_temp=(0, 200)).ranges["depth"]
        unknown += r[0] <= D <= r[2]
    return known, unknown


def test_ninety_percent_means_ninety_percent(exam):
    assert exam[0] >= 20 and exam[1] >= 20                # 22 and 22 when released


def test_cotopaxi():
    """Johnson et al. 2018: 0.2 Hz, Q about 10, radius about 125 m, about 300 m deep."""
    f, q = loudest(Crater.cylinder(125, 300, gas=Air(15.0)), 0.3, Air(5.0), fmin=0.03, fmax=0.45)
    assert f == pytest.approx(0.2, rel=0.1)
    r = solve(pitch=0.2, q=10, rim=125, shaft=125, gas_temp=(4, 32), air=Air(5.0)).ranges["depth"]
    assert r[0] <= 300 <= r[2] and r[2] - r[0] < 120


def test_library_matches_direct_calculation():
    from cratersong import backwards as b
    P, G = b._library()
    for i in (0, 777, 4000):
        np.testing.assert_allclose(G[i], b._tune(P[i]), rtol=0.03)


def test_what_changed():
    d = read("villarrica_2015_recorded.csv")
    F = DepthFinder(villarrica(), air=Air(14.5), temps=(0, 25, 50, 75, 100))
    a, b = (d[:, 0], d[:, 1]), (d[:, 0], d[:, 2])
    up = F.what_changed(a, b)
    assert up.p_lava > 0.85 and up.p_up > 0.95 and 40 < up.rise < 80
    down = F.what_changed(b, a)
    assert down.rise == pytest.approx(-up.rise, abs=5)
    assert F.what_changed(a, a).p_same > 0.4              # nothing changed: says so


def test_impossible_measurements_are_refused():
    with pytest.raises(ValueError):
        solve(pitch=1.0, rim=20, shaft=300)
    with pytest.raises(ValueError):
        solve(pitch=1.0, rimm=20)


def test_app_answers():
    import base64
    from cratersong.app import answer
    f = {"name": "v.csv", "data": base64.b64encode(PROFILE.read_bytes()).decode()}
    assert answer({"pitch": "0.75", "rim": "90 100"})["mode"] == "backwards"
    r = answer({"crater": f, "pitch": "0.75", "gas_temp": "50"})
    assert r["mode"] == "depth" and r["fits"][0]["ranges"]
    g = answer({"crater": f, "gas_temp": ""})
    assert g["mode"] == "guide" and len(g["trust"]) == 8
    assert answer({"crater": f, "pitch": "0.6", "others": "1.6"})["fits"][0]["ranges"]
    with pytest.raises(ValueError):
        answer({})


def test_audio_with_very_short_puffs():
    y = audio.impulse(villarrica(140), seconds=30, sigma=0.02, air=A)
    assert np.all(np.isfinite(y)) and np.abs(y).max() > 0
