"""What cratersong expects to hear at Kilauea, 2018. Written before seeing the data.

Shape from published sizes (USGS Professional Paper 1867-A, NPS, Wikipedia): a lava lake pit of about 42,000 square metres
(radius 116 m) in the floor of the old Halema'uma'u, about 770 x 900 m across
and 85 m deep. The laser scan will replace this.

Run: python predict.py   (writes prediction.csv)
"""
from pathlib import Path
import numpy as np
from cratersong import Air, Crater
from cratersong.multimodal import response_at_depths

PIT, OUTER, STEP = 116.0, 417.0, 85.0


def crater(gas=15.0, nested=True):
    if nested:
        return Crater([0, STEP - 5, STEP, STEP + 400], [OUTER, OUTER - 10, PIT, PIT], None, Air(gas))
    return Crater([0, 400], [PIT, PIT], None, Air(gas))


def peaks(f, y, least=0.3):
    k = [i for i in range(1, len(f) - 1) if y[i] > y[i - 1] and y[i] >= y[i + 1] and y[i] > least * y.max()]
    return [f[i] for i in sorted(k, key=lambda i: -y[i])]


def table(levels, source=0.15):
    f = np.arange(0.12, 1.8, 0.004)
    puff = 1 / (1 + (2 * np.pi * f * source) ** 2)
    rows = []
    for nested in (True, False):
        for gas in (15.0, 100.0):
            Y = np.abs(response_at_depths(crater(gas, nested), f, (STEP if nested else 0) + levels,
                                          air=Air(15.0), modes=10, dz=3)) * puff
            rows += [[nested, gas, d] + (peaks(f, y) + [np.nan] * 3)[:3] for d, y in zip(levels, Y)]
    return np.array(rows, float)


if __name__ == "__main__":
    t = table(np.array([2, 10, 20, 30, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300.0]))
    np.savetxt(Path(__file__).with_name("prediction.csv"), t, delimiter=",", fmt="%.3f", comments="",
               header="inside_halemaumau,gas_temp_c,lava_below_pit_rim_m,loudest_hz,second_hz,third_hz")
    for r in t[t[:, 1] == 15]:
        print("pit inside Halema'uma'u" if r[0] else "pit alone              ", f"lava {r[2]:3.0f} m down:", ", ".join(f"{v:.2f}" for v in r[3:] if np.isfinite(v)), "Hz")
