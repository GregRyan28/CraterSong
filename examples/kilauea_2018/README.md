# Kilauea 2018: a test with a measured answer

In May 2018 the lava lake at Kilauea drained while a laser measured its level every second and pressure sensors recorded the sound. So the true lava depth is known.

**The prediction** (`prediction.csv`, from `predict.py`) was written on 22 December 2026, before looking at any of the data. It uses published sizes for the two craters. Thelen et al. (2022) had been read first, so it was already known that they saw several peaks between about 0.4 and 0.8 Hz whether the lake was low or overflowing.

| Lava below the pit rim | Loudest note |
|---|---|
| 2 m | 0.59 Hz |
| 50 m | 0.56 Hz |
| 75 m | 0.53 Hz |
| 100 m | 0.49 Hz |
| 150 m | 0.39 Hz |
| 200 m | 0.31 Hz |
| 300 m | 0.22 Hz |

- **While the lake is within about 50 m of the rim, the note should barely move.** A pit that sits inside a bigger crater hardly changes its note when it is nearly full. Sound can't give lava depth there.
- **Once it drains past about 100 m, the note should fall**, if gas is still bursting loudly enough to hear.
- **It is wrong if** the note stays near 0.6 Hz with the lava 150 m down or more.

**To get the data:** double-click `Get Kilauea data (Windows).bat`, or run `python get_data.py`. It downloads about 220 MB from the U.S. Geological Survey and EarthScope and makes one small file, `kilauea_2018_small.zip`. The script has been tested against a pretend server, not yet the real ones.

Data: doi 10.5066/P9MJY24N, doi 10.5066/P9ULRPMM, and network HV. Thelen et al. (2022), *Bull. Volcanol.* 84:76.
