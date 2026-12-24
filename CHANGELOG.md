# Changelog

## 0.4.1 (2026-12-24)
- The trust check is now scored on 144 new craters made after its limits were fixed, with a depth search that doesn't depend on the answer. "Yes" was right 96% of the time, "roughly" 64%, "no" 50%.
- `paper/`: data, results and figure scripts for the paper.
- The error map is described properly: 9 crater shapes at 6 lava depths, 50 distinct cases.

## 0.4.0 (2026-12-22)
- **Correction.** The flat-wave (1D) model in this package left out how a wide crater beams sound upwards. That made it look worse than the published model it stood in for. Earlier versions said flat-wave models were 19% too high for Villarrica's 3D simulation; the published CRes is about 3% high there. The factor is now in, and CRes itself has been run for comparison.
- New `trust`: can sound tell you the lava depth in this crater, at each depth? Scored on 144 hidden craters. The app shows it when you give a crater and no sound.
- Craters inside craters work and are tested.
- Energy loss inside the crater. It is searched over, so real notes that ring for less time than a perfect crater no longer pull the answer.
- Overtones can be typed in with a pitch (`others`), or found with `overtones`.
- Steady roaring tested as well as separate puffs: no change was needed.
- The wide-cone mismatch is probably explained: the other team's simulation fits a cone with a 283 m rim, not 200 m.
- Depths below the bottom of a crater map are refused instead of guessed.
- Kilauea 2018: a prediction and a script to fetch the data (`examples/kilauea_2018`).

## 0.3.1 (2026-12-22)
- Fixed: making sound from a wide crater with very short gas puffs stopped with an error.
- `rising_lake` can set the puff length.

## 0.3.0 (2026-12-21)
- Reads any crater: profiles, elevation maps, point clouds and 3D models (`load`). Levels are matched by area, which cut the error on lopsided Erebus from 13% to 4%.
- Works backwards with no crater shape (`solve`): ranges for depth and shape, what the sound did and didn't tell you, and what to measure next.
- `changed`: compares two recordings. Did the lava move, or did the gas change temperature?
- `app`: all of it in a browser page that runs only on your computer.
- 90% ranges are now honest. In 0.2 they were too narrow (right about 79% of the time in tests).
- About 50 times faster at building a depth finder.

## 0.2.0 (2026-12-21)
- New default solver (`multimodal.py`) that lets wavefronts curve. Fixes the pitch error in funnel-shaped craters.
- `DepthFinder` and `cratersong depth`: lava depth from a recording, with a 90% range and warnings. Can track depth through a long recording.
- `cratersong guide`: shows whether a crater is worth listening to, and where one note fits two depths.
- Sensors on the crater rim are handled exactly (`ground_response`).
- Checked against another team's 3D simulations and real recordings from Villarrica and Etna.
- Changed: `response` and `loudest` now use the new solver. Removed `peak` and `depth_for_frequency`, because one pitch can fit two depths.
- Fixed: Villarrica example now uses the average of all four measured crater sections.

## 0.1.0 (2026-12-21)
- First version: quick 1D model, wave simulation, audio.
