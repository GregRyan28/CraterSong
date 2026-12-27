# cratersong

**Hear a volcanic crater, work out how deep its lava is, and find out when not to trust the answer.**

A crater is a giant horn. Gas bursting at the bottom makes it ring, usually too low for people to hear. When lava rises, the horn gets shorter and the note changes. Several teams have used that to estimate lava depth. cratersong does it too, and checks first whether it can work in your crater.

![Four charts. Pitch at Villarrica: cratersong follows a full wave simulation and the published CRes model does not. Pitch errors across nine crater shapes. How often the trust check comes true. Lava depths from real recordings before the 2015 Villarrica eruption](media/validation.png)

## What is it for?

1. **Can sound work here?** Give it a crater. For each lava depth, `trust` says yes, roughly or no, before anyone carries a sensor up.
2. **How deep is the lava?** From a recording and a crater shape, when the lake is out of sight, in cloud or dark.
3. **What changed?** From two recordings: did the lava move, or did the gas just heat up?
4. **What kind of crater is this?** Working backwards from sound alone, or a few typed-in measurements.
5. **Teaching.** Hear how a crater's shape changes its sound.

It is written in Python, so it needs no MATLAB licence.

## Start here

**Windows:** install Python, then double-click `Start cratersong (Windows).bat`. **Anywhere:** `pip install .` then `cratersong app`.

![The app with Villarrica's crater and no sound: a table saying whether to trust sound at each lava depth](media/app.png)

To repeat that picture, choose `examples/villarrica_profile.csv` and press the button. For a real eruption, use `examples/villarrica_map.asc`, hidden shaft `90`, both `villarrica_2015` recordings, 100 samples per second and outside air 0.

### What it reads

| Crater | Sound |
|---|---|
| `.csv` profile: depth, radius from the rim down | `.wav` |
| `.asc` or `.tif` elevation map (GeoTIFF needs `pip install tifffile`) | `.txt` with one pressure value per line |
| `.xyz` or `.csv` points: x, y, elevation | or just a pitch, typed in, with any higher notes |
| `.stl` or `.obj` 3D model, z up | |

Maps must be in metres, not degrees. Use `--scale` for models in other units, and `--extend` to add a hidden shaft below the floor you can see. A pit inside a bigger crater is fine in a profile.

### Command line

```
cratersong trust   crater.asc                               can sound work here?
cratersong depth   crater.asc recording.wav                 how deep is the lava?
cratersong depth   crater.asc long.wav --every 600 --csv track.csv
cratersong changed crater.asc before.wav after.wav          what happened between these?
cratersong solve   recording.wav --rim 80 120               no crater shape: work backwards
cratersong solve   --pitch 0.2 --q 10 --rim 125 --shaft 125
cratersong guide   crater.stl                               the pitch at every depth
cratersong note    crater.stl --floor 140 --wav crater.wav  what does it sound like?
cratersong shape   crater.obj > profile.csv
cratersong listen  recording.wav fast.wav --speed 300
```

### Python

```python
from cratersong import DepthFinder, load, solve, spectrum, trust
crater = load("crater.stl").crater
print(trust(crater))
finder = DepthFinder(crater, band=(0.5, 3.0))
print(finder.fit(*spectrum(pressure, fs)))
print(finder.what_changed(spectrum(before, fs), spectrum(after, fs)))
print(solve(pitch=0.72, q=3.4, rim=(80, 110)))
```

## Does it work?

### Against the published model

[CRes](https://github.com/leighton-watson/CRes) is the published model for this. It treats sound as flat waves, and its authors say it suits craters narrow compared with the wavelength. I ran CRes itself. "Flat-wave" below means my own copy of its method, which gives the same pitch as CRes within 3% at Villarrica.

| Test | cratersong | Flat-wave |
|---|---|---|
| Pitch in Villarrica's funnel, lava 60 to 160 m down, against my wave simulation | within 2% | CRes itself: 6 to 24% off |
| Pitch in another team's 3D simulation of Villarrica | about 0.5% high | CRes itself: about 3% high |
| Pitch in 9 crater shapes, lava at least 1.5 rim radii deep | within 2.5% | up to 11% off |
| Same shapes, shallower lava | within about 5% | up to 27% off |
| **96 hidden craters, noisy recordings**: 90% range holds the true depth | 91 of 96 | 89 of 96 |
| Typical width of that range | 27% of the depth | 93% of the depth |
| **48 hidden shallow craters**: 90% range holds the true depth | 43 of 48 | 41 of 48 |
| Typical width of that range | 61% of the depth | 155% of the depth |
| Best answer within 20% of the true depth, all 144 | 81% | 54% |

So flat waves do well in deep, narrow craters. They struggle in shallow, wide ones.

The hidden craters come from my own wave simulation, which is separate code from the solver. They include puffs and steady roaring, wind noise, energy loss, a crater map that is slightly the wrong size, and craters inside craters.

### The trust check

Scored on 144 new craters made after its limits were fixed. "Right" means the best answer was within 20% of the true depth.

| It said | Craters | Right | Typical 90% range |
|---|---|---|---|
| Yes | 84 | 96% | 26% of the depth |
| Roughly | 42 | 64% | 44% of the depth |
| No | 18 | 50% | 91% of the depth |

The craters are simulated, so real ones will be harder.

### Everything else

| Test | Result |
|---|---|
| Textbook pipe | pitch within 0.2% |
| Energy in equals energy radiated | within 0.001% |
| Pit inside a bigger crater, against my wave simulation | spectra agree (correlation above 0.98) |
| Energy loss, against a damped wave simulation | pitch within 3%, ringing within 10% |
| Another team's 3D simulation of lopsided Erebus, from the raw map | pitch within 5% |
| First exam: 24 random craters | 22 of 24 with the shape known, 22 of 24 working backwards with only the rim size known |
| Real recordings, Villarrica 2015 | lava at 126-150 m on 26 February and 46-126 m on 1 March: up about 48 m (16-104). The published study found about 117 m and 68 m |
| Real recordings, Etna 2018, working backwards | 83-188 m before the flank eruption and 189-732 m after (published: 139 m and 242 m) |
| Published results, Etna 2021 | gives the observed 3 Hz note at 80 m (published: 78 ± 8 m), and the note collapses above that, as was observed |
| Published results, Cotopaxi 2016 | from pitch, ringing and crater width: 293-383 m deep (published: about 300 m) |

`pytest` repeats most of these, and `python examples/validate.py` the rest. `paper/` has the data and scripts behind the paper.

### Where it does less well

- **No test here had an independently measured lava depth in the field.** `examples/kilauea_2018` is set up for exactly that, and has a prediction made before seeing the data. It has not been run on the real data yet.
- **Villarrica on 26 February.** cratersong's range (126-150 m) does not include the published 117 m. Nobody measured the true depth.
- **Working backwards from very little.** Given Cotopaxi's pitch, ringing and rim but not that its walls are straight, it says 346-798 m and misses the published 300 m. A measured shape helps enormously. It also assumes a sloping top above a straight shaft.
- **Etna 2021, deepest point.** It gives 198 m for the 0.7 Hz note against a published 172 ± 25 m. I only had a simplified crater shape for this one.
- **A wide cone from another team's 3D simulation.** With their stated 200 m rim, my pitch was 17% too high. A 283 m rim fits their waveform almost perfectly (1% error), so the simulation may have used that size. I haven't been able to confirm it.
- **Energy loss is a fitted number.** The code finds how much is lost, not why.

## Limits

- Craters are treated as round (matched by area) with rigid walls, one gas temperature, no wind or surrounding terrain.
- Ranges cover unknown gas temperature, puff length and energy loss. They include an allowance for the model being slightly wrong, but not for a badly wrong crater map.
- **Research and teaching only. Not for hazard decisions, warnings or eruption forecasts.**

## Credit

The physics is established. The solver follows Pagneux, Amir and Kergomard (1996) for ducts that change width and Zorumski (1973) for sound leaving the opening. Using crater sound to find lava depth comes from:

- Johnson et al. (2018), *Geophys. Res. Lett.* 45, 2213-2220.
- Watson, Dunham and Johnson (2019), *J. Volcanol. Geotherm. Res.* 380, 64-79.
- Watson et al. (2020), *Geophys. Res. Lett.* 47, e2020GL088077.
- Sciotto et al. (2022), *Sci. Rep.*, doi:10.1038/s41598-022-20258-9.

The crater profiles, 3D simulation outputs (made with infraFDTD, Kim and Lees 2011) and Villarrica recordings come from CRes release v1.0, MIT licence (`examples/CRES_LICENSE.txt`).

**AI use:** AI was used to debug areas of code, and to understand and model some of the physics at the early stage of this project. 
