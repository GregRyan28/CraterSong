# Data and figures for the paper

- `data/hidden_craters.npz`: 144 simulated craters and the spectra of their noisy recordings.
- `data/hidden_craters_results.csv`: what cratersong and the flat-wave model made of each one.
- `make_hidden_craters.py`: how those craters and recordings were made. Takes about 15 minutes with the C version of the wave simulation (`fd.c`).
- `score_hidden_craters.py`: scores both models on them. Takes about 10 minutes.
- `make_figures.py`: rebuilds the figures and prints the main numbers.

Run everything from the repository root, for example `python paper/make_figures.py`.
