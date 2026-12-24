"""Turn inaudible crater sound into something you can hear."""
import numpy as np
from scipy.io import wavfile
from .model import Air, gaussian
from .multimodal import mouth, response


def impulse(crater, seconds=60.0, fs=40.0, sigma=0.15, air=None):
    """Pressure waveform from one short puff of gas, at true speed."""
    n = int(seconds * fs)
    f = np.fft.rfftfreq(n, 1 / fs)
    H = np.zeros(len(f), complex)
    g = gaussian(f, sigma)
    top = 15.5 * (air or Air()).c / (2 * np.pi * mouth(crater))   # the solver's limit
    g = g * np.clip((top - f) / (0.2 * top), 0, 1)
    use = (f > 0) & (g > 1e-5)                         # the rest is silent
    H[use] = response(crater, f[use], air=air) * g[use]
    return np.fft.irfft(H * np.exp(-2j * np.pi * f * 5 * sigma), n)


def rising_lake(crater, floors, minutes=40, rate=0.25, fs=40.0, seed=1, air=None,
                sigma=0.15):
    """Random gas bursts while the lake moves through `floors` (m, in order).

    Bursts are treated one at a time with the lake still, which is fine as long
    as the lake moves little during one ring. Burst timing and size are invented.
    """
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * fs)
    irs = [impulse(crater.with_floor(d), fs=fs, sigma=sigma, air=air) for d in floors]
    y = np.zeros(n + len(irs[0]))
    for s in np.flatnonzero(rng.random(n) < rate / fs):
        ir = irs[min(int(s / n * len(irs)), len(irs) - 1)]
        y[s:s + len(ir)] += ir * rng.lognormal(0, 0.6)
    return y[:n]


def write(path, y, fs, speed, rate=44100):
    """Save y (sampled at fs Hz) played `speed` times faster."""
    from scipy.signal import resample
    m = int(len(y) / (fs * speed) * rate)
    x = resample(y, m)
    x *= 0.9 / np.max(np.abs(x))
    k = min(200, m // 4)
    x[-k:] *= np.linspace(1, 0, k)
    wavfile.write(path, rate, (x * 32767).astype(np.int16))
    return m / rate


def load_recording(path, fs=None):
    """Read a real recording: .wav, or one pressure value per line with fs given."""
    if str(path).lower().endswith(".wav"):
        fs, y = wavfile.read(path)
        y = y if y.ndim == 1 else y[:, 0]
    else:
        if fs is None:
            raise ValueError("fs (samples per second) is needed for text files")
        y = np.loadtxt(path)
    return y - np.mean(y), fs
