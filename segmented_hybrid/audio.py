"""Audio helpers: 48 kHz I/O, band split, fades, metrics."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, firwin, resample_poly

from .constants import CROSSOVER_HZ, CROSSOVER_WIDTH_HZ, SAMPLE_RATE


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    frac = Fraction(sr_out, sr_in).limit_denominator(2000)
    y = resample_poly(np.asarray(x, dtype=np.float32), frac.numerator,
                      frac.denominator, axis=0)
    return np.ascontiguousarray(y, dtype=np.float32)


def read_audio(path, sr_out: int = SAMPLE_RATE, *, start_s: float = 0,
               seconds: float | None = None) -> tuple[np.ndarray, int]:
    with sf.SoundFile(path) as source:
        sr = source.samplerate
        source.seek(min(len(source), round(start_s * sr)))
        frames = -1 if seconds is None else round(seconds * sr)
        x = source.read(frames, always_2d=True, dtype="float32")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    return resample(x, sr, sr_out), sr_out


def write_audio(path, x: np.ndarray, sr: int = SAMPLE_RATE,
                subtype: str = "PCM_24") -> None:
    sf.write(path, np.asarray(x, dtype=np.float32), sr, subtype=subtype)


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.pad(x, ((0, n - len(x)), (0, 0)))


def peak_normalize(x: np.ndarray, peak: float = 0.98) -> tuple[np.ndarray, float]:
    m = float(np.abs(x).max())
    if m <= peak:
        return np.asarray(x, dtype=np.float32), 1.0
    g = peak / m
    return np.asarray(x * g, dtype=np.float32), g


@lru_cache(maxsize=1)
def _lowpass_fir() -> np.ndarray:
    return firwin(1025, CROSSOVER_HZ, width=CROSSOVER_WIDTH_HZ,
                  fs=SAMPLE_RATE, window="blackmanharris").astype(np.float32)


def lowpass(x: np.ndarray) -> np.ndarray:
    """Linear-phase 4 kHz lowpass with a ~500 Hz transition."""
    n = len(x)
    pad = min(512, max(0, n - 1))
    if pad:
        xp = np.pad(x, ((pad, pad), (0, 0)), mode="reflect")
    else:
        xp = np.asarray(x, dtype=np.float32)
    y = fftconvolve(xp, _lowpass_fir()[:, None], mode="same", axes=0)
    return y[pad:pad + n].astype(np.float32)


def mix_bands(same_audio: np.ndarray, st_audio: np.ndarray) -> np.ndarray:
    """Combine the SAME-L low band with the complementary SpectroStream high band."""
    return lowpass(same_audio) + (st_audio - lowpass(st_audio))


def apply_codec_guard(x: np.ndarray, guard: int) -> np.ndarray:
    """Mute the first/last guard samples of a codec run."""
    if guard <= 0:
        return x
    y = np.array(x, dtype=np.float32, copy=True)
    k = min(guard, len(y))
    y[:k] = 0.0
    if k < len(y):
        y[-k:] = 0.0
    return y


def fade_weights(n: int, fade_in: int, fade_out: int) -> np.ndarray:
    w = np.ones(n, dtype=np.float32)
    if fade_in > 0:
        k = min(fade_in, n)
        u = (np.arange(k, dtype=np.float64) + 0.5) / fade_in
        w[:k] *= np.sin(0.5 * np.pi * u) ** 2
    if fade_out > 0:
        k = min(fade_out, n)
        u = (np.arange(k, dtype=np.float64) + 0.5) / fade_out
        w[n - k:] *= np.cos(0.5 * np.pi * u) ** 2
    return w


def si_sdr_db(ref: np.ndarray, est: np.ndarray) -> float:
    vals = []
    n = min(len(ref), len(est))
    for c in range(ref.shape[1]):
        r = ref[:n, c].astype(np.float64)
        e = est[:n, c].astype(np.float64)
        r = r - r.mean()
        e = e - e.mean()
        a = (e * r).sum() / max((r * r).sum(), 1e-20)
        t = a * r
        noise = e - t
        vals.append(10 * np.log10(max((t * t).sum(), 1e-20) /
                                  max((noise * noise).sum(), 1e-20)))
    return float(np.mean(vals))


def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    vals = []
    n = min(len(ref), len(est))
    for c in range(ref.shape[1]):
        r = ref[:n, c].astype(np.float64)
        e = est[:n, c].astype(np.float64)
        vals.append(10 * np.log10(max((r * r).sum(), 1e-20) /
                                  max(((r - e) ** 2).sum(), 1e-20)))
    return float(np.mean(vals))


def corr(ref: np.ndarray, est: np.ndarray) -> float:
    vals = []
    n = min(len(ref), len(est))
    for c in range(ref.shape[1]):
        r = ref[:n, c].astype(np.float64)
        e = est[:n, c].astype(np.float64)
        r = r - r.mean()
        e = e - e.mean()
        vals.append(float((r * e).sum() /
                          np.sqrt(max((r * r).sum() * (e * e).sum(), 1e-20))))
    return float(np.mean(vals))
