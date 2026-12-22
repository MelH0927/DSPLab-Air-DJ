"""Pitch shifting by phase vocoder time-stretch + resampling (proposal 4.2.2, Pitch).

For p semitones, P = 2^(p/12):
  1. STFT the signal and time-stretch it to P times its length, keeping each bin's
     phase advance consistent (phase vocoder),
  2. resample the stretched signal by 1/P, which brings it back to the original
     length and multiplies every frequency by P.

The app pre-renders the integer versions -4..+4 in background processes and caches
them on disk, so a pitch change while playing is only a crossfade between arrays.
"""
import hashlib
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import multiprocessing as mp

import numpy as np
from scipy.signal import resample_poly

from .. import config as C

ALGO_VERSION = "pv1"


def _window(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)   # periodic Hann


def stft(x, n_fft=C.PV_NFFT, hop=C.PV_HOP):
    w = _window(n_fft).astype(np.float32)
    pad = n_fft // 2
    xp = np.pad(x.astype(np.float32), (pad, pad + n_fft), mode="constant")
    n_frames = 1 + (len(x) + pad - 0) // hop
    frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop][:n_frames]
    return np.fft.rfft(frames * w, axis=1).astype(np.complex64).T     # (bins, frames)


def time_stretch(x, factor, n_fft=C.PV_NFFT, hop=C.PV_HOP, chunk=1024):
    """Return x stretched to `factor` times its length (factor > 1 = longer), same pitch."""
    S = stft(x, n_fft, hop)
    n_bins, n_frames = S.shape
    rate = 1.0 / factor
    steps = np.arange(0, n_frames - 1, rate)            # fractional input frame per output frame
    omega = 2 * np.pi * hop * np.arange(n_bins) / n_fft   # expected phase advance per hop
    out_len = int(round(len(x) * factor))
    y = np.zeros(out_len + 2 * n_fft)
    wsum = np.zeros_like(y)
    w = _window(n_fft)
    pad = n_fft // 2
    phase = np.angle(S[:, 0]).astype(np.float64)
    mag_all = np.abs(S)
    ang_all = np.angle(S)
    for c0 in range(0, len(steps), chunk):
        t = steps[c0:c0 + chunk]
        i = t.astype(np.int64)
        a = (t - i)[None, :]
        mag = (1 - a) * mag_all[:, i] + a * mag_all[:, i + 1]
        dphi = ang_all[:, i + 1] - ang_all[:, i] - omega[:, None]
        dphi = dphi - 2 * np.pi * np.round(dphi / (2 * np.pi))     # wrap to [-pi, pi]
        dphi = dphi + omega[:, None]                               # true phase advance
        ph = phase[:, None] + np.concatenate(
            [np.zeros((n_bins, 1)), np.cumsum(dphi[:, :-1], axis=1)], axis=1)
        phase = ph[:, -1] + dphi[:, -1]
        frames = np.fft.irfft(mag * np.exp(1j * ph), n_fft, axis=0).T * w
        for k, fr in enumerate(frames):
            s = (c0 + k) * hop
            if s >= len(y):
                break
            e = min(s + n_fft, len(y))
            y[s:e] += fr[: e - s]
            wsum[s:e] += w[: e - s] ** 2
    nz = wsum > 1e-6
    y[nz] /= wsum[nz]
    return y[pad: pad + out_len]


def pitch_shift(x, semitones):
    if semitones == 0:
        return x.astype(np.float32)
    P = 2.0 ** (semitones / 12.0)
    stretched = time_stretch(x, P)
    fr = Fraction(P).limit_denominator(200)              # P ~= up/down... resample by 1/P
    y = resample_poly(stretched, fr.denominator, fr.numerator)
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y[: len(x)].astype(np.float32)


# ----------------------------------------------------------------- background rendering
def audio_key(x):
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(x, dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


def _render(args):
    x, semis, path = args
    y = pitch_shift(x, semis)
    try:
        np.save(path, y)
    except OSError:
        pass
    return semis, y


class PitchBank:
    """Holds {semitone: array}. Missing versions are rendered in worker processes."""

    def __init__(self, x):
        self.versions = {0: x.astype(np.float32)}
        self.total = C.PITCH_MAX - C.PITCH_MIN + 1
        self.key = audio_key(x)
        self._pool = None
        C.CACHE_DIR.mkdir(exist_ok=True)
        todo = []
        order = sorted(range(C.PITCH_MIN, C.PITCH_MAX + 1), key=lambda s: (abs(s), -s))
        for s in order:
            if s == 0:
                continue
            path = C.CACHE_DIR / f"{self.key}_{ALGO_VERSION}_{s:+d}.npy"
            if path.exists():
                try:
                    self.versions[s] = np.load(path)
                    continue
                except Exception:
                    pass
            todo.append((x, s, str(path)))
        if todo:
            self._pool = ProcessPoolExecutor(max_workers=C.PITCH_WORKERS,
                                             mp_context=mp.get_context("spawn"))
            for job in todo:
                fut = self._pool.submit(_render, job)
                fut.add_done_callback(self._done)

    def _done(self, fut):
        try:
            s, y = fut.result()
            self.versions[s] = y
        except Exception as e:  # pragma: no cover
            print(f"[pitch] rendering failed: {e}")

    @property
    def ready(self):
        return len(self.versions)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
