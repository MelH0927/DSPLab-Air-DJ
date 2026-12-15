"""Block-based audio effects (proposal 4.2). Every class keeps its own state across blocks.

Chain order: Saturation -> Distortion -> Wah-wah -> Delay -> Reverb -> Volume -> Limiter.
"""
import math

import numpy as np
from scipy.signal import lfilter

from .. import config as C


def ramp(a, b, n):
    """Linear per-sample ramp from a (previous block) to b (this block)."""
    if a == b:
        return b
    return np.linspace(a, b, n, endpoint=False, dtype=np.float64) + (b - a) / n


# ------------------------------------------------------------------ Reverb
def make_reverb_ir(fs=C.FS, seed=7):
    """~0.6 s impulse response: a few early reflections + exponentially decaying noise."""
    n = int(round(C.REVERB_IR_S * fs))
    h = np.zeros(n)
    for t, a in C.REVERB_EARLY:
        h[int(round(t * fs))] += a
    start = int(round(C.REVERB_LATE_START_S * fs))
    t = np.arange(n - start) / fs
    tau = C.REVERB_RT60_S / math.log(1000.0)            # -60 dB at RT60
    rng = np.random.default_rng(seed)
    h[start:] += 0.5 * rng.standard_normal(n - start) * np.exp(-t / tau)
    h /= np.sqrt(np.sum(h ** 2))                       # unit energy: wet RMS ~= dry RMS
    return h


class Reverb:
    """Overlap-add FFT convolution r = x * h, mixed y = (1-m) x + m r."""

    def __init__(self, fs=C.FS, block=C.BLOCK, h=None):
        self.h = make_reverb_ir(fs) if h is None else np.asarray(h, float)
        self.L = len(self.h)
        self.block = block
        need = block + self.L - 1
        self.nfft = 1 << (need - 1).bit_length()       # >= 512 + L - 1
        self.H = np.fft.rfft(self.h, self.nfft)
        self.acc = np.zeros(self.nfft)                 # pending tail
        self.m = 0.0
        self.running = False

    def reset(self):
        self.acc[:] = 0.0
        self.running = False

    def wet(self, x):
        """Wet signal only (also used by the verification script)."""
        n = len(x)
        assert n <= self.block
        y = np.fft.irfft(np.fft.rfft(x, self.nfft) * self.H, self.nfft)
        self.acc[: n + self.L - 1] += y[: n + self.L - 1]
        out = self.acc[:n].copy()
        self.acc[:-n] = self.acc[n:]
        self.acc[-n:] = 0.0
        return out

    def process(self, x, m_target):
        if m_target <= 0 and self.m <= 0:
            if self.running:
                self.reset()
            return x
        self.running = True
        m = ramp(self.m, m_target, len(x))
        self.m = m_target
        return (1 - m) * x + m * self.wet(x)


# ------------------------------------------------------------------ Delay
class Delay:
    """Circular buffer of 11 025 samples (250 ms). e = buf[p]; buf[p] = x + 0.35 e."""

    def __init__(self, n=C.DELAY_SAMPLES, fb=C.DELAY_FEEDBACK):
        self.buf = np.zeros(n)
        self.n = n
        self.fb = fb
        self.p = 0
        self.m = 0.0

    def reset(self):
        self.buf[:] = 0.0
        self.p = 0

    def echoes(self, x):
        k = len(x)                         # k < n, so one vectorised read/write is exact
        idx = (self.p + np.arange(k)) % self.n
        e = self.buf[idx].copy()
        self.buf[idx] = x + self.fb * e
        self.p = (self.p + k) % self.n
        return e

    def process(self, x, m_target):
        e = self.echoes(x)                 # always fed, so echoes are ready when wet goes up
        if m_target <= 0 and self.m <= 0:
            return x
        m = ramp(self.m, m_target, len(x))
        self.m = m_target
        return (1 - m) * x + m * e


# ------------------------------------------------------------------ Saturation / Distortion
def _drive_mix(g, gmax):
    """Fade the effect in over the first 15 % of the drive range, so drive 1x = bypass."""
    return min(1.0, max(0.0, (g - 1.0) / (0.15 * (gmax - 1.0))))


def saturate(x, g):
    """y = tanh(g x), level-matched so an input of LEVEL_REF comes out at LEVEL_REF."""
    return np.tanh(g * x) * (C.LEVEL_REF / np.tanh(g * C.LEVEL_REF))


def hard_clip(x, g, t=C.DIST_CLIP):
    """y = clip(g x, -t, t), level-matched at LEVEL_REF."""
    return np.clip(g * x, -t, t) * (C.LEVEL_REF / np.minimum(g * C.LEVEL_REF, t))


class Waveshaper:
    def __init__(self, fn, gmax):
        self.fn = fn
        self.gmax = gmax
        self.mix = 0.0
        self.g = 1.0

    def process(self, x, g, active):
        mix_t = _drive_mix(g, self.gmax) if active else 0.0
        if mix_t <= 0 and self.mix <= 0:
            self.g = g
            return x
        gg = ramp(self.g, g, len(x))
        mm = ramp(self.mix, mix_t, len(x))
        self.g, self.mix = g, mix_t
        return (1 - mm) * x + mm * self.fn(x, gg)


# ------------------------------------------------------------------ Wah-wah
def bandpass_coeffs(fc, q, fs=C.FS):
    """RBJ biquad band-pass, 0 dB peak gain."""
    w0 = 2 * math.pi * fc / fs
    alpha = math.sin(w0) / (2 * q)
    b = np.array([alpha, 0.0, -alpha])
    a = np.array([1 + alpha, -2 * math.cos(w0), 1 - alpha])
    return b / a[0], a / a[0]


class Wah:
    """Second-order IIR band-pass whose centre frequency follows the knob."""

    def __init__(self, fs=C.FS, q=C.WAH_Q):
        self.fs = fs
        self.q = q
        self.zi = np.zeros(2)
        self.fc = None
        self.mix = 0.0
        # one-pole smoothing coefficient per sub-block
        self.k = 1 - math.exp(-C.WAH_SUBBLOCK / (C.WAH_SMOOTH_S * fs))

    def reset(self):
        self.zi[:] = 0.0
        self.fc = None

    def process(self, x, fc_target, active):
        mix_t = 1.0 if active else 0.0
        if mix_t == 0 and self.mix == 0:
            if self.fc is not None:
                self.reset()
            return x
        if self.fc is None:
            self.fc = fc_target
        y = np.empty_like(x)
        sb = C.WAH_SUBBLOCK
        for i in range(0, len(x), sb):
            self.fc += self.k * (fc_target - self.fc)          # smooth, then update coeffs
            b, a = bandpass_coeffs(self.fc, self.q, self.fs)
            y[i:i + sb], self.zi = lfilter(b, a, x[i:i + sb], zi=self.zi)  # state kept
        wet = C.WAH_DRY * x + C.WAH_WET * y
        mm = ramp(self.mix, mix_t, len(x))
        self.mix = mix_t
        return (1 - mm) * x + mm * wet


# ------------------------------------------------------------------ Volume
class Volume:
    """g = 10^(G/20). Each new target starts a 20 ms linear ramp from the current gain."""

    def __init__(self, fs=C.FS):
        self.g = 1.0
        self.target = 1.0
        self.start = 1.0
        self.R = max(1, int(round(C.VOLUME_RAMP_S * fs)))
        self.left = 0

    def process(self, x, db):
        target = 10 ** (db / 20.0)
        if target != self.target:
            self.target, self.start, self.left = target, self.g, self.R
        n = len(x)
        if self.left <= 0:
            return x * self.g
        k = np.arange(1, n + 1)
        done = np.minimum(1.0, (self.R - self.left + k) / self.R)
        g = self.start + (self.target - self.start) * done
        self.left = max(0, self.left - n)
        self.g = float(g[-1])
        return x * g


# ------------------------------------------------------------------ Limiter
def soft_knee(x, t=C.LIMIT_THRESHOLD):
    """Identity below t; above it, bends smoothly towards +-1 (tanh), so |y| < 1."""
    a = np.abs(x)
    over = a > t
    if not np.any(over):
        return x
    y = x.copy()
    k = 1.0 - t
    y[over] = np.sign(x[over]) * (t + k * np.tanh((a[over] - t) / k))
    return y


class Limiter:
    """Peak limiter at the end of the chain, so Volume above 0 dB does not clip.

    Per block: the gain needed to bring the block peak down to LIMIT_THRESHOLD.
    A lower gain is reached by a ramp across the block (attack ~ one block); a higher
    gain comes back slowly (release LIMIT_RELEASE_S). The ramp can let the first
    samples of a sudden peak through, so soft_knee() catches whatever is still over.
    Below the threshold the gain is 1 and the signal passes unchanged.
    """

    def __init__(self, fs=C.FS):
        self.g = 1.0
        self.fs = fs
        self.gr_db = 0.0                    # current gain reduction, for display / debug

    def process(self, x):
        n = len(x)
        peak = float(np.max(np.abs(x))) if n else 0.0
        need = min(1.0, C.LIMIT_THRESHOLD / peak) if peak > 0 else 1.0
        if need < self.g:
            g_new = need                                            # attack
        else:
            a = 1.0 - math.exp(-n / (C.LIMIT_RELEASE_S * self.fs))  # release
            g_new = self.g + a * (need - self.g)
        g = ramp(self.g, g_new, n)
        self.g = g_new
        self.gr_db = 20 * math.log10(g_new)
        return soft_knee(x * g)
