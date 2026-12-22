"""Variable-speed reading with a fractional read pointer (proposal 4.2.2, Speed).

Each output sample advances the pointer p by s (0.75-1.5x); the value is taken by
linear interpolation between neighbours. When s > 1 the source is first low-passed
below Fs / (2 s) with a streaming Butterworth filter so the decimation does not alias.
"""
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

AA_ORDER = 8
AA_MARGIN = 0.92   # cutoff = 0.92 * Fs/(2s)


class SpeedReader:
    def __init__(self):
        self._key = None
        self._sos = None
        self._s = None
        self._zi = None
        self._cache = np.zeros(0)
        self._start = 0

    def reset(self):
        self._key = None

    @staticmethod
    def _raw(src, i0, i1):
        n = len(src)
        a, b = max(i0, 0), min(i1, n)
        if a >= b:
            return np.zeros(i1 - i0)
        seg = src[a:b].astype(np.float64)
        if a > i0 or b < i1:
            seg = np.concatenate([np.zeros(a - i0), seg, np.zeros(i1 - b)])
        return seg

    def _filtered(self, src, i0, i1, s):
        if s <= 1.005:
            self._key = None
            return self._raw(src, i0, i1)
        if self._s is None or abs(s - self._s) > 0.004:
            sos = butter(AA_ORDER, AA_MARGIN / s, output="sos")   # Wn relative to Nyquist
            if self._sos is None or self._key is None:
                self._zi = None
            self._sos, self._s = sos, s                            # state carries over
        end = self._start + len(self._cache)
        if self._key != id(src) or not (self._start <= i0 <= end) or self._zi is None:
            # (re)start: new source, a seek, or the filter was just switched on
            self._key = id(src)
            self._start, self._cache = i0, np.zeros(0)
            first = self._raw(src, i0, i0 + 1)[0]
            self._zi = sosfilt_zi(self._sos) * first
            end = i0
        if i1 > end:
            new, self._zi = sosfilt(self._sos, self._raw(src, end, i1), zi=self._zi)
            self._cache = np.concatenate([self._cache, new])
        # drop what we will never need again
        cut = i0 - self._start
        if cut > 0:
            self._cache = self._cache[cut:]
            self._start = i0
        return self._cache[: i1 - i0]

    def read(self, src, pos, n, s):
        """Return n samples starting at fractional position pos, stepping by s."""
        idx = pos + s * np.arange(n)
        i = np.floor(idx).astype(np.int64)
        frac = idx - i
        i0 = int(i[0])
        i1 = int(i[-1]) + 2
        seg = self._filtered(src, i0, i1, s)
        j = i - i0
        return seg[j] * (1.0 - frac) + seg[j + 1] * frac

