"""Streaming phase vocoder with variable synthesis hop and band-limited resampling."""
import numpy as np

from .. import config as C


class StreamingPitch:
    def __init__(self):
        self.size, self.hop = C.PV_NFFT, C.PV_HOP
        self.window = np.hanning(self.size + 1)[:-1]
        self.expected = 2 * np.pi * self.hop * np.arange(self.size // 2 + 1) / self.size
        self.grid = np.arange(self.hop) / self.hop
        self.taps = np.arange(-11, 13)
        self.reset()

    def reset(self):
        self.frame = np.zeros(self.size)
        self.overlap = np.zeros(self.size)
        self.weight = np.zeros(self.size)
        self.previous = None
        self.phase = None
        self.last_step = self.hop
        self.roundoff = 0.0
        self.semitones = 0.0
        self.history = np.zeros(24)
        self.pending = np.empty(0)
        self.available = np.zeros(self.hop - 1)

    def process(self, samples, target):
        """Consume and return the same number of samples, including partial hops."""
        data = np.concatenate((self.pending, samples))
        end = len(data) // self.hop * self.hop
        chunks = [self.available]
        for start in range(0, end, self.hop):
            chunks.append(self._frame(data[start:start + self.hop], target))
        self.pending = data[end:].copy()
        output = np.concatenate(chunks)
        self.available = output[len(samples):].copy()
        return output[:len(samples)]

    def _frame(self, samples, target):
        h = self.hop
        self.semitones += 0.35 * (np.clip(target, C.PITCH_MIN, C.PITCH_MAX) - self.semitones)
        exact = h * 2 ** (self.semitones / 12) + self.roundoff
        step = round(exact)
        self.roundoff = exact - step
        self.frame[:-h] = self.frame[h:]
        self.frame[-h:] = samples
        spectrum = np.fft.rfft(self.frame * self.window)
        angles = np.angle(spectrum)
        if self.previous is None:
            self.phase = angles.copy()
        else:
            deviation = angles - self.previous - self.expected
            deviation -= 2 * np.pi * np.rint(deviation / (2 * np.pi))
            self.phase = (self.phase + (self.expected + deviation) * self.last_step / h) % (2 * np.pi)
        self.previous = angles
        self.last_step = step
        frame = np.fft.irfft(np.abs(spectrum) * np.exp(1j * self.phase))
        self.overlap += frame * self.window
        self.weight += self.window ** 2
        segment = self.overlap[:step] / np.maximum(self.weight[:step], 1e-5)
        for buf in (self.overlap, self.weight):
            buf[:-step] = buf[step:]
            buf[-step:] = 0

        # Delay the interpolation center by 12 samples so all taps are causal.
        data = np.concatenate((self.history, segment))
        self.history = data[-24:].copy()
        if step == h:
            return data[12:12 + h]
        pos = 12 + self.grid * step
        indices = np.floor(pos).astype(int)[:, None] + self.taps
        distance = pos[:, None] - indices
        cutoff = min(1., h / step)
        kernel = np.sinc(cutoff * distance) * (0.5 + 0.5 * np.cos(np.pi * distance / 12))
        return np.sum(kernel * data[indices], axis=1) / kernel.sum(axis=1)
