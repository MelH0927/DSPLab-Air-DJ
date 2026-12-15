"""Streaming pitch shift: phase vocoder with a variable synthesis hop + band-limited resampling.

Every analysis hop (h = 512 samples) takes in h new samples and gives back h samples:
  1. STFT of the last N = 2048 input samples (fixed analysis hop h),
  2. phase vocoder: overlap-add the frame `step` = h * 2^(p/12) samples after the
     previous one, so the material is time-stretched by 2^(p/12) at the same pitch,
  3. resample those `step` samples back to h samples (windowed sinc), which
     multiplies every frequency by step / h = 2^(p/12).
Total delay is about 47 ms (the 2048-sample analysis frame plus hop buffering).

Phase re-lock at 0 st: while the pitch is moved, each bin's synthesis phase drifts away
from its analysis phase by its own amount. Back at 0 st those offsets would stay frozen
and act like an all-pass with a random phase per bin (transients smeared, ~10 ms). So
when the pitch has settled at exactly 0, the output crossfades to the equally delayed
dry input, and the synthesis phase is set to the analysis phase again. After one frame
length (N / h hops) the vocoder output equals the dry input sample for sample, and the
next pitch move starts from that clean state without any crossfade.
"""
import numpy as np

from .. import config as C


class StreamingPitch:
    def __init__(self):
        self.size, self.hop = C.PV_NFFT, C.PV_HOP
        self.window = np.hanning(self.size + 1)[:-1]                  # periodic Hann
        self.expected = 2 * np.pi * self.hop * np.arange(self.size // 2 + 1) / self.size
        self.grid = np.arange(self.hop) / self.hop
        self.taps = np.arange(-11, 13)                                 # 24-tap sinc
        self.clean_after = self.size // self.hop                       # hops until the OLA buffer is clean
        self.reset()

    def reset(self):
        self.frame = np.zeros(self.size)
        self.dry = np.zeros(self.size + 12)       # input delayed exactly like the vocoder output
        self.overlap = np.zeros(self.size)
        self.weight = np.zeros(self.size)
        self.previous = None
        self.phase = None
        self.last_step = self.hop
        self.roundoff = 0.0
        self.semitones = 0.0
        self.mix = 0.0          # 0 = dry (pitch exactly 0), 1 = vocoder output
        self.clean = 0          # hops since the synthesis phase was re-locked
        self.history = np.zeros(24)
        self.pending = np.empty(0)
        self.available = np.zeros(self.hop - 1)

    def prime(self, samples, target):
        """Reset and run `samples` (the audio just before the play position) through,
        so the output continues without the ~47 ms of silence a cold start would give."""
        self.reset()
        self.semitones = float(np.clip(target, C.PITCH_MIN, C.PITCH_MAX))
        self.process(samples, target)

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
        target = float(np.clip(target, C.PITCH_MIN, C.PITCH_MAX))
        self.semitones += C.PITCH_GLIDE * (target - self.semitones)
        if target == 0 and abs(self.semitones) < 0.01:
            self.semitones, self.roundoff = 0.0, 0.0                  # settled: exactly 0 st
        exact = h * 2 ** (self.semitones / 12) + self.roundoff
        step = round(exact)
        self.roundoff = exact - step

        # dry path / vocoder mix for this hop
        old_mix = self.mix
        if self.semitones == 0.0 and step == h:
            self.mix = max(0.0, self.mix - 1.0 / C.PITCH_RELOCK_HOPS)
        elif self.clean >= self.clean_after:
            self.mix = 1.0                     # vocoder output == dry input, no fade needed
        else:
            self.mix = min(1.0, self.mix + 1.0 / C.PITCH_RELOCK_HOPS)

        self.frame[:-h] = self.frame[h:]
        self.frame[-h:] = samples
        self.dry[:-h] = self.dry[h:]
        self.dry[-h:] = samples
        spectrum = np.fft.rfft(self.frame * self.window)
        angles = np.angle(spectrum)
        if self.previous is None or (self.mix == 0.0 and step == h):
            self.phase = angles.copy()          # re-lock: synthesis phase = analysis phase
            self.clean = min(self.clean + 1, self.clean_after)
        else:
            deviation = angles - self.previous - self.expected
            deviation -= 2 * np.pi * np.rint(deviation / (2 * np.pi))
            self.phase = (self.phase + (self.expected + deviation) * self.last_step / h) % (2 * np.pi)
            self.clean = 0
        self.previous = angles
        self.last_step = step
        frame = np.fft.irfft(np.abs(spectrum) * np.exp(1j * self.phase))
        self.overlap += frame * self.window
        self.weight += self.window ** 2
        segment = self.overlap[:step] / np.maximum(self.weight[:step], 1e-5)
        for buf in (self.overlap, self.weight):
            buf[:-step] = buf[step:]
            buf[-step:] = 0

        # Delay the interpolation centre by 12 samples so all taps are causal.
        data = np.concatenate((self.history, segment))
        self.history = data[-24:].copy()
        if step == h:
            wet = data[12:12 + h]
        else:
            pos = 12 + self.grid * step
            indices = np.floor(pos).astype(int)[:, None] + self.taps
            distance = pos[:, None] - indices
            cutoff = min(1., h / step)                                 # anti-aliasing when step > h
            kernel = np.sinc(cutoff * distance) * (0.5 + 0.5 * np.cos(np.pi * distance / 12))
            wet = np.sum(kernel * data[indices], axis=1) / kernel.sum(axis=1)

        if old_mix == 1.0 and self.mix == 1.0:
            return wet
        dry = self.dry[:h]
        if old_mix == 0.0 and self.mix == 0.0:
            return dry.copy()
        g = old_mix + (self.mix - old_mix) * self.grid
        return g * wet + (1 - g) * dry
