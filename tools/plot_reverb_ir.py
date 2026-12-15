"""What the reverb impulse response h looks like, in time and in frequency.

    python tools/plot_reverb_ir.py

Writes figures/reverb_ir.png and three WAVs in figures/audio/:
  C1_reverb_ir.wav        h itself = what one clap in this "room" sounds like
  C2_dry_clicks.wav       a few clicks / a short melody, no reverb
  C3_wet_clicks.wav       the same convolved with h (y = x * h)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airdj import config as C  # noqa: E402
from airdj.audio.effects import make_reverb_ir  # noqa: E402

FS = C.FS
h = make_reverb_ir()
t_ms = np.arange(len(h)) / FS * 1000

fig, ax = plt.subplots(2, 2, figsize=(12, 7))

# (a) whole h
a = ax[0, 0]
a.plot(t_ms, h, lw=0.5)
a.set_title("(a) time domain: the whole impulse response h (0.6 s)")
a.set_xlabel("time (ms)")
a.axvspan(0, C.REVERB_LATE_START_S * 1000, color="tab:orange", alpha=0.12)
a.text(3, a.get_ylim()[1] * 0.85, "early\nreflections", fontsize=8, color="tab:orange")
a.text(150, a.get_ylim()[1] * 0.75, "late reverb: noise x exp decay", fontsize=8)

# (b) zoom on the first 60 ms
a = ax[0, 1]
z = t_ms < 60
a.plot(t_ms[z], h[z], lw=0.7)
a.axvline(0, color="k", lw=0.5)
for tt, amp in C.REVERB_EARLY:
    a.text(tt * 1000 - 1.5, -0.05, f"{tt * 1000:.0f} ms", fontsize=8, color="tab:orange")
a.text(41, -0.068, "dense noise", fontsize=8)
a.set_ylim(-0.075, 0.06)
a.set_title("(b) zoom 0-60 ms: three separate echoes, then dense noise")
a.set_xlabel("time (ms)")

# (c) envelope in dB
a = ax[1, 0]
win = int(0.005 * FS)
env = np.sqrt(np.convolve(h ** 2, np.ones(win) / win, mode="same"))
start = int(C.REVERB_LATE_START_S * FS)
ref = env[start + win]
a.plot(t_ms, 20 * np.log10(env / ref + 1e-12), lw=1)
tau = C.REVERB_RT60_S / np.log(1000.0)
tt = np.arange(start, len(h)) / FS
a.plot(tt * 1000, 20 * np.log10(np.exp(-(tt - tt[0]) / tau)), "--", lw=1,
       label=f"designed decay: -60 dB in RT60 = {C.REVERB_RT60_S} s")
a.set_ylim(-70, 10)
a.set_title("(c) time domain in dB: a straight line = exponential decay")
a.set_xlabel("time (ms)")
a.set_ylabel("level (dB)")
a.legend(fontsize=8)

# (d) magnitude response
a = ax[1, 1]
Hf = np.fft.rfft(h, 1 << 16)
f = np.fft.rfftfreq(1 << 16, 1 / FS)
mag = 20 * np.log10(np.abs(Hf) + 1e-12)
k = 200                                            # smooth so the trend is visible
smooth = 10 * np.log10(np.convolve(np.abs(Hf) ** 2, np.ones(k) / k, mode="same") + 1e-12)
a.semilogx(f[1:], mag[1:], lw=0.3, alpha=0.5, label="|H(f)|")
a.semilogx(f[1:], smooth[1:], lw=1.2, label="smoothed")
a.set_xlim(20, FS / 2)
a.set_ylim(-40, 25)
a.set_title("(d) frequency domain |H(f)|: rough but flat on average")
a.set_xlabel("frequency (Hz)")
a.set_ylabel("dB")
a.legend(fontsize=8)

fig.tight_layout()
out = C.ROOT / "figures" / "reverb_ir.png"
fig.savefig(out, dpi=130)
print("wrote", out)

# listening ---------------------------------------------------------------------
aud = C.ROOT / "figures" / "audio"
aud.mkdir(parents=True, exist_ok=True)
sf.write(aud / "C1_reverb_ir.wav", (0.9 * h / np.max(np.abs(h))).astype(np.float32), FS)
x = np.zeros(FS * 4)
tt = np.arange(int(0.25 * FS)) / FS
for i, (t0, f0) in enumerate([(0.2, 0), (1.0, 0), (1.8, 440), (2.3, 554), (2.8, 659)]):
    n0 = int(t0 * FS)
    if f0 == 0:
        x[n0] = 0.9                                              # a click = an impulse
    else:
        x[n0:n0 + len(tt)] += 0.4 * np.sin(2 * np.pi * f0 * tt) * np.exp(-tt / 0.08)
wet = fftconvolve(x, h)[: len(x)]
sf.write(aud / "C2_dry_clicks.wav", x.astype(np.float32), FS)
sf.write(aud / "C3_wet_clicks.wav", (0.9 * wet / np.max(np.abs(wet))).astype(np.float32), FS)
print("wrote", aud / "C1_reverb_ir.wav", "C2_dry_clicks.wav", "C3_wet_clicks.wav")
