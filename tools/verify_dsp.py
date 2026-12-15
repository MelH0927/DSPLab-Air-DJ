"""Offline checks of every effect, as described in proposal 4.2. Figures go to figures/.

    python tools/verify_dsp.py

 1. Reverb  : single impulse -> wet output equals h; block OLA vs scipy.signal.oaconvolve
 2. Delay   : impulse -> echo every 250 ms, each 0.35x the previous one
 3. Saturation / Distortion : sine through increasing drive -> waveform + harmonics
 4. Wah-wah : white noise while the centre frequency sweeps 350 -> 2500 Hz -> spectrogram
 5. Speed   : 1.5x on a chirp with / without the anti-alias filter -> spectrogram
 6. Pitch   : 440 Hz sine shifted +4 / -4 semitones -> measured peak frequency
 7. Volume  : -6 dB -> amplitude ratio
 8. Limiter : +6 dB on a full-scale song-like signal -> no sample over 1, quiet input untouched
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import oaconvolve, spectrogram  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airdj import config as C  # noqa: E402
from airdj.audio.effects import Delay, Limiter, Reverb, Volume, Wah, hard_clip, saturate  # noqa: E402
from airdj.audio.pitch import pitch_shift  # noqa: E402
from airdj.audio.speed import SpeedReader  # noqa: E402

FS, B = C.FS, C.BLOCK
FIG = C.ROOT / "figures"
FIG.mkdir(exist_ok=True)
results = []


def check(name, ok, detail):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def blocks(fn, x):
    out = []
    for i in range(0, len(x), B):
        out.append(fn(x[i:i + B]))
    return np.concatenate(out)


def spec(ax, x, title):
    f, t, S = spectrogram(x, FS, nperseg=1024, noverlap=768)
    ax.pcolormesh(t, f, 10 * np.log10(S + 1e-12), shading="auto", vmin=-110, vmax=-20)
    ax.set_ylim(0, 8000)
    ax.set_title(title)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("Hz")


# 1. Reverb ------------------------------------------------------------------
rv = Reverb()
imp = np.zeros(rv.L + 4 * B)
imp[0] = 1.0
wet = blocks(rv.wet, imp)
err_imp = np.max(np.abs(wet[: rv.L] - rv.h))
check("Reverb impulse -> h", err_imp < 1e-9, f"max |wet - h| = {err_imp:.2e}")
rng = np.random.default_rng(0)
x = rng.standard_normal(FS * 2) * 0.3
rv2 = Reverb()
wet = blocks(rv2.wet, x)
ref = oaconvolve(x, rv2.h)[: len(x)]
err = np.max(np.abs(wet - ref)) / np.max(np.abs(ref))
check("Reverb block OLA vs oaconvolve", err < 1e-9, f"relative max error = {err:.2e}")
fig, ax = plt.subplots(2, 1, figsize=(9, 5))
t = np.arange(rv.L) / FS * 1000
ax[0].plot(t, rv.h, lw=0.6)
ax[0].set_title("Reverb impulse response h (unit energy)")
ax[0].set_xlabel("ms")
ax[1].plot(np.arange(4000) / FS, ref[:4000], label="oaconvolve", lw=1.5)
ax[1].plot(np.arange(4000) / FS, wet[:4000], "--", label="block OLA (512)", lw=1)
ax[1].legend()
ax[1].set_title("Wet signal: block version vs full convolution")
fig.tight_layout()
fig.savefig(FIG / "reverb.png", dpi=130)

# 2. Delay -------------------------------------------------------------------
d = Delay()
imp = np.zeros(FS * 2)
imp[0] = 1.0
e = blocks(d.echoes, imp)
peaks = np.flatnonzero(np.abs(e) > 1e-9)
amps = e[peaks]
ok = (np.all(np.diff(peaks) == C.DELAY_SAMPLES) and peaks[0] == C.DELAY_SAMPLES
      and np.allclose(amps[1:] / amps[:-1], C.DELAY_FEEDBACK))
check("Delay echoes", ok, f"at {peaks[:5] / FS * 1000} ms, ratios {np.round(amps[1:4] / amps[:3], 3)}")
fig, ax = plt.subplots(figsize=(9, 3))
ax.stem(np.arange(len(e))[peaks] / FS * 1000, amps)
ax.set_title("Delay: impulse response of the echo path (250 ms, x0.35)")
ax.set_xlabel("ms")
fig.tight_layout()
fig.savefig(FIG / "delay.png", dpi=130)

# 3. Saturation / Distortion -----------------------------------------------
t = np.arange(FS) / FS
sine = 0.5 * np.sin(2 * np.pi * 220 * t)
fig, ax = plt.subplots(2, 2, figsize=(11, 6))
for g in (1, 2, 4):
    ax[0, 0].plot(t[:400] * 1000, saturate(sine, g)[:400], label=f"g={g}")
for g in (1, 4, 8):
    ax[0, 1].plot(t[:400] * 1000, hard_clip(sine, g)[:400], label=f"g={g}")
for col, (fn, g, name) in enumerate(((saturate, 4, "tanh (soft)"), (hard_clip, 8, "clip (hard)"))):
    y = fn(sine, g)
    Y = 20 * np.log10(np.abs(np.fft.rfft(y * np.hanning(len(y)))) + 1e-9)
    f = np.fft.rfftfreq(len(y), 1 / FS)
    ax[1, col].plot(f, Y - Y.max(), lw=0.7)
    ax[1, col].set_xlim(0, 4000)
    ax[1, col].set_ylim(-100, 5)
    ax[1, col].set_title(f"{name} g={g}: harmonics of 220 Hz")
    ax[1, col].set_xlabel("Hz")
ax[0, 0].set_title("Saturation y = tanh(g x) (level matched)")
ax[0, 1].set_title("Distortion y = clip(g x, +-0.45) (level matched)")
for a in ax[0]:
    a.legend()
    a.set_xlabel("ms")
fig.tight_layout()
fig.savefig(FIG / "saturation_distortion.png", dpi=130)
lvl = [np.max(np.abs(saturate(np.array([C.LEVEL_REF]), g))) for g in (1.5, 4)]
check("Saturation level match", np.allclose(lvl, C.LEVEL_REF), f"out at input {C.LEVEL_REF}: {lvl}")

# 4. Wah ---------------------------------------------------------------------
noise = rng.standard_normal(FS * 4) * 0.2
w = Wah()
out = []
for i in range(0, len(noise), B):
    u = i / len(noise)
    fc = 350 * (2500 / 350) ** u
    out.append(w.process(noise[i:i + B], fc, True))
wah = np.concatenate(out)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
spec(ax[0], noise, "white noise in")
spec(ax[1], wah, "Wah-wah out, fc swept 350 -> 2500 Hz (log)")
fig.tight_layout()
fig.savefig(FIG / "wah.png", dpi=130)
# band centre = peak of (output PSD / input PSD) in the first and last 0.25 s
from scipy.signal import welch  # noqa: E402
def band_peak(y, xin):
    f, Py = welch(y, FS, nperseg=2048)
    _, Px = welch(xin, FS, nperseg=2048)
    return f[np.argmax(Py / Px)]
q = FS // 4
lo, hi = band_peak(wah[:q], noise[:q]), band_peak(wah[-q:], noise[-q:])
check("Wah band moves up", 300 < lo < 480 and 2000 < hi < 2700,
      f"band peak ~{lo:.0f} Hz at start (fc 350..~400), ~{hi:.0f} Hz at end (fc ~2400..2500)")

# 5. Speed -------------------------------------------------------------------
from scipy.signal import chirp  # noqa: E402
tt = np.arange(FS * 3) / FS
ch = 0.5 * chirp(tt, 200, tt[-1], 20000, method="linear")
def run_speed(src, s, aa=True):
    r = SpeedReader()
    pos, out = 0.0, []
    while pos + s * B < len(src) - 2:
        if aa:
            out.append(r.read(src, pos, B, s))
        else:   # plain interpolation, filter disabled
            idx = pos + s * np.arange(B)
            i = np.floor(idx).astype(int)
            fr = idx - i
            out.append(src[i] * (1 - fr) + src[i + 1] * fr)
        pos += s * B
    return np.concatenate(out)
y_aa = run_speed(ch, 1.5, True)
y_no = run_speed(ch, 1.5, False)
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
spec(ax[0], ch, "chirp 200 Hz -> 20 kHz (1x)")
spec(ax[1], y_no, "1.5x, no anti-alias (folds back)")
spec(ax[2], y_aa, "1.5x, low-pass below Fs/(2s) first")
for a in ax:
    a.set_ylim(0, FS / 2)
fig.tight_layout()
fig.savefig(FIG / "speed_alias.png", dpi=130)
dur_ratio = len(y_aa) / len(ch)
check("Speed 1.5x duration", abs(dur_ratio - 2 / 3) < 0.01, f"length ratio {dur_ratio:.3f} (expected 0.667)")
# energy of the folded part in the last second (input above 14.7 kHz -> should be gone)
tail_aa = np.sqrt(np.mean(y_aa[-FS // 2:] ** 2))
tail_no = np.sqrt(np.mean(y_no[-FS // 2:] ** 2))
check("Speed anti-alias", tail_aa < 0.05 * tail_no,
      f"RMS of the out-of-band end: {tail_aa:.4f} with filter vs {tail_no:.4f} without")

# 6. Pitch -------------------------------------------------------------------
tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(FS * 2) / FS)).astype(np.float32)
fig, ax = plt.subplots(figsize=(9, 3.5))
for semis in (-4, 0, 4):
    y = pitch_shift(tone, semis)
    seg = y[FS // 2: FS // 2 + 32768] * np.hanning(32768)
    Y = np.abs(np.fft.rfft(seg))
    f = np.fft.rfftfreq(32768, 1 / FS)
    k = np.argmax(Y)
    # parabolic interpolation of the peak
    a, b, c = np.log(Y[k - 1:k + 2] + 1e-12)
    fk = (k + 0.5 * (a - c) / (a - 2 * b + c)) * FS / 32768
    exp = 440 * 2 ** (semis / 12)
    cents = 1200 * np.log2(fk / exp)
    check(f"Pitch {semis:+d} st", abs(cents) < 5 and len(y) == len(tone),
          f"peak {fk:.1f} Hz, expected {exp:.1f} Hz ({cents:+.2f} cents), length kept")
    ax.plot(f, 20 * np.log10(Y / Y.max() + 1e-9), label=f"{semis:+d} st", lw=0.8)
ax.set_xlim(200, 800)
ax.set_ylim(-80, 3)
ax.legend()
ax.set_title("Phase vocoder pitch shift of a 440 Hz tone")
ax.set_xlabel("Hz")
fig.tight_layout()
fig.savefig(FIG / "pitch.png", dpi=130)

# 7. Volume ------------------------------------------------------------------
v = Volume()
ones = np.ones(FS)
y = blocks(lambda b: v.process(b, -6.0), ones)
check("Volume -6 dB", abs(y[-1] - 10 ** (-6 / 20)) < 1e-6,
      f"steady gain {y[-1]:.4f} (= {20 * np.log10(y[-1]):.2f} dB), "
      f"ramp finished after {np.argmax(y <= 0.50119) / FS * 1000:.1f} ms")

# 8. Limiter -----------------------------------------------------------------
lim, v = Limiter(), Volume()
loud = 0.95 * np.sin(2 * np.pi * 220 * np.arange(FS) / FS)          # near full scale
y = blocks(lambda b: lim.process(v.process(b, 6.0)), loud)            # +6 dB -> peaks ~1.9
quiet = 0.3 * np.sin(2 * np.pi * 220 * np.arange(FS) / FS)
lim2 = Limiter()
yq = blocks(lim2.process, quiet)
check("Limiter", np.max(np.abs(y)) < 1.0 and np.allclose(yq, quiet),
      f"+6 dB on a 0.95 sine -> peak {np.max(np.abs(y)):.3f}, settled peak "
      f"{np.max(np.abs(y[-FS // 4:])):.3f}; a 0.3 sine passes unchanged")

print(f"\n{sum(ok for _, ok in results)}/{len(results)} checks passed; figures in {FIG}")
sys.exit(0 if all(ok for _, ok in results) else 1)
