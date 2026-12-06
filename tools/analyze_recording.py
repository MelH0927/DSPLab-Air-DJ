"""Compare a recording made in the app (key C): waveform + spectrogram before/after,
plus the gesture trace (raw vs smoothed control value -> jitter and lag).

    python tools/analyze_recording.py recordings/airdj_20261206_153000
    python tools/analyze_recording.py            # newest recording
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import spectrogram  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airdj import config as C  # noqa: E402

if len(sys.argv) > 1:
    base = sys.argv[1].removesuffix("_wet.wav").removesuffix("_dry.wav")
else:
    wets = sorted(C.RECORD_DIR.glob("*_wet.wav"))
    if not wets:
        sys.exit("no recordings found")
    base = str(wets[-1]).removesuffix("_wet.wav")

dry, fs = sf.read(base + "_dry.wav")
wet, _ = sf.read(base + "_wet.wav")
t = np.arange(len(dry)) / fs

fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
ax[0].plot(t, dry, lw=0.4, label="before effects (after speed/pitch)")
ax[0].plot(t, wet, lw=0.4, alpha=0.7, label="after effects + volume")
ax[0].legend(loc="upper right")
ax[0].set_title("Waveform")
for a, x, name in ((ax[1], dry, "before"), (ax[2], wet, "after")):
    f, tt, S = spectrogram(x, fs, nperseg=2048, noverlap=1536)
    a.pcolormesh(tt, f, 10 * np.log10(S + 1e-12), shading="auto", vmin=-120, vmax=-30)
    a.set_ylim(0, 6000)
    a.set_ylabel("Hz")
    a.set_title(f"Spectrogram {name}")
ax[2].set_xlabel("time (s)")
fig.tight_layout()
out = base + "_compare.png"
fig.savefig(out, dpi=120)
print("wrote", out)

trace = Path(base + "_gestures.csv")
if trace.exists():
    rows = list(csv.DictReader(open(trace)))
    if rows:
        tt = np.array([float(r["t"]) for r in rows])
        tt -= tt[0]
        raw = np.array([float(r["ctrl_raw"]) for r in rows])
        sm = np.array([float(r["ctrl_smoothed"]) for r in rows])
        val = np.array([float(r["value"]) for r in rows])
        fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        ax[0].plot(tt, raw, ".-", lw=0.6, ms=2, label="raw control (deg for knobs)")
        ax[0].plot(tt, sm, lw=1.2, label=f"moving average N={C.SMOOTH_N}")
        ax[0].legend()
        ax[0].set_title("Gesture control signal")
        ax[1].plot(tt, val, ".-", lw=0.8, ms=2)
        ax[1].set_title("Parameter value")
        ax[1].set_xlabel("time (s)")
        fig.tight_layout()
        out = base + "_gestures.png"
        fig.savefig(out, dpi=120)
        print("wrote", out)
        jitter = np.std(np.diff(raw)), np.std(np.diff(sm))
        print(f"frame-to-frame jitter (std of diff): raw {jitter[0]:.3f}, smoothed {jitter[1]:.3f}")
