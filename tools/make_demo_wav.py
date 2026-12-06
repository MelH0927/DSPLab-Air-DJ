"""Synthesise a 32 s test loop (drums, bass, chords) to assets/demo_loop.wav.

    python tools/make_demo_wav.py
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airdj import config as C  # noqa: E402

FS = C.FS
BPM = 120
BEAT = 60 / BPM
BARS = 16
N = int(BARS * 4 * BEAT * FS)
rng = np.random.default_rng(1)


def env(n, a=0.005, d=0.2):
    t = np.arange(n) / FS
    return np.minimum(1, t / a) * np.exp(-t / d)


def place(out, sig, t):
    i = int(t * FS)
    j = min(len(out), i + len(sig))
    out[i:j] += sig[: j - i]


def note(f, dur, kind="saw", decay=0.4):
    n = int(dur * FS)
    t = np.arange(n) / FS
    if kind == "saw":
        s = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 12) if f * k < FS / 2)
    else:
        s = np.sin(2 * np.pi * f * t)
    return s * env(n, 0.01, decay)


out = np.zeros(N)
kick_n = int(0.35 * FS)
tk = np.arange(kick_n) / FS
kick = np.sin(2 * np.pi * (45 + 90 * np.exp(-tk / 0.04)) * tk) * env(kick_n, 0.001, 0.12)
snare = rng.standard_normal(int(0.2 * FS)) * env(int(0.2 * FS), 0.001, 0.06) * 0.5
hat = np.diff(rng.standard_normal(int(0.05 * FS) + 1)) * env(int(0.05 * FS), 0.001, 0.015) * 0.25

chords = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [196.0, 246.94, 293.66], [164.81, 196.0, 246.94]]
bass = [110.0, 87.31, 98.0, 82.41]
for bar in range(BARS):
    t0 = bar * 4 * BEAT
    for b in range(4):
        place(out, kick * 0.9, t0 + b * BEAT)
        if b in (1, 3):
            place(out, snare, t0 + b * BEAT)
        for e in range(2):
            place(out, hat, t0 + (b + e / 2) * BEAT)
    ch = chords[bar % 4]
    for f in ch:
        place(out, note(f, 4 * BEAT, "saw", 1.2) * 0.06, t0)
    for b in range(4):
        place(out, note(bass[bar % 4], BEAT * 0.9, "sine", 0.3) * 0.35, t0 + b * BEAT)
    # a little melody so pitch / wah changes are easy to hear
    for k, step in enumerate([0, 2, 4, 2, 7, 4, 2, 0]):
        place(out, note(ch[0] * 2 * 2 ** (step / 12), BEAT * 0.45, "saw", 0.15) * 0.05,
              t0 + k * BEAT / 2)

out *= 0.8 / np.max(np.abs(out))
dst = C.ROOT / "assets" / "demo_loop.wav"
dst.parent.mkdir(exist_ok=True)
sf.write(dst, out.astype(np.float32), FS)
print(f"wrote {dst} ({N / FS:.1f} s)")
