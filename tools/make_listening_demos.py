"""Listening demos for the report / presentation. WAVs go to figures/audio/.

    python tools/make_listening_demos.py [song.wav]

 A. Speed 1.5x, with vs without the anti-alias low-pass
    - a 200 Hz -> 20 kHz chirp (the aliasing is easy to hear: a tone sweeping UP
      from 0 Hz near the end, where the input is already sweeping out of hearing)
    - a song (default assets/demo_loop.wav, first 15 s)
 B. Pitch shift (multiply every frequency) vs frequency shift (add the same Hz)
    on a 220 Hz tone with harmonics. Both end with the same 277 Hz fundamental.

Turn the volume down before playing: the chirp ends in very high frequencies.
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import chirp, hilbert

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airdj import config as C  # noqa: E402
from airdj.audio.engine import load_audio  # noqa: E402
from airdj.audio.speed import SpeedReader  # noqa: E402

FS, B = C.FS, C.BLOCK
OUT = C.ROOT / "figures" / "audio"
OUT.mkdir(parents=True, exist_ok=True)


def fade(x, s=0.02):
    n = int(s * FS)
    w = np.ones(len(x))
    w[:n] = np.linspace(0, 1, n)
    w[-n:] = np.linspace(1, 0, n)
    return x * w


def save(name, x, peak=0.3):
    x = fade(np.asarray(x, float))
    x = x / (np.max(np.abs(x)) + 1e-12) * peak
    sf.write(OUT / name, x.astype(np.float32), FS)
    print("wrote", OUT / name)


def speed(src, s, aa):
    """Same reading as the app (SpeedReader); aa=False skips the low-pass."""
    r = SpeedReader()
    pos, out = 0.0, []
    while pos + s * B < len(src) - 2:
        if aa:
            out.append(r.read(src, pos, B, s))
        else:
            idx = pos + s * np.arange(B)
            i = np.floor(idx).astype(int)
            fr = idx - i
            out.append(src[i] * (1 - fr) + src[i + 1] * fr)
        pos += s * B
    return np.concatenate(out)


# A. speed / anti-alias --------------------------------------------------------
t = np.arange(FS * 6) / FS
ch = chirp(t, 200, t[-1], 20000, method="linear")
save("A1_chirp_1x.wav", ch)
save("A2_chirp_1.5x_no_antialias.wav", speed(ch, 1.5, False))
save("A3_chirp_1.5x_with_antialias.wav", speed(ch, 1.5, True))

song = Path(sys.argv[1]) if len(sys.argv) > 1 else C.ROOT / "assets" / "demo_loop.wav"
x = load_audio(song)[: FS * 15]
save("A4_song_1x.wav", x, peak=0.8)
save("A5_song_1.5x_no_antialias.wav", speed(x, 1.5, False), peak=0.8)
save("A6_song_1.5x_with_antialias.wav", speed(x, 1.5, True), peak=0.8)

# B. pitch shift vs frequency shift ---------------------------------------------
t = np.arange(FS * 3) / FS
f0, P = 220.0, 2 ** (4 / 12)               # +4 semitones -> 277.2 Hz
def tone(f):
    return sum(np.sin(2 * np.pi * k * f * t) / k for k in range(1, 9))  # 8 harmonics
dF = f0 * P - f0                            # the same 57.2 Hz added to every harmonic
orig = tone(f0)
shifted = np.real(hilbert(orig) * np.exp(2j * np.pi * dF * t))   # single-sideband shift
save("B1_tone_220Hz.wav", orig)
save("B2_pitch_x1.26_harmonic.wav", tone(f0 * P))
save("B3_freqshift_+57Hz_metallic.wav", shifted)
print(f"harmonics, pitch shift : {[round(k * f0 * P) for k in range(1, 5)]} Hz")
print(f"harmonics, freq shift  : {[round(k * f0 + dF) for k in range(1, 5)]} Hz")
