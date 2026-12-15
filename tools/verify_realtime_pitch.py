"""Offline checks of the realtime pitch path. Run from the repo root:
    python tools/verify_realtime_pitch.py

1. frequency accuracy at -4, 0, +0.5, +4 st and a glide that keeps rising,
2. phase re-lock: after a +4 st excursion, 0 st gives back the (delayed) input exactly,
3. latency, seek without a silent gap, realtime <-> offline switching, timing per block.
"""
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdj import config as C  # noqa: E402
from airdj.audio.engine import AudioEngine  # noqa: E402
from airdj.audio.realtime_pitch import StreamingPitch  # noqa: E402
from airdj.params import Params  # noqa: E402

FS, H = C.FS, C.BLOCK


def peak_hz(signal):
    magnitude = np.abs(np.fft.rfft(signal * np.hanning(len(signal)), 131072))
    return np.argmax(magnitude) * FS / 131072


def run(x, target_of):
    sp = StreamingPitch()
    return np.concatenate([sp.process(x[i:i + H], target_of(i))
                           for i in range(0, len(x) - H + 1, H)])


def main():
    # 1. accuracy ------------------------------------------------------------------
    tone = 0.4 * np.sin(2 * np.pi * 440 * np.arange(FS * 4) / FS)
    for target in (-4, 0, 0.5, 4):
        y = run(tone, lambda i: target)
        actual, expected = peak_hz(y[-FS:]), 440 * 2 ** (target / 12)
        print(f"{target:+.2f} st: {actual:7.2f} Hz (expected {expected:.2f})")
        assert abs(actual - expected) < 1
    sp, chunks = StreamingPitch(), []
    for k, target in enumerate(np.linspace(-4, 4, 301)):
        chunks.append(sp.process(tone[k * 257:(k + 1) * 257], target))
    peaks = [peak_hz(w) for w in np.array_split(np.concatenate(chunks)[4096:], 6)]
    assert np.all(np.diff(peaks) > 0)
    print("glide peaks (Hz):", np.round(peaks, 1))

    # 2. latency and phase re-lock ---------------------------------------------------
    rng = np.random.default_rng(0)
    x = np.zeros(FS * 10)
    x[np.arange(FS // 2, len(x), FS // 4)] = 1.0          # click train
    x += 0.05 * rng.standard_normal(len(x))
    fresh = run(x, lambda i: 0)
    lag = int(np.argmax(np.correlate(fresh[:FS], x[:FS - 4000], "valid")))
    print(f"latency: {lag} samples = {1000 * lag / FS:.1f} ms")
    back = run(x, lambda i: 4 if FS <= i < 3 * FS else 0)
    a, b = 5 * FS, 9 * FS
    for name, y in (("fresh 0 st", fresh), ("0 st after +4 st", back)):
        err = y[a + lag:b + lag] - x[a:b]
        db = 10 * np.log10(np.sum(err ** 2) / np.sum(x[a:b] ** 2) + 1e-30)
        print(f"{name:17s}: difference from the delayed input {db:7.1f} dB")
        assert db < -100

    # 3. engine: seek without a gap, mode switching, timing ------------------------
    params = Params()
    eng = AudioEngine(params, "realtime")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "tone.wav"
        sf.write(path, tone, FS, subtype="FLOAT")
        eng.load(path)
        eng.seek(0.5)
        first = eng.render_block(H)
        print(f"first block after seek: rms {np.sqrt(np.mean(first ** 2)):.3f} (tone rms 0.283)")
        assert np.sqrt(np.mean(first ** 2)) > 0.2
        params.semitone = 3
        times = []
        for _ in range(200):
            t = perf_counter()
            eng.render_block(H)
            times.append(1000 * (perf_counter() - t))
        eng.set_pitch_mode("offline")
        while eng.bank.ready < eng.bank.total:
            eng.render_block(H)
        out = np.concatenate([eng.render_block(H) for _ in range(120)])
        print(f"offline +3 st: {peak_hz(out):.2f} Hz (expected {440 * 2 ** 0.25:.2f})")
        assert abs(peak_hz(out) - 440 * 2 ** 0.25) < 1
        eng.set_pitch_mode("realtime")
        out = np.concatenate([eng.render_block(H) for _ in range(120)])
        assert abs(peak_hz(out) - 440 * 2 ** 0.25) < 1
        eng.stop()
    print(f"realtime render_block: p95 {np.percentile(times, 95):.2f} ms, "
          f"max {max(times):.2f} ms (budget {1000 * H / FS:.1f} ms)")
    print("all checks passed")


if __name__ == "__main__":
    main()
