"""Offline regression and timing check for the live audio path. Run from repo root."""
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airdj import config as C
from airdj.audio.engine import AudioEngine
from airdj.params import Params


def peak_hz(signal):
    magnitude = np.abs(np.fft.rfft(signal * np.hanning(len(signal)), 131072))
    return np.argmax(magnitude) * C.FS / 131072


def main():
    h = C.BLOCK
    tone = 0.4 * np.sin(2 * np.pi * 440 * np.arange(C.FS * 4) / C.FS)
    params = Params()
    engine = AudioEngine(params)
    times = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'tone.wav'
        sf.write(path, tone, C.FS, subtype='FLOAT')
        engine.load(path)
        for target in (-4, 0, 0.5, 4):
            engine.seek(0)
            params.semitone = target
            blocks = []
            for _ in range(120):
                start = perf_counter()
                blocks.append(engine.render_block(h))
                times.append(1000 * (perf_counter() - start))
            actual = peak_hz(np.concatenate(blocks)[-44100:])
            expected = 440 * 2 ** (target / 12)
            print(f'{target:+.2f} st: {actual:.2f} Hz (expected {expected:.2f})')
            assert abs(actual - expected) < 1
            assert engine.pos == 120 * h
        engine.seek(0)
        chunks = []
        for target in np.linspace(-4, 4, 301):
            params.semitone = target
            chunks.append(engine.render_block(257))
        glide = np.concatenate(chunks)
        peaks = [peak_hz(w) for w in np.array_split(glide[4096:], 6)]
        assert len(glide) == 301 * 257 and np.all(np.isfinite(glide))
        assert np.all(np.diff(peaks) > 0)
        print('Glide peaks (Hz):', np.round(peaks, 1))
        print(f'Full render_block time: p95={np.percentile(times,95):.2f} ms, '
              f'max={max(times):.2f} ms, budget={1000*h/C.FS:.2f} ms')


if __name__ == '__main__':
    main()
