"""Real-time audio engine: transport + chain, run inside the sounddevice callback.

Per 512-sample block:
  read (pitch version, speed)  ->  Saturation -> Distortion -> Wah-wah -> Delay -> Reverb -> Volume
"""
import datetime as dt
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .. import config as C
from .effects import Delay, Limiter, Reverb, Volume, Wah, Waveshaper, hard_clip, saturate
from .pitch import PitchBank
from .speed import SpeedReader


def load_audio(path, fs=C.FS):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)                               # mono (first version setting)
    if sr != fs:
        from math import gcd
        g = gcd(int(sr), fs)
        x = resample_poly(x, fs // g, int(sr) // g).astype(np.float32)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.99:
        x = x * (0.99 / peak)
    return x


class AudioEngine:
    def __init__(self, params):
        self.p = params
        self.fs = C.FS
        self.bank = None
        self.name = ""
        self.length = 0
        self.pos = 0.0
        self.playing = False
        self.cur_semi = 0
        self.reader = SpeedReader()
        self._build_chain()
        self._reset_serial = params.reset_serial
        self.stream = None
        self.status_msg = ""
        self.level = 0.0
        # recording of (dry, wet) blocks
        self.recording = False
        self._rec_dry, self._rec_wet = [], []
        self._lock = threading.Lock()

    def _build_chain(self):
        self.sat = Waveshaper(saturate, C.EFFECTS[3][3])
        self.dist = Waveshaper(hard_clip, C.EFFECTS[4][3])
        self.wah = Wah()
        self.delay = Delay()
        self.reverb = Reverb()
        self.vol = Volume()
        self.limiter = Limiter()

    # ------------------------------------------------------------ transport
    def load(self, path):
        x = load_audio(path)
        with self._lock:
            self.playing = False
            if self.bank:
                self.bank.close()
            self.bank = PitchBank(x)
            self.length = len(x)
            self.pos = 0.0
            self.cur_semi = 0
            self.reader = SpeedReader()
            self._build_chain()
            self.name = Path(path).name

    def toggle(self):
        if self.bank is not None:
            self.playing = not self.playing

    def seek(self, frac):
        if self.bank is not None:
            with self._lock:
                self.pos = max(0.0, min(1.0, frac)) * (self.length - 1)
                self.reader.reset()

    @property
    def time_s(self):
        return self.pos / self.fs

    @property
    def dur_s(self):
        return self.length / self.fs

    def start(self):
        import sounddevice as sd
        self.stream = sd.OutputStream(samplerate=self.fs, blocksize=C.BLOCK, channels=2,
                                      dtype="float32", device=C.OUTPUT_DEVICE,
                                      latency=C.AUDIO_LATENCY, callback=self._callback)
        self.stream.start()

    def stop(self, timeout=1.5):
        """Close the output stream. Returns False if CoreAudio hung while stopping.

        PortAudio on macOS can deadlock inside AudioOutputUnitStop when the output
        device changes at the same moment (headphones / AirPods connecting, default
        output switched). The stop therefore runs in a helper thread that we give up
        on after `timeout`; the caller should then exit the process hard.
        """
        if self.bank:
            self.bank.close()
        if self.stream is None:
            return True
        stream, self.stream = self.stream, None

        def close():
            try:
                stream.abort()       # no buffer drain: we are quitting anyway
                stream.close()
            except Exception as e:
                print(f"[audio] {e}")

        th = threading.Thread(target=close, daemon=True)
        th.start()
        th.join(timeout)
        if th.is_alive():
            print("[audio] output stream did not stop (CoreAudio hang); exiting anyway")
            return False
        return True

    # ------------------------------------------------------------ processing
    def _callback(self, outdata, frames, time_info, status):
        if status:
            self.status_msg = str(status)
        y = np.zeros(frames)
        if self.playing and self.bank is not None:
            with self._lock:
                for i in range(0, frames, C.BLOCK):
                    n = min(C.BLOCK, frames - i)
                    y[i:i + n] = self.render_block(n)
        np.clip(y, -1.0, 1.0, out=y)
        self.level = 0.8 * self.level + 0.2 * float(np.sqrt(np.mean(y ** 2)) if frames else 0)
        outdata[:, 0] = y
        outdata[:, 1] = y

    def render_block(self, n):
        """Produce n output samples and advance the transport. Usable offline as well."""
        p = self.p
        if p.reset_serial != self._reset_serial:      # reset all: clear tails
            self._reset_serial = p.reset_serial
            self.delay.reset()
            self.reverb.reset()
            self.wah.reset()
        s = p.speed
        dry = self._read(n, s)

        e = p.effects
        x = self.sat.process(dry, e["saturation"].value, e["saturation"].active)
        x = self.dist.process(x, e["distortion"].value, e["distortion"].active)
        x = self.wah.process(x, e["wah"].value, e["wah"].active)
        x = self.delay.process(x, e["delay"].value if e["delay"].active else 0.0)
        x = self.reverb.process(x, e["reverb"].value if e["reverb"].active else 0.0)
        x = self.vol.process(x, p.volume_db)
        x = self.limiter.process(x)

        if self.recording:
            self._rec_dry.append(dry.astype(np.float32))
            self._rec_wet.append(np.clip(x, -1, 1).astype(np.float32))
        return x

    def _read(self, n, s):
        versions = self.bank.versions
        target = int(self.p.semitone)
        src = versions[self.cur_semi]
        x = self.reader.read(src, self.pos, n, s)
        if target != self.cur_semi and target in versions:
            # switch at the same play position, crossfading over this block
            new_reader = SpeedReader()
            xn = new_reader.read(versions[target], self.pos, n, s)
            fade = np.linspace(0.0, 1.0, n)
            x = (1 - fade) * x + fade * xn
            self.reader = new_reader
            self.cur_semi = target
        self.pos += s * n
        if self.pos >= self.length - 1:
            if C.LOOP:
                self.pos -= self.length - 1
                self.reader.reset()
            else:
                self.pos = 0.0
                self.playing = False
        return x

    # ------------------------------------------------------------ recording
    def toggle_record(self):
        """Start/stop recording. On stop, writes <stamp>_dry.wav and <stamp>_wet.wav."""
        if not self.recording:
            self._rec_dry, self._rec_wet = [], []
            self.recording = True
            return None
        self.recording = False
        if not self._rec_wet:
            return None
        C.RECORD_DIR.mkdir(exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        base = C.RECORD_DIR / f"airdj_{stamp}"
        sf.write(f"{base}_dry.wav", np.concatenate(self._rec_dry), self.fs)
        sf.write(f"{base}_wet.wav", np.concatenate(self._rec_wet), self.fs)
        self._rec_dry, self._rec_wet = [], []
        return base
