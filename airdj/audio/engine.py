"""Real-time audio engine: transport + chain, run inside the sounddevice callback.

Per 512-sample block:
  read (speed) -> pitch  ->  Saturation -> Distortion -> Wah-wah -> Delay -> Reverb -> Volume -> Limiter

Two pitch modes (config.PITCH_MODE, switchable while playing with set_pitch_mode):
  realtime: the speed-read source goes through a streaming phase vocoder (realtime_pitch.py)
  offline:  the speed reader reads one of the pre-rendered -4..+4 versions (pitch.py)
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
from .realtime_pitch import StreamingPitch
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
    def __init__(self, params, pitch_mode=None):
        self.p = params
        self.fs = C.FS
        self.pitch_mode = pitch_mode or C.PITCH_MODE
        params.pitch_continuous = self.pitch_mode == "realtime"
        self.source = None
        self.bank = None              # offline mode only, built on first use
        self.stream_pitch = StreamingPitch()
        self.rt_reader = SpeedReader()
        self._fade_from = None        # pitch mode to crossfade out of in the next block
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
            self.source = x
            self.bank = PitchBank(x) if self.pitch_mode == "offline" else None
            self.length = len(x)
            self.pos = 0.0
            self.cur_semi = 0
            self.reader = SpeedReader()
            self._prime_realtime()
            self._fade_from = None
            self._build_chain()
            self.name = Path(path).name

    def toggle(self):
        if self.source is not None:
            self.playing = not self.playing

    def seek(self, frac):
        if self.source is not None:
            with self._lock:
                self.pos = max(0.0, min(1.0, frac)) * (self.length - 1)
                self.reader.reset()
                self._prime_realtime()

    def set_pitch_mode(self, mode):
        """Switch between "realtime" and "offline" pitch; crossfades over one block."""
        if mode == self.pitch_mode:
            return
        bank = self.bank
        if mode == "offline" and bank is None and self.source is not None:
            bank = PitchBank(self.source)     # outside the lock: may read the disk cache
        with self._lock:
            self.bank = bank
            if mode == "realtime":
                self._prime_realtime()
            else:
                self.reader = SpeedReader()
                self.cur_semi = 0 if bank is None else self.cur_semi
            self._fade_from = self.pitch_mode if self.source is not None else None
            self.pitch_mode = mode
            self.p.pitch_continuous = mode == "realtime"
            if mode == "offline":                 # only whole-semitone versions exist
                self.p.semitone = int(round(self.p.semitone))

    @property
    def pitch_bank(self):
        """The pre-rendered versions if they are in use (offline mode), else None."""
        return self.bank if self.pitch_mode == "offline" else None

    def _prime_realtime(self):
        """Fill the streaming vocoder with the audio just before the play position."""
        self.rt_reader = SpeedReader()
        if self.source is None:
            self.stream_pitch.reset()
            return
        s = self.p.speed
        m = C.PV_NFFT + C.PV_HOP
        hist = self.rt_reader.read(self.source, self.pos - s * m, m, s)
        self.stream_pitch.prime(hist, self.p.semitone)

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
        if self.playing and self.source is not None:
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
        x = self._read_mode(self.pitch_mode, n, s)
        if self._fade_from is not None:
            old = self._read_mode(self._fade_from, n, s)
            fade = np.linspace(0.0, 1.0, n)
            x = (1 - fade) * old + fade * x
            self._fade_from = None
        self.pos += s * n
        if self.pos >= self.length - 1:
            if C.LOOP:
                self.pos -= self.length - 1
                self.reader.reset()
                self.rt_reader.reset()
            else:
                self.pos = 0.0
                self.playing = False
        return x

    def _read_mode(self, mode, n, s):
        if mode == "offline" and self.bank is not None:
            return self._read_offline(n, s)
        samples = self.rt_reader.read(self.source, self.pos, n, s)
        return self.stream_pitch.process(samples, self.p.semitone)

    def _read_offline(self, n, s):
        versions = self.bank.versions
        target = int(round(self.p.semitone))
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
