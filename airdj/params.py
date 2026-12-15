"""Parameter state shared between the gesture loop (writer) and the audio callback (reader).

Single float/int/bool attribute writes are atomic in CPython, so the audio thread
can read the latest target values at the start of every block without a lock.
"""
import math
from dataclasses import dataclass

from . import config as C


@dataclass
class EffectParam:
    key: str
    label: str
    vmin: float
    vmax: float
    default: float
    unit: str
    log: bool
    value: float = 0.0
    active: bool = False   # False = bypass. Becomes True the first time the knob is grabbed.

    def __post_init__(self):
        self.value = self.default

    # normalised position 0..1 (log-scaled for the wah centre frequency)
    def to_norm(self, v=None):
        v = self.value if v is None else v
        if self.log:
            return math.log(v / self.vmin) / math.log(self.vmax / self.vmin)
        return (v - self.vmin) / (self.vmax - self.vmin)

    def from_norm(self, u):
        u = min(1.0, max(0.0, u))
        if self.log:
            return self.vmin * (self.vmax / self.vmin) ** u
        return self.vmin + u * (self.vmax - self.vmin)

    def reset(self):
        self.value = self.default
        self.active = False

    def text(self):
        if self.key == "speed":
            return f"{self.value:.2f}x"
        if not self.active:
            return "OFF"
        if self.unit == "%":
            return f"{self.value * 100:.0f}% wet"
        if self.unit == "Hz":
            return f"{self.value:,.0f} Hz"
        return f"drive {self.value:.1f}x"


class Params:
    def __init__(self):
        self.effects = {k: EffectParam(k, lab, lo, hi, d, u, lg)
                        for (k, lab, lo, hi, d, u, lg) in C.EFFECTS}
        self.order = [e[0] for e in C.EFFECTS]
        self.volume_db = 0.0
        self.semitone = 0          # float in realtime pitch mode, int in offline mode
        self.pitch_continuous = True   # set by the audio engine from its pitch mode
        self.focus = None          # key of the item shown in the big gauge
        self.reset_serial = 0      # bumped on reset-all so the audio side can clear state

    @property
    def speed(self):
        return self.effects["speed"].value

    def reset_all(self):
        for e in self.effects.values():
            e.reset()
        self.volume_db = 0.0
        self.semitone = 0
        self.reset_serial += 1

    def reset_one(self, key):
        self.effects[key].reset()
