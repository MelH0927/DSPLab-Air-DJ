"""MediaPipe Hand Landmarker wrapper + per-hand features (proposal 4.1).

Landmark indices: 0 wrist, 4 thumb tip, 5/9/13/17 index/middle/ring/pinky MCP,
8/12/16/20 index/middle/ring/pinky tip.
"""
import math
##################
from pathlib import Path
##################
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from .. import config as C

WRIST, THUMB_TIP = 0, 4
MCP = (5, 9, 13, 17)
TIP = (8, 12, 16, 20)
PALM = (0, 5, 9, 13, 17)
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
               (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


@dataclass
class Hand:
    label: str
    px: np.ndarray            # (21, 2) pixel coordinates in the mirrored camera view
    world: np.ndarray         # (21, 3) metric landmarks, origin at the hand centre
    center: np.ndarray = field(init=False)
    palm_w: float = field(init=False)      # index MCP - pinky MCP, pixels
    palm_len: float = field(init=False)    # wrist - middle MCP, pixels
    curl: float = field(init=False)        # mean finger curl (world)
    curls: np.ndarray = field(init=False)
    gap_ti: float = field(init=False)      # thumb tip - index tip / palm width (world)
    gap_tm: float = field(init=False)      # thumb tip - middle tip / palm width (world)

    def __post_init__(self):
        p, w = self.px, self.world
        self.center = p[list(PALM)].mean(axis=0)
        self.palm_w = float(np.linalg.norm(p[5] - p[17])) + 1e-6
        self.palm_len = float(np.linalg.norm(p[0] - p[9])) + 1e-6
        pw3 = float(np.linalg.norm(w[5] - w[17])) + 1e-6
        self.curls = np.array([
            np.linalg.norm(w[t] - w[WRIST]) / (np.linalg.norm(w[m] - w[WRIST]) + 1e-6)
            for m, t in zip(MCP, TIP)])
        self.curl = float(self.curls.mean())
        self.gap_ti = float(np.linalg.norm(w[THUMB_TIP] - w[8]) / pw3)
        self.gap_tm = float(np.linalg.norm(w[THUMB_TIP] - w[12]) / pw3)

    @property
    def middle_curl(self):
        return float(self.curls[1])

    @property
    def size(self):
        """Hand size in pixels that survives turning the palm sideways (used by the clap)."""
        return max(self.palm_w, self.palm_len)

    @property
    def grip_gap(self):
        return min(self.gap_ti, self.gap_tm)

    def orientation(self):
        """In-plane angles (rad) of wrist->middle MCP and index MCP->pinky MCP, with lengths.

        Screen y points down, so a positive change is clockwise as seen on screen.
        """
        v1 = self.px[9] - self.px[0]
        v2 = self.px[17] - self.px[5]
        return (math.atan2(v1[1], v1[0]), float(np.hypot(*v1)),
                math.atan2(v2[1], v2[0]), float(np.hypot(*v2)))


def ensure_model():
    if C.MODEL_PATH.exists():
        return
    C.MODEL_PATH.parent.mkdir(exist_ok=True)
    print(f"Downloading hand model to {C.MODEL_PATH} ...")
    urllib.request.urlretrieve(C.MODEL_URL, C.MODEL_PATH)


class HandTracker:
    def __init__(self, num_hands=2):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        ensure_model()
        self._mp = mp
        opts = vision.HandLandmarkerOptions(
            # base_options=BaseOptions(model_asset_path=str(C.MODEL_PATH)),
            base_options=BaseOptions(model_asset_buffer=Path(C.MODEL_PATH).read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self._lm = vision.HandLandmarker.create_from_options(opts)
        self._last_ts = -1

    def detect(self, bgr, t_ms):
        """bgr: the already mirrored view image. Returns a list of Hand."""
        import cv2
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(t_ms), self._last_ts + 1)       # must strictly increase
        self._last_ts = ts
        res = self._lm.detect_for_video(img, ts)
        hands = []
        for i, lms in enumerate(res.hand_landmarks):
            px = np.array([[l.x * w, l.y * h] for l in lms])
            world = np.array([[l.x, l.y, l.z] for l in res.hand_world_landmarks[i]])
            label = res.handedness[i][0].category_name if res.handedness else str(i)
            hands.append(Hand(label, px, world))
        # two hands with the same label (it happens): make keys unique
        if len(hands) == 2 and hands[0].label == hands[1].label:
            hands.sort(key=lambda hh: hh.center[0])
            hands[0].label, hands[1].label = "Left", "Right"
        return hands

    def close(self):
        self._lm.close()
