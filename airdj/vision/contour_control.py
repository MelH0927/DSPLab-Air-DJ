"""Single foreground hand tracking and dwell control for a fixed webcam."""
import cv2
import numpy as np

from .. import config as C


class ForegroundHand:
    def __init__(self):
        self.background = None
        self.previous = None
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    @staticmethod
    def features(frame):
        return cv2.cvtColor(cv2.GaussianBlur(frame, (7, 7), 0), cv2.COLOR_BGR2LAB)

    def calibrate(self, frames):
        self.background = np.median([self.features(f) for f in frames], axis=0).astype('uint8')
        self.previous = None

    def detect(self, frame):
        delta = cv2.absdiff(self.features(frame), self.background)
        mask = np.uint8(delta.max(axis=2) > 18) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area = mask.size
        candidates = [c for c in contours if .004 * area < cv2.contourArea(c) < .32 * area]
        if not candidates:
            self.previous = None
            return None, None, mask
        contour = max(candidates, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(contour)
        # Zero border keeps the distance transform valid for contours touching the image edge.
        local = np.zeros((h+2, w+2), np.uint8)
        cv2.drawContours(local, [contour], -1, 255, -1, offset=(1-x, 1-y))
        distance = cv2.distanceTransform(local, cv2.DIST_L2, 5)
        _, _, _, peak = cv2.minMaxLoc(distance)
        center = np.array([x+peak[0]-1, y+peak[1]-1], dtype=float)
        if self.previous is not None:
            center = .4 * center + .6 * self.previous
        self.previous = center
        return center, contour, mask


class DwellControl:
    """2 rows x 4 columns of keys. Hold the hand still over a cell to select it,
    then move up/down to change its value. Losing the hand releases it and keeps the value."""
    ROWS, COLS = 2, 4
    DWELL_S = .55

    def __init__(self, params):
        self.p = params
        self.keys = ['pitch', 'volume', *params.order]
        self.release()

    def cell_index(self, center, shape):
        height, width = shape[:2]
        x, y = center
        return min(1, int(2*y/height))*4 + min(3, int(4*x/width))

    def progress(self, now):
        """Dwell progress 0..1 of the cell being hovered (1 once selected)."""
        if self.key is not None:
            return 1.
        if self.candidate is None:
            return 0.
        return min(1., (now-self.since)/self.DWELL_S)

    def release(self):
        self.key = self.candidate = None
        self.anchor = None

    def bounds(self, key):
        if key == 'pitch':
            return C.PITCH_MIN, C.PITCH_MAX
        return C.VOLUME_MIN_DB, C.VOLUME_MAX_DB

    def normalized(self, key):
        if key in self.p.effects:
            return self.p.effects[key].to_norm()
        lo, hi = self.bounds(key)
        value = self.p.semitone if key == 'pitch' else self.p.volume_db
        return (value-lo)/(hi-lo)

    def update(self, center, shape, now):
        if center is None:
            self.release()
            return
        height, width = shape[:2]
        x, y = center
        if self.key is None:
            candidate = self.keys[self.cell_index(center, shape)]
            if candidate != self.candidate or np.linalg.norm(center-self.anchor) > .035*height:
                self.candidate, self.since, self.anchor = candidate, now, center.copy()
            elif now-self.since >= self.DWELL_S:
                self.key, self.y0 = candidate, y
                self.value0 = self.normalized(candidate)
                self.p.focus = candidate
            return
        delta = (self.y0-y)/height
        if abs(delta) < .012:
            delta = 0.
        value = np.clip(self.value0 + delta/.50, 0., 1.)
        if self.key in self.p.effects:
            effect = self.p.effects[self.key]
            if delta or effect.active:
                effect.active = True
                effect.value = effect.from_norm(value)
        else:
            lo, hi = self.bounds(self.key)
            result = float(lo + value*(hi-lo))
            if self.key == 'pitch':
                self.p.semitone = result
            else:
                self.p.volume_db = result


class ContourPipeline:
    """ForegroundHand + DwellControl + the background-capture step, for the live app.

    Background capture: after a short countdown (time to move out of view) it takes the
    median of CALIB_FRAMES frames. Press B in the app to capture again.
    """
    COUNTDOWN_S = 1.5
    CALIB_FRAMES = 20

    def __init__(self, params):
        self.tracker = ForegroundHand()
        self.control = DwellControl(params)
        self.center = self.contour = self.mask = None
        self._frames = []
        self._calib_at = None

    @property
    def ready(self):
        return self.tracker.background is not None and self._calib_at is None

    def start_calibration(self, now):
        self._calib_at = now + self.COUNTDOWN_S
        self._frames = []
        self.control.release()

    def status(self, now):
        """Text for the on-screen notice while capturing the background, else ''."""
        if self._calib_at is None:
            return ""
        if now < self._calib_at:
            return f"Move out of view - capturing background in {self._calib_at - now:.1f} s"
        return f"Capturing background ... {len(self._frames)}/{self.CALIB_FRAMES}"

    def process(self, view, now):
        self.center = self.contour = self.mask = None
        if self._calib_at is not None:
            if now >= self._calib_at:
                self._frames.append(view.copy())
                if len(self._frames) >= self.CALIB_FRAMES:
                    self.tracker.calibrate(self._frames)
                    self._frames, self._calib_at = [], None
            self.control.release()
            return
        if self.tracker.background is None:
            self.start_calibration(now)
            return
        self.center, self.contour, self.mask = self.tracker.detect(view)
        self.control.update(self.center, view.shape, now)
