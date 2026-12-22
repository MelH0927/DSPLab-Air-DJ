"""OpenCV drawing + mouse buttons. Layout follows Fig. 2 of the proposal:
mirrored camera with a 2 x 3 effect grid on the left, the value panel on the right,
transport bar (Import WAV, Play/Pause, Vision, progress, Record, Reset All) at the bottom.

The camera area is drawn for the active vision back end: MediaPipe (2 x 3 effect grid,
hand skeleton) or OpenCV contour (2 x 4 dwell grid, hand outline, foreground mask inset).
"""
import math
import time

import cv2
import numpy as np

from . import config as C
from .vision.tracker import CONNECTIONS

M = C.MARGIN
CAM_X, CAM_Y = M, M
PANEL_X = CAM_X + C.CAM_VIEW_W + M
WIN_W = PANEL_X + C.PANEL_W + M
BAR_Y = CAM_Y + C.CAM_VIEW_H + M
WIN_H = BAR_Y + C.BAR_H + M

BG = (246, 244, 240)
INK = (60, 48, 40)
MUTED = (150, 140, 130)
CARD = (252, 251, 249)
LINE = (215, 208, 200)
ACCENT = (108, 112, 24)        # dark teal (BGR)
ACCENT_L = (200, 214, 160)
WARN = (60, 80, 220)
CONTOUR = (60, 200, 90)        # hand outline in the OpenCV mode
MODE_NAME = {"mediapipe": "MediaPipe", "opencv": "OpenCV"}
MODE_DESC = {"mediapipe": "MediaPipe Hand Landmarker - 21 landmarks",
             "opencv": "OpenCV - background subtraction + contour"}
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA


def text(img, s, org, scale=0.55, color=INK, thick=1, center=False, right=False):
    (tw, th), _ = cv2.getTextSize(s, FONT, scale, thick)
    x, y = org
    if center:
        x -= tw // 2
    elif right:
        x -= tw
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, color, thick, AA)
    return tw


def card(img, x0, y0, x1, y1, fill=CARD, border=LINE, thick=1):
    cv2.rectangle(img, (x0, y0), (x1, y1), fill, -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), border, thick, AA)


def fmt_t(s):
    s = max(0, int(s))
    return f"{s // 60}:{s % 60:02d}"


class UI:
    def __init__(self, params):
        self.p = params
        self.debug = False
        self.buttons = {}
        y0, y1 = BAR_Y + 26, BAR_Y + 64
        x = M + 14
        for name, w in (("import", 120), ("play", 120), ("vision", 190)):
            self.buttons[name] = (x, y0, x + w, y1)
            x += w + 12
        self.buttons["reset"] = (WIN_W - M - 14 - 120, y0, WIN_W - M - 14, y1)
        self.buttons["record"] = (self.buttons["reset"][0] - 12 - 110, y0, self.buttons["reset"][0] - 12, y1)
        self.progress = (x + 14, (y0 + y1) // 2, self.buttons["record"][0] - 110, (y0 + y1) // 2)
        self.cell_w = C.CAM_VIEW_W / C.GRID_COLS
        self.cell_h = C.CAM_VIEW_H / C.GRID_ROWS
        self._fps_t = time.monotonic()
        self.fps = 0.0
        self.vision = "mediapipe"

    # ------------------------------------------------------------ geometry
    def cell_of(self, pt):
        """Palm centre (view pixels) -> effect key, by row and column."""
        x, y = pt
        if not (0 <= x < C.CAM_VIEW_W and 0 <= y < C.CAM_VIEW_H):
            return None
        col = int(x // self.cell_w)
        row = int(y // self.cell_h)
        return self.p.order[row * C.GRID_COLS + col]

    def cell_rect(self, i):
        row, col = divmod(i, C.GRID_COLS)
        x0 = CAM_X + int(col * self.cell_w)
        y0 = CAM_Y + int(row * self.cell_h)
        return x0, y0, CAM_X + int((col + 1) * self.cell_w), CAM_Y + int((row + 1) * self.cell_h)

    def hit(self, x, y):
        for name, (x0, y0, x1, y1) in self.buttons.items():
            if x0 <= x <= x1 and y0 <= y <= y1:
                return name, None
        px0, py, px1, _ = self.progress
        if px0 - 6 <= x <= px1 + 6 and abs(y - py) <= 14:
            return "seek", (x - px0) / max(1, px1 - px0)
        return None, None

    # ------------------------------------------------------------ drawing
    def draw(self, view, hands, ctl, eng, notice="", vision="mediapipe", contour=None, det_ms=0.0):
        """vision: 'mediapipe' or 'opencv'; contour: the ContourPipeline (OpenCV mode);
        det_ms: smoothed hand-detection time per frame."""
        self.vision = vision
        now = time.monotonic()
        dt = now - self._fps_t
        self._fps_t = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 / dt
        img = np.full((WIN_H, WIN_W, 3), BG, np.uint8)
        if vision == "opencv" and contour is not None:
            self._camera_contour(img, view, contour, now)
            n_hands, adjusting = int(contour.center is not None), contour.control.key is not None
        else:
            self._camera(img, view, hands, ctl)
            n_hands, adjusting = len(hands), any(s.mode != "idle" for s in ctl.states.values())
        self._badge(img)
        self._panel(img, eng, ctl, n_hands, adjusting, det_ms, now)
        self._bar(img, eng)
        if notice:
            card(img, CAM_X + 20, CAM_Y + C.CAM_VIEW_H // 2 - 30,
                 CAM_X + C.CAM_VIEW_W - 20, CAM_Y + C.CAM_VIEW_H // 2 + 30, CARD, ACCENT, 2)
            text(img, notice, (CAM_X + C.CAM_VIEW_W // 2, CAM_Y + C.CAM_VIEW_H // 2 + 8),
                 0.7, ACCENT, 2, center=True)
        return img

    def _camera(self, img, view, hands, ctl):
        roi = img[CAM_Y:CAM_Y + C.CAM_VIEW_H, CAM_X:CAM_X + C.CAM_VIEW_W]
        roi[:] = view
        overlay = roi.copy()
        hover = {}
        locked = {}
        for h in hands:
            k = self.cell_of(h.center)
            st = ctl.states.get(h.label)
            if st and st.mode == "knob":
                locked[st.key] = h
            elif k is not None:
                hover[k] = h
        for i, key in enumerate(self.p.order):
            x0, y0, x1, y1 = self.cell_rect(i)
            ox0, oy0, ox1, oy1 = x0 - CAM_X, y0 - CAM_Y, x1 - CAM_X, y1 - CAM_Y
            fill = (238, 236, 232)
            if key in locked:
                fill = ACCENT_L
            elif key in hover:
                fill = (250, 250, 250)
            cv2.rectangle(overlay, (ox0, oy0), (ox1, oy1), fill, -1)
        a = 0.28
        cv2.addWeighted(overlay, a, roi, 1 - a, 0, roi)
        for i, key in enumerate(self.p.order):
            x0, y0, x1, y1 = self.cell_rect(i)
            e = self.p.effects[key]
            cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 1, AA)
            if key in locked:
                cv2.rectangle(img, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), ACCENT, 4, AA)
            elif key in hover:
                cv2.rectangle(img, (x0 + 1, y0 + 1), (x1 - 1, y1 - 1), (255, 255, 255), 3, AA)
            cv2.rectangle(img, (x0 + 8, y0 + 8), (x0 + 200, y0 + 56), (255, 255, 255), -1)
            text(img, e.label, (x0 + 16, y0 + 30), 0.62, INK, 2)
            text(img, e.text(), (x0 + 16, y0 + 50), 0.48, ACCENT if e.active else MUTED, 1)
        for i, h in enumerate(hands):
            self._hand(img, h, ctl, i)

    def _hand(self, img, h, ctl, idx=0):
        pts = (h.px + (CAM_X, CAM_Y)).astype(int)
        st = ctl.states.get(h.label)
        mode = st.mode if st else "idle"
        col = {"knob": ACCENT, "pinch": (40, 140, 230)}.get(mode, (255, 255, 255))
        for a, b in CONNECTIONS:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), col, 2, AA)
        for p in pts:
            cv2.circle(img, tuple(p), 3, (40, 40, 40), -1, AA)
        c = tuple((h.center + (CAM_X, CAM_Y)).astype(int))
        cv2.circle(img, c, 6, col, -1, AA)
        if mode == "knob":
            e = self.p.effects[st.key]
            r = int(max(30, h.palm_w * 0.9))
            u = e.to_norm()
            cv2.circle(img, c, r, (255, 255, 255), 3, AA)
            cv2.ellipse(img, c, (r, r), 0, 135, 135 + 270 * u, ACCENT, 6, AA)
            text(img, f"{e.label}: {e.text()}", (c[0], c[1] - r - 10), 0.6, ACCENT, 2, center=True)
        elif mode == "pinch":
            label = {"volume": f"Volume {self.p.volume_db:+.1f} dB",
                     "pitch": f"Pitch {self.p.semitone:+.2f} st",
                     "both": f"{self.p.volume_db:+.1f} dB / {self.p.semitone:+.2f} st"
                     }.get(st.axis, "pinch: move fwd/back or up/down")
            text(img, label, (c[0], c[1] - 40), 0.6, (40, 140, 230), 2, center=True)
        elif st and st.dwell > 0:
            frac = min(1.0, st.dwell / C.GRIP_DWELL_FRAMES)
            cv2.ellipse(img, c, (26, 26), -90, 0, 360 * frac, ACCENT, 3, AA)
        if self.debug:
            clap = f"  clap={ctl.clap_ratio:.1f}" \
                if ctl.clap_ratio is not None else ""
            lines = [f"{h.label}  mode={mode}{clap}",
                     f"curl={h.curl:.2f} [{C.GRIP_CURL_MIN:.2f},{C.GRIP_CURL_MAX:.2f}]",
                     f"grip gap={h.grip_gap:.2f} [{C.GRIP_GAP_MIN:.2f},{C.GRIP_GAP_MAX:.2f}]",
                     f"thumb-idx={h.gap_ti:.2f} thumb-mid={h.gap_tm:.2f}",
                     f"mid curl={h.middle_curl:.2f}  palm={h.palm_w:.0f}px size={h.size:.0f}px"]
            if st and st.mode != "idle":
                lines.append(f"ctrl raw={st.ctrl_raw:.2f} avg={st.ctrl:.2f}")
            x = CAM_X + 10 + idx * 300
            y = CAM_Y + C.CAM_VIEW_H - 10 - 18 * len(lines)
            sub = img[y - 6:y + 18 * len(lines) - 4, x - 6:x + 290]
            sub[:] = (sub * 0.35).astype(np.uint8)
            for i, s in enumerate(lines):
                text(img, s, (x, y + 18 * i + 8), 0.45, (255, 255, 255), 1)

    # ------------------------------------------------------------ OpenCV mode
    def _value_text(self, key):
        if key == "pitch":
            return f"{self.p.semitone:+.2f} st"
        if key == "volume":
            return f"{self.p.volume_db:+.1f} dB"
        return self.p.effects[key].text()

    def _label_of(self, key):
        return self.p.effects[key].label if key in self.p.effects else key.capitalize()

    def _camera_contour(self, img, view, cp, now):
        roi = img[CAM_Y:CAM_Y + C.CAM_VIEW_H, CAM_X:CAM_X + C.CAM_VIEW_W]
        roi[:] = view
        dc = cp.control
        rows, cols = dc.ROWS, dc.COLS
        cw, ch = C.CAM_VIEW_W / cols, C.CAM_VIEW_H / rows
        rects = []
        for i in range(rows * cols):
            r, c = divmod(i, cols)
            rects.append((int(c * cw), int(r * ch), int((c + 1) * cw), int((r + 1) * ch)))
        overlay = roi.copy()
        if cp.contour is not None:
            cv2.drawContours(overlay, [cp.contour], -1, CONTOUR, -1)
        for key, (x0, y0, x1, y1) in zip(dc.keys, rects):
            if key == dc.key:
                cv2.rectangle(overlay, (x0, y0), (x1, y1), ACCENT_L, -1)
            elif key == dc.candidate:
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (250, 250, 250), -1)
        cv2.addWeighted(overlay, 0.28, roi, 0.72, 0, roi)
        for key, (x0, y0, x1, y1) in zip(dc.keys, rects):
            x0, y0, x1, y1 = x0 + CAM_X, y0 + CAM_Y, x1 + CAM_X, y1 + CAM_Y
            cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 1, AA)
            if key == dc.key:
                cv2.rectangle(img, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), ACCENT, 4, AA)
            elif key == dc.candidate:
                cv2.rectangle(img, (x0 + 1, y0 + 1), (x1 - 1, y1 - 1), (255, 255, 255), 3, AA)
            active = key in ("pitch", "volume") or self.p.effects[key].active
            cv2.rectangle(img, (x0 + 8, y0 + 8), (x0 + 170, y0 + 56), (255, 255, 255), -1)
            text(img, self._label_of(key), (x0 + 16, y0 + 30), 0.62, INK, 2)
            text(img, self._value_text(key), (x0 + 16, y0 + 50), 0.48, ACCENT if active else MUTED, 1)
        if cp.contour is not None:
            cv2.drawContours(img, [cp.contour + (CAM_X, CAM_Y)], -1, CONTOUR, 2, AA)
        if cp.center is not None:
            c = (int(cp.center[0]) + CAM_X, int(cp.center[1]) + CAM_Y)
            col = ACCENT if dc.key else (255, 255, 255)
            cv2.circle(img, c, 7, col, -1, AA)
            cv2.circle(img, c, 7, (40, 40, 40), 1, AA)
            if dc.key is None:
                frac = dc.progress(now)
                if frac > 0:
                    cv2.ellipse(img, c, (26, 26), -90, 0, 360 * frac, ACCENT, 3, AA)
            else:
                # vertical slider beside the hand: its centre is where the key was selected
                u = dc.normalized(dc.key)
                sx, sy, half = c[0] + 46, int(dc.y0) + CAM_Y, 60
                cv2.line(img, (sx, sy - half), (sx, sy + half), (255, 255, 255), 8, AA)
                fy = int(sy + half - 2 * half * u)
                cv2.line(img, (sx, sy + half), (sx, fy), ACCENT, 8, AA)
                cv2.circle(img, (sx, fy), 9, ACCENT, -1, AA)
                top = int(cp.contour[:, 0, 1].min()) + CAM_Y if cp.contour is not None else c[1] - 40
                ty = top - 12 if top - 12 > CAM_Y + 24 else c[1] + 40
                text(img, f"{self._label_of(dc.key)}: {self._value_text(dc.key)}",
                     (c[0], ty), 0.6, ACCENT, 2, center=True)
        self._mask_inset(img, cp.mask)
        if self.debug:
            area = cv2.contourArea(cp.contour) / (C.CAM_VIEW_W * C.CAM_VIEW_H) if cp.contour is not None else 0
            lines = [f"background {'captured' if cp.tracker.background is not None else 'none'}",
                     f"contour area={area * 100:.1f}% of view [0.4, 32]",
                     f"candidate={dc.candidate}  dwell={dc.progress(now):.2f}",
                     f"selected={dc.key}"]
            x, y = CAM_X + 10, CAM_Y + C.CAM_VIEW_H - 10 - 18 * len(lines)
            sub = img[y - 6:y + 18 * len(lines) - 4, x - 6:x + 290]
            sub[:] = (sub * 0.35).astype(np.uint8)
            for i, s in enumerate(lines):
                text(img, s, (x, y + 18 * i + 8), 0.45, (255, 255, 255), 1)

    def _mask_inset(self, img, mask):
        """Foreground mask, bottom right of the camera view above the mode badge."""
        w, h = 208, int(208 * C.CAM_VIEW_H / C.CAM_VIEW_W)
        x1, y1 = CAM_X + C.CAM_VIEW_W - 10, CAM_Y + C.CAM_VIEW_H - 44
        x0, y0 = x1 - w, y1 - h
        if mask is None:
            small = np.full((h, w, 3), 30, np.uint8)
        else:
            small = cv2.cvtColor(cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST),
                                 cv2.COLOR_GRAY2BGR)
        img[y0:y1, x0:x1] = small
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x1, y1), (255, 255, 255), 2, AA)
        text(img, "foreground mask", (x0 + 6, y0 + 16), 0.42, CONTOUR, 1)

    def _badge(self, img):
        s = MODE_DESC[self.vision]
        (tw, _), _ = cv2.getTextSize(s, FONT, 0.45, 1)
        x1, y1 = CAM_X + C.CAM_VIEW_W - 10, CAM_Y + C.CAM_VIEW_H - 10
        x0, y0 = x1 - tw - 20, y1 - 26
        cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 40), -1)
        text(img, s, (x0 + 10, y1 - 9), 0.45, (255, 255, 255), 1)

    def _gauge(self, img, cx, cy, r, u, lo, hi):
        cv2.ellipse(img, (cx, cy), (r, r), 0, 180, 360, (205, 200, 195), 8, AA)
        if u is not None:
            cv2.ellipse(img, (cx, cy), (r, r), 0, 180, 180 + 180 * u, ACCENT, 8, AA)
            a = math.pi + math.pi * u
            tip = (int(cx + (r - 14) * math.cos(a)), int(cy + (r - 14) * math.sin(a)))
            cv2.line(img, (cx, cy), tip, ACCENT, 4, AA)
            cv2.circle(img, (cx, cy), 7, ACCENT, -1, AA)
        text(img, lo, (cx - r, cy + 22), 0.42, MUTED, center=True)
        text(img, hi, (cx + r, cy + 22), 0.42, MUTED, center=True)

    def _panel(self, img, eng, ctl, n_hands, adjusting, det_ms, now):
        x0, y0 = PANEL_X, CAM_Y
        x1, y1 = PANEL_X + C.PANEL_W, CAM_Y + C.CAM_VIEW_H
        card(img, x0, y0, x1, y1)
        f = self.p.focus
        if f in self.p.effects:
            e = self.p.effects[f]
            title, value, u = e.label, e.text(), e.to_norm()
            lo = f"{e.vmin:g}" + ("x" if e.unit == "x" else "%" if e.unit != "Hz" else "")
            if e.unit == "%":
                lo, hi = "0%", f"{e.vmax * 100:.0f}%"
            elif e.unit == "Hz":
                lo, hi = f"{e.vmin:.0f}", f"{e.vmax:,.0f} Hz"
            else:
                lo, hi = f"{e.vmin:g}x", f"{e.vmax:g}x"
        elif f == "volume":
            title, value = "Volume", f"{self.p.volume_db:+.1f} dB"
            u = (self.p.volume_db - C.VOLUME_MIN_DB) / (C.VOLUME_MAX_DB - C.VOLUME_MIN_DB)
            lo, hi = f"{C.VOLUME_MIN_DB:.0f} dB", f"{C.VOLUME_MAX_DB:.0f} dB"
        elif f == "pitch":
            title, value = "Pitch", f"{self.p.semitone:+.2f} semitones"
            u = (self.p.semitone - C.PITCH_MIN) / (C.PITCH_MAX - C.PITCH_MIN)
            lo, hi = f"{C.PITCH_MIN}", f"+{C.PITCH_MAX}"
        else:
            start = "Hold still over a cell" if self.vision == "opencv" else "Grip a cell to start"
            title, value, u, lo, hi = start, "", None, "", ""
        text(img, "ADJUSTING" if adjusting else "LAST TOUCHED", (x0 + 18, y0 + 28), 0.45, MUTED)
        pill = MODE_NAME[self.vision]
        (tw, _), _ = cv2.getTextSize(pill, FONT, 0.45, 1)
        card(img, x1 - 18 - tw - 20, y0 + 12, x1 - 18, y0 + 36, ACCENT_L, ACCENT, 1)
        text(img, pill, (x1 - 28 - tw, y0 + 29), 0.45, INK, 1)
        text(img, title, (x0 + 18, y0 + 58), 0.8, INK, 2)
        cx, cy = (x0 + x1) // 2, y0 + 170
        self._gauge(img, cx, cy, 92, u, lo, hi)
        text(img, value, (cx, cy + 52), 0.85, ACCENT, 2, center=True)

        # volume / pitch cards
        by = cy + 78
        w = (C.PANEL_W - 18 * 2 - 10) // 2
        for i, (name, val, key) in enumerate((
                ("Volume", f"{self.p.volume_db:+.1f} dB", "volume"),
                ("Pitch", f"{self.p.semitone:+.2f} st", "pitch"))):
            bx = x0 + 18 + i * (w + 10)
            card(img, bx, by, bx + w, by + 46, CARD, ACCENT if f == key else LINE, 2 if f == key else 1)
            text(img, name, (bx + 10, by + 19), 0.45, MUTED)
            text(img, val, (bx + 10, by + 39), 0.6, INK, 2)
        # hints / events
        y = y1 - 132
        recent = [(t, s) for (t, s) in ctl.events if now - t < 2.0]
        if recent:
            card(img, x0 + 14, y - 30, x1 - 14, y + 4, (225, 240, 228), ACCENT, 2)
            text(img, recent[-1][1], (x0 + 26, y - 8), 0.6, ACCENT, 2)
        y += 30
        if self.vision == "opencv":
            hint = ["hold still over a cell ~0.5 s = select it",
                    "then move up / down = change the value",
                    "hand out of view = release, [B] new background"]
        else:
            hint = ["grip a cell like a can, turn = knob",
                    "pinch + fwd/back = volume, up/down = pitch",
                    "snap over a cell = reset it, clap = reset all"]
        for i, s in enumerate(hint):
            text(img, s, (x0 + 18, y + 20 * i), 0.42, MUTED)
        text(img, f"detect {det_ms:5.1f} ms/frame   [V] switch  [S] screenshot",
             (x0 + 18, y1 - 34), 0.42, MUTED)
        log = "LOGGING [F]" if ctl.ftrace is not None else "[F] log"
        text(img, f"hands {n_hands}  {self.fps:4.1f} fps  [D] debug  {log}",
             (x0 + 18, y1 - 14), 0.42, MUTED)

    def _bar(self, img, eng):
        x0, y0, x1, y1 = M, BAR_Y, WIN_W - M, BAR_Y + C.BAR_H
        card(img, x0, y0, x1, y1)
        text(img, eng.name or "no audio loaded - Import WAV or press O", (x0 + 16, y0 + 18), 0.42, MUTED)
        labels = {"import": "Import WAV", "play": "Pause" if eng.playing else "Play",
                  "vision": f"Vision: {MODE_NAME[self.vision]}",
                  "record": "Stop rec" if eng.recording else "Record", "reset": "Reset all"}
        for name, (bx0, by0, bx1, by1) in self.buttons.items():
            hot = (name == "record" and eng.recording)
            card(img, bx0, by0, bx1, by1, (220, 228, 250) if hot else (238, 240, 241),
                 WARN if hot else LINE, 2 if hot else 1)
            text(img, labels[name], ((bx0 + bx1) // 2, by0 + 25), 0.55, WARN if hot else INK, 1, center=True)
        px0, py, px1, _ = self.progress
        cv2.line(img, (px0, py), (px1, py), (210, 205, 200), 4, AA)
        frac = eng.pos / eng.length if eng.length else 0.0
        kx = int(px0 + frac * (px1 - px0))
        cv2.line(img, (px0, py), (kx, py), ACCENT, 4, AA)
        cv2.circle(img, (kx, py), 8, ACCENT, -1, AA)
        text(img, f"{fmt_t(eng.time_s)} / {fmt_t(eng.dur_s)}", (px1 + 14, py + 6), 0.5, INK)
        lvl = min(1.0, eng.level * 4)
        cv2.rectangle(img, (px1 + 14, py + 14), (px1 + 14 + int(70 * lvl), py + 18), ACCENT, -1)
