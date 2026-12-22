"""Main loop: camera -> hand tracking -> control -> parameters; audio runs in its own callback.

Two hand-tracking back ends, switchable at run time with V (or the Vision button):
  * mediapipe: MediaPipe Hand Landmarker (21 landmarks, two hands) + GestureController
  * opencv:    background subtraction + contour (one hand) + DwellControl
"""
import argparse
import csv
import os
import queue
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from . import config as C
from .audio.engine import AudioEngine
from .params import Params
from .ui import UI
from .vision.contour_control import ContourPipeline
from .vision.gestures import GestureController
from .vision.tracker import HandTracker

WIN = "Air DJ"


def pick_file():
    """Native file chooser in a separate process (keeps it away from the OpenCV event loop)."""
    try:
        if sys.platform == "darwin":
            start = C.MUSIC_DIR if C.MUSIC_DIR.is_dir() else C.ROOT / "assets"
            r = subprocess.run(
                ["osascript", "-e",
                 'POSIX path of (choose file with prompt "Choose an audio file" '
                 f'default location (POSIX file "{start}"))'],
                capture_output=True, text=True)
        else:
            code = ("import tkinter as tk; from tkinter import filedialog; r=tk.Tk(); r.withdraw();"
                    f"print(filedialog.askopenfilename(initialdir={str(C.MUSIC_DIR)!r},"
                    "filetypes=[('Audio','*.wav *.flac *.ogg *.mp3'),('All','*.*')]))")
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        path = r.stdout.strip()
        return path or None
    except Exception as e:
        print(f"[import] {e}")
        return None


def fit_view(frame):
    """Mirror, centre-crop to the view aspect ratio and resize."""
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    target = C.CAM_VIEW_W / C.CAM_VIEW_H
    if w / h > target:
        nw = int(h * target)
        x0 = (w - nw) // 2
        frame = frame[:, x0:x0 + nw]
    else:
        nh = int(w / target)
        y0 = (h - nh) // 2
        frame = frame[y0:y0 + nh]
    return cv2.resize(frame, (C.CAM_VIEW_W, C.CAM_VIEW_H))


def _try_camera(idx, seconds=1.5):
    """Open camera idx; return it if it delivers real (non-black) frames, else None."""
    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.CAMERA_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.CAMERA_H)
    t = time.monotonic()
    good = 0
    while time.monotonic() - t < seconds:
        ok, f = cap.read()
        if ok and f is not None and f.mean() > 5:   # black frames = phone / virtual camera asleep
            good += 1
            if good >= 3:
                return cap
    cap.release()
    return None


def open_camera(index=None):
    """Use the given index, or try 0..3 and take the first camera that shows a picture.

    On a Mac with an iPhone nearby, index 0 is often Continuity Camera, which may
    deliver only black frames; the built-in FaceTime camera then becomes index 1.
    """
    if index is not None:
        cap = _try_camera(index, seconds=3.0)
        print(f"[camera] using camera {index}" + ("" if cap else " (no picture yet)"))
        return cap or cv2.VideoCapture(index)
    for idx in range(4):
        cap = _try_camera(idx)
        if cap is not None:
            print(f"[camera] using camera {idx}")
            return cap
        print(f"[camera] camera {idx}: no picture, skipping")
    print("[camera] no working camera found")
    return cv2.VideoCapture(0)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Air DJ - camera controlled audio effects")
    ap.add_argument("audio", nargs="?", help="audio file to load at start (WAV recommended)")
    ap.add_argument("--camera", type=int, default=C.CAMERA_INDEX,
                    help="camera index (default: first camera that shows a picture)")
    ap.add_argument("--device", default=None, help="audio output device index or name")
    ap.add_argument("--vision", choices=("mediapipe", "opencv"), default="mediapipe",
                    help="hand tracking back end at start (switch with V while running)")
    args = ap.parse_args(argv)
    if args.device is not None:
        C.OUTPUT_DEVICE = int(args.device) if args.device.isdigit() else args.device

    params = Params()
    eng = AudioEngine(params)
    ui = UI(params)
    ctl = GestureController(params, ui.cell_of, C.CAM_VIEW_H)
    contour = ContourPipeline(params)
    vision = {"mode": args.vision, "tracker": None, "ms": 0.0}

    def mediapipe_tracker():
        """Created on first use, so the OpenCV mode also runs without mediapipe installed."""
        if vision["tracker"] is None:
            try:
                vision["tracker"] = HandTracker(num_hands=2)
            except Exception as e:
                print(f"[vision] MediaPipe unavailable: {e}")
                ctl.events.append((time.monotonic(), "MediaPipe unavailable (pip install mediapipe)"))
                return None
        return vision["tracker"]

    def set_vision(mode):
        if mode == "mediapipe" and mediapipe_tracker() is None:
            mode = "opencv"
        vision["mode"], vision["ms"] = mode, 0.0
        contour.control.release()
        ctl.update([], time.monotonic())
        name = "MediaPipe landmarks" if mode == "mediapipe" else "OpenCV contour"
        ctl.events.append((time.monotonic(), f"Vision: {name}"))
        print(f"[vision] {mode}")

    def save_screenshot(img):
        C.RECORD_DIR.mkdir(exist_ok=True)
        path = C.RECORD_DIR / f"screenshot_{vision['mode']}_{time.strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(str(path), img)
        print(f"[screenshot] saved {path}")
        ctl.events.append((time.monotonic(), f"Saved {path.name}"))

    set_vision(args.vision)
    eng.start()

    jobs = queue.Queue()
    busy = {"msg": ""}

    def load_async(path):
        def run():
            busy["msg"] = "Loading audio ..."
            try:
                eng.load(path)
            except Exception as e:
                print(f"[load] {e}")
                ctl.events.append((time.monotonic(), "Could not open that file"))
            busy["msg"] = ""
        threading.Thread(target=run, daemon=True).start()

    def import_async():
        def run():
            p = pick_file()
            if p:
                jobs.put(p)
        threading.Thread(target=run, daemon=True).start()

    start = args.audio or (str(C.ROOT / "assets" / "demo_loop.wav")
                           if (C.ROOT / "assets" / "demo_loop.wav").exists() else None)
    if start:
        load_async(start)

    def toggle_record():
        if not eng.recording:
            ctl.trace = []
            eng.toggle_record()
            ctl.events.append((time.monotonic(), "Recording ..."))
        else:
            base = eng.toggle_record()
            rows, ctl.trace = ctl.trace, None
            if base is not None:
                with open(f"{base}_gestures.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["t", "mode", "target", "ctrl_raw", "ctrl_smoothed", "value"])
                    w.writerows(rows or [])
                print(f"[record] saved {base}_dry.wav / _wet.wav / _gestures.csv")
                ctl.events.append((time.monotonic(), f"Saved {base.name}"))

    def toggle_features():
        """F: log every frame's hand features to recordings/airdj_<time>_features.csv."""
        if ctl.ftrace is None:
            ctl.ftrace = []
            ctl.events.append((time.monotonic(), "Logging hand features ..."))
            return
        rows, ctl.ftrace = ctl.ftrace, None
        C.RECORD_DIR.mkdir(exist_ok=True)
        path = C.RECORD_DIR / f"airdj_{time.strftime('%Y%m%d_%H%M%S')}_features.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(GestureController.FEATURE_COLS)
            w.writerows(rows)
        print(f"[features] saved {path} ({len(rows)} rows)")
        ctl.events.append((time.monotonic(), f"Saved {path.name}"))

    def on_mouse(event, x, y, flags, _):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        name, arg = ui.hit(x, y)
        if name == "import":
            import_async()
        elif name == "play":
            eng.toggle()
        elif name == "reset":
            params.reset_all()
            ctl.events.append((time.monotonic(), "Reset all"))
        elif name == "record":
            toggle_record()
        elif name == "seek":
            eng.seek(arg)
        elif name == "vision":
            set_vision("opencv" if vision["mode"] == "mediapipe" else "mediapipe")

    cap = open_camera(args.camera)
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    t0 = time.monotonic()
    blank = np.full((C.CAM_VIEW_H, C.CAM_VIEW_W, 3), 40, np.uint8)

    try:
        while True:
            while not jobs.empty():
                load_async(jobs.get())
            ok, frame = cap.read()
            t = time.monotonic()
            hands = []
            if ok and frame is not None:
                view = fit_view(frame)
                d0 = time.perf_counter()
                if vision["mode"] == "mediapipe":
                    hands = vision["tracker"].detect(view, (t - t0) * 1000.0)
                else:
                    contour.process(view, t)
                ms = (time.perf_counter() - d0) * 1000.0
                vision["ms"] = ms if not vision["ms"] else 0.9 * vision["ms"] + 0.1 * ms
                notice = busy["msg"] or (contour.status(t) if vision["mode"] == "opencv" else "")
            else:
                view = blank
                notice = "No camera image - try: python main.py --camera 1"
                time.sleep(0.03)
            ctl.update(hands, t)
            img = ui.draw(view, hands, ctl, eng, notice, vision["mode"], contour, vision["ms"])
            cv2.imshow(WIN, img)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord(" "):
                eng.toggle()
            elif k == ord("o"):
                import_async()
            elif k == ord("r"):
                params.reset_all()
                ctl.events.append((t, "Reset all"))
            elif k == ord("c"):
                toggle_record()
            elif k == ord("d"):
                ui.debug = not ui.debug
            elif k == ord("f"):
                toggle_features()
            elif k == ord("v"):
                set_vision("opencv" if vision["mode"] == "mediapipe" else "mediapipe")
            elif k == ord("b") and vision["mode"] == "opencv":
                contour.start_calibration(t)
            elif k == ord("s"):
                save_screenshot(img)
            elif k in (ord(","), ord(".")) and eng.length:
                step = (-5 if k == ord(",") else 5) * C.FS
                eng.seek((eng.pos + step) / eng.length)
            elif ord("1") <= k <= ord("6"):
                key = params.order[k - ord("1")]
                params.reset_one(key)
                ctl.events.append((t, f"Reset {params.effects[key].label}"))
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if eng.recording:
            toggle_record()
        if ctl.ftrace is not None:
            toggle_features()
        cap.release()
        if vision["tracker"] is not None:
            vision["tracker"].close()
        audio_ok = eng.stop()
        cv2.destroyAllWindows()
        if not audio_ok:
            # the stuck CoreAudio thread would also hang PortAudio's exit handler
            sys.stdout.flush()
            os._exit(0)


if __name__ == "__main__":
    main()
