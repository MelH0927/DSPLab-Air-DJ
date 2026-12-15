"""Main loop: camera -> hand landmarks -> gestures -> parameters; audio runs in its own callback."""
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
from .ui import UI, stacked_view_size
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


BUILTIN_TYPES = ("AVCaptureDeviceTypeBuiltInWideAngleCamera",)
BUILTIN_NAMES = ("facetime", "built-in", "macbook")


def mac_cameras():
    """[(uniqueID, name, deviceType)] in OpenCV's index order, or [] if unknown.

    OpenCV's AVFoundation backend numbers the cameras by taking
    devicesWithMediaType(video) + devicesWithMediaType(muxed) sorted by uniqueID;
    this lists them the same way, so position i here = cv2.VideoCapture(i).
    """
    if sys.platform != "darwin":
        return []
    js = ('ObjC.import("AVFoundation"); var D = $.NSClassFromString("AVCaptureDevice");'
          'D.devicesWithMediaType("vide").js.concat(D.devicesWithMediaType("muxx").js)'
          '.map(function (d) { return [d.uniqueID.js, d.localizedName.js, d.deviceType.js]'
          '.join("\\t"); }).join("\\n")')
    try:
        r = subprocess.run(["osascript", "-l", "JavaScript", "-e", js],
                           capture_output=True, text=True, timeout=5)
        cams = [tuple(line.split("\t")) for line in r.stdout.splitlines() if line.count("\t") == 2]
    except Exception:
        return []
    return sorted(cams)


def builtin_camera():
    """(index, name) of the Mac's own camera, or None (not a Mac / not found)."""
    cams = mac_cameras()
    for i, (_, name, kind) in enumerate(cams):
        if kind in BUILTIN_TYPES or any(s in name.lower() for s in BUILTIN_NAMES):
            return i, name
    return None


def open_camera(index=None):
    """Use the given index; else the Mac's built-in camera if it shows a picture;
    else try 0..3 and take the first camera that shows a picture.

    On a Mac with an iPhone nearby, Continuity Camera also appears as a camera and
    can take index 0, so "first camera" alone would often pick the phone.
    """
    if index is not None:
        cap = _try_camera(index, seconds=3.0)
        print(f"[camera] using camera {index}" + ("" if cap else " (no picture yet)"))
        return cap or cv2.VideoCapture(index)
    if C.CAMERA_PREFER_BUILTIN:
        found = builtin_camera()
        if found:
            idx, name = found
            cap = _try_camera(idx, seconds=3.0)
            if cap is not None:
                print(f"[camera] using camera {idx} ({name})")
                return cap
            print(f"[camera] built-in camera {idx} ({name}) shows no picture, trying others")
    for idx in range(4):
        cap = _try_camera(idx)
        if cap is not None:
            print(f"[camera] using camera {idx}")
            return cap
        print(f"[camera] camera {idx}: no picture, skipping")
    print("[camera] no working camera found")
    return cv2.VideoCapture(0)


def screen_area():
    """Usable area of the main screen in points, (x, y_top, w, h), without the menu bar
    and Dock; None if it cannot be read (only implemented on macOS)."""
    if sys.platform != "darwin":
        return None
    js = ('ObjC.import("AppKit"); var s = $.NSScreen.mainScreen, f = s.frame, v = s.visibleFrame;'
          '[v.origin.x, f.size.height - v.origin.y - v.size.height, v.size.width, v.size.height]'
          '.join(" ")')
    try:
        r = subprocess.run(["osascript", "-l", "JavaScript", "-e", js],
                           capture_output=True, text=True, timeout=5)
        x, y, w, h = (int(float(v)) for v in r.stdout.split())
        return x, y, w, h
    except Exception:
        return None


def setup_stacked(dock):
    """Size the camera view so the stacked window fills half the screen; return its
    top-left position on screen (or None to leave the window where it opens)."""
    area = screen_area()
    if area:
        sx, sy, sw, sh = area
        win_w, win_h = sw // 2, sh - C.TITLE_BAR_H
    else:
        sx = sy = sw = 0
        win_w, win_h = C.STACK_FALLBACK
    C.CAM_VIEW_W, C.CAM_VIEW_H = stacked_view_size(win_w, win_h)
    print(f"[layout] stacked, {win_w} x {win_h} window, camera view "
          f"{C.CAM_VIEW_W} x {C.CAM_VIEW_H}" + ("" if area else " (screen size unknown)"))
    if not area or dock == "none":
        return None
    return (sx + sw - win_w if dock == "right" else sx), sy


def main(argv=None):
    ap = argparse.ArgumentParser(description="Air DJ - camera controlled audio effects")
    ap.add_argument("audio", nargs="?", help="audio file to load at start (WAV recommended)")
    ap.add_argument("--camera", type=int, default=C.CAMERA_INDEX,
                    help="camera index (default: the Mac's built-in camera)")
    ap.add_argument("--device", default=None, help="audio output device index or name")
    ap.add_argument("--layout", choices=("side", "stacked"), default=C.LAYOUT,
                    help="side: camera left, panel right; stacked: camera on top, panel "
                         "below, window = half the screen (default: %(default)s)")
    ap.add_argument("--dock", choices=("right", "left", "none"), default=C.DOCK,
                    help="stacked layout: which half of the screen (default: %(default)s)")
    ap.add_argument("--pitch", choices=("realtime", "offline"), default=C.PITCH_MODE,
                    help="realtime: streaming phase vocoder; offline: pre-rendered -4..+4 "
                         "versions (default: %(default)s; P switches while running)")
    args = ap.parse_args(argv)
    if args.device is not None:
        C.OUTPUT_DEVICE = int(args.device) if args.device.isdigit() else args.device
    win_pos = setup_stacked(args.dock) if args.layout == "stacked" else None

    params = Params()
    eng = AudioEngine(params, args.pitch)
    print(f"[pitch] {args.pitch}")
    ui = UI(params, args.layout)
    ctl = GestureController(params, ui.cell_of, C.CAM_VIEW_H)
    tracker = HandTracker(num_hands=2)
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

    def toggle_pitch_mode():
        mode = "offline" if eng.pitch_mode == "realtime" else "realtime"
        eng.set_pitch_mode(mode)
        print(f"[pitch] {mode}")
        ctl.events.append((time.monotonic(), f"Pitch: {mode}"))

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

    cap = open_camera(args.camera)
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    placed = win_pos is None
    t0 = time.monotonic()
    blank = np.full((C.CAM_VIEW_H, C.CAM_VIEW_W, 3), 40, np.uint8)

    try:
        while True:
            while not jobs.empty():
                load_async(jobs.get())
            ok, frame = cap.read()
            t = time.monotonic()
            if ok and frame is not None:
                view = fit_view(frame)
                hands = tracker.detect(view, (t - t0) * 1000.0)
                notice = busy["msg"]
            else:
                view, hands = blank, []
                notice = "No camera image - try: python main.py --camera 1"
                time.sleep(0.03)
            ctl.update(hands, t)
            img = ui.draw(view, hands, ctl, eng, notice)
            cv2.imshow(WIN, img)
            if not placed:               # after the first imshow, so the window has its size
                cv2.moveWindow(WIN, *win_pos)
                placed = True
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
            elif k == ord("p"):
                toggle_pitch_mode()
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
        tracker.close()
        audio_ok = eng.stop()
        cv2.destroyAllWindows()
        if not audio_ok:
            # the stuck CoreAudio thread would also hang PortAudio's exit handler
            sys.stdout.flush()
            os._exit(0)


if __name__ == "__main__":
    main()
