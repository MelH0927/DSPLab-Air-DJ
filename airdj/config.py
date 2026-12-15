"""All tunable numbers in one place.

The gesture thresholds are starting points (proposal 4.1.2: "these thresholds are
the starting point of the first test round"). Press D in the app to see the live
values of every measured feature, then adjust here.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
CACHE_DIR = ROOT / ".cache"
RECORD_DIR = ROOT / "recordings"
MUSIC_DIR = ROOT / "music"     # your own songs (git-ignored); the file chooser opens here

# ---------------------------------------------------------------- audio
FS = 44100            # sample rate, mono processing
BLOCK = 512           # samples per audio block (~11.6 ms)
LOOP = True           # loop the track when it reaches the end
OUTPUT_DEVICE = None  # None = system default; or an index/name from `python -m sounddevice`
AUDIO_LATENCY = 0.06  # s of output buffering (raise to 0.1 if you hear crackles)

SPEED_MIN, SPEED_MAX = 0.75, 1.5
VOLUME_MIN_DB, VOLUME_MAX_DB = -24.0, 6.0    # above 0 dB the limiter keeps peaks below 1
VOLUME_RAMP_S = 0.020          # 20 ms gain ramp
LIMIT_THRESHOLD = 0.9          # limiter: block peaks are brought down to this
LIMIT_RELEASE_S = 0.15         # how fast the gain returns after a loud passage
PITCH_MIN, PITCH_MAX = -4, 4   # semitones
PITCH_XFADE = BLOCK            # crossfade length when switching pitch versions
PITCH_MODE = "realtime"        # "realtime": streaming phase vocoder (~47 ms delay);
                               # "offline": pre-rendered -4..+4 versions (P toggles in the app)

# Phase vocoder (both modes)
PV_NFFT = 2048
PV_HOP = 512
PITCH_WORKERS = 2              # offline mode: parallel processes for pre-rendering
PITCH_GLIDE = 0.35             # realtime: fraction of the way to the target per hop (tau ~27 ms)
PITCH_RELOCK_HOPS = 4          # realtime: hops of crossfade to the dry signal back at 0 st

REVERB_IR_S = 0.6
REVERB_EARLY = [(0.012, 0.70), (0.024, -0.55), (0.038, 0.45)]  # (time s, amplitude)
REVERB_LATE_START_S = 0.040
REVERB_RT60_S = 0.6
DELAY_SAMPLES = 11025          # 250 ms @ 44.1 kHz
DELAY_FEEDBACK = 0.35
DIST_CLIP = 0.45
LEVEL_REF = 0.5                # saturation / distortion output matched at this input amplitude
WAH_Q = 2.0
WAH_DRY, WAH_WET = 0.4, 1.4    # y = dry*x + wet*bandpass(x)
WAH_SUBBLOCK = 64              # coefficient update interval (samples)
WAH_SMOOTH_S = 0.03            # one-pole smoothing time of the centre frequency

# The six knobs. Grid order = (row, col) on screen, 2 columns x 3 rows.
#   key, label, min, max, default, unit, log-scaled
EFFECTS = [
    ("speed",      "Speed",      SPEED_MIN, SPEED_MAX, 1.0,   "x",  False),
    ("reverb",     "Reverb",     0.0,       0.60,      0.0,   "%",  False),
    ("delay",      "Delay",      0.0,       0.50,      0.0,   "%",  False),
    ("saturation", "Saturation", 1.0,       4.0,       1.0,   "x",  False),
    ("distortion", "Distortion", 1.0,       8.0,       1.0,   "x",  False),
    ("wah",        "Wah-wah",    350.0,     2500.0,    935.0, "Hz", True),
]
GRID_COLS, GRID_ROWS = 2, 3

# ---------------------------------------------------------------- camera / UI
CAMERA_INDEX = None    # None = auto (see CAMERA_PREFER_BUILTIN); or a number, as in --camera N
CAMERA_PREFER_BUILTIN = True   # auto: use the Mac's own camera, not an iPhone (Continuity Camera);
                               # False = first camera that shows a picture
CAMERA_W, CAMERA_H = 1280, 720
CAM_VIEW_W, CAM_VIEW_H = 880, 495   # camera area inside the window ("side" layout)
PANEL_W = 380
BAR_H = 90
MARGIN = 12

# Window layout. "side": camera left, panel right (proposal Fig. 2).
# "stacked": camera on top, panel below, transport bar at the bottom; the window is
# sized to half the screen and docked to one side (slides on the other half for a demo).
LAYOUT = "side"
DOCK = "right"                 # stacked layout: "right", "left" or "none" (don't move)
STACK_PANEL_H = 200            # height of the value panel under the camera
STACK_BAR_H = 104              # transport bar, two rows
TITLE_BAR_H = 28               # macOS window title bar, subtracted from the screen height
STACK_FALLBACK = (735, 808)    # window size if the screen size cannot be read

# ---------------------------------------------------------------- gestures
SMOOTH_N = 3            # moving-average length for control values (frames)

# Knob ("holding a small can") pose, measured on MediaPipe world landmarks.
#   curl  = |fingertip - wrist| / |finger MCP - wrist|, mean of 4 fingers
#           (flat hand ~1.9, holding a can ~1.3-1.6, fist ~1.0)
#   gap   = min(|thumb tip - index tip|, |thumb tip - middle tip|) / palm width
#           (pinch < 0.3, holding a can ~0.6-1.4)
GRIP_CURL_MIN, GRIP_CURL_MAX = 1.12, 1.68
GRIP_GAP_MIN, GRIP_GAP_MAX = 0.50, 1.80
GRIP_RELEASE_MARGIN = 0.12      # hysteresis: the range widens by this while gripping
GRIP_DWELL_FRAMES = 4           # pose held + palm in same cell this many frames before lock
GRIP_RELEASE_FRAMES = 3         # pose lost this many frames before unlock
KNOB_DEADZONE_DEG = 4.0
KNOB_FULL_RANGE_DEG = 60.0      # this much rotation sweeps the whole parameter range

# Pinch (thumb + index) -> volume / pitch, anywhere on screen
PINCH_ON, PINCH_OFF = 0.25, 0.35   # thumb-index gap / palm width (hysteresis)
PINCH_CONFIRM_FRAMES = 2
PINCH_AXIS_LOCK = True             # True: the first clear motion (depth or height) owns the pinch
VOL_DB_PER_REL = 12.0 / 0.30       # 30 % palm-width change -> 12 dB
VOL_DEADZONE_REL = 0.03
VOL_SIDE_TURN_TOL = 0.22           # palm width/length ratio change that freezes volume
PITCH_FULL_FRAC = 0.18             # 18 % of view height -> 4 semitones
PITCH_SEMIS_PER_FULL = 4.0
PITCH_HYST = 0.62                  # offline pitch: leave a semitone only when 0.62 st past it
PITCH_ZERO_DETENT = 0.15           # realtime pitch: |value| below this snaps to exactly 0
AXIS_LOCK_VOL_REL = 0.07           # ~3 dB of motion claims the volume axis
AXIS_LOCK_PITCH_FRAC = 0.05        # ~1 semitone of motion claims the pitch axis

# Snap (visual only) -> reset the effect under the palm (the cell where the snap was readied)
SNAP_READY_GAP = 0.35        # thumb tip touching middle tip: gap / palm width below this
SNAP_FIRED_GAP = 0.75        # after the snap the thumb and middle tip are this far apart
SNAP_MIDDLE_CURL = 1.15      # ...and the middle fingertip has hit the palm (curl below this)
SNAP_WINDOW_S = 0.25         # ready -> fired must happen within this time
SNAP_COOLDOWN_S = 0.8
SNAP_FROM_PINCH_S = 0.5      # a pinch released this soon that ends like a snap is a snap
                             # (the index often touches the thumb while readying); the
                             # volume/pitch that pinch changed is put back

# Clap (two hands) -> reset all. Distances are in hand sizes = max(palm width, palm length)
# in pixels: palm width alone collapses when the palms face each other, as in a clap.
CLAP_APART = 1.5             # hands first apart by > 1.5 hand sizes
CLAP_TOGETHER = 1.0          # then closer than 1 hand size
CLAP_WINDOW_S = 0.5          # from the last "apart" frame
CLAP_MERGE_FALLBACK = True   # at 15 fps the hands often vanish or merge into one detection
                             # in the contact frame: count it if the hand that remains
CLAP_MERGE_MID_FRAC = 0.3    # sits within this fraction of the last distance from the old midpoint
CLAP_SUPPRESS_SNAP_S = 0.6
