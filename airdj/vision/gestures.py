"""Gesture state machine: hand features -> parameter changes.

  * Knob (6 effects): hold the hand as if gripping a small can over an effect cell.
    After a short dwell the cell locks; turning the hand clockwise raises the value,
    counter-clockwise lowers it. The lock stays while the grip is held, even if the
    hand crosses other cells. Opening the hand releases it and keeps the value.
  * Pinch (thumb + index), anywhere: move towards/away from the camera for volume,
    up/down for pitch. No Volume/Pitch button is needed; with PINCH_AXIS_LOCK the first
    clear motion decides which one this pinch controls.
  * Snap (visual only): thumb-middle contact followed within a fraction of a second
    by the middle finger hitting the palm resets the effect under the palm.
  * Clap: two hands apart, then quickly together, resets everything.
"""
import math
from collections import deque

from .. import config as C


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class HandState:
    def __init__(self):
        self.mode = "idle"            # idle | knob | pinch
        self.last_seen = 0.0
        # knob
        self.dwell_cell, self.dwell = None, 0
        self.key = None
        self.release = 0
        self.prev_theta = 0.0
        self.offset2 = 0.0
        self.total = 0.0
        self.hist = deque(maxlen=C.SMOOTH_N)
        self.u0 = 0.0
        self.dz_sign = 0.0
        # pinch
        self.pinch_frames = 0
        self.w0 = self.ratio0 = self.y0 = 1.0
        self.vol0, self.semi0 = 0.0, 0
        self.axis = None
        self.vhist = deque(maxlen=C.SMOOTH_N)
        self.yhist = deque(maxlen=C.SMOOTH_N)
        self.vol_dz_sign = 0.0
        # snap
        self.ready_t = -1e9
        self.ready_cell = None
        # debug / trace
        self.ctrl_raw = 0.0
        self.ctrl = 0.0


class GestureController:
    def __init__(self, params, cell_of, view_h):
        self.p = params
        self.cell_of = cell_of       # (x, y) -> effect key or None
        self.view_h = view_h
        self.states = {}
        self.events = deque(maxlen=6)   # (t, text) for on-screen flashes
        self.last_snap = -1e9
        self.last_clap = -1e9
        self.clap_armed = False
        self.clap_apart_t = -1e9
        self.clap_scale = 1.0
        self.prev_pair = deque(maxlen=3)   # recent (d, midpoint) for the merge fallback
        self.trace = None                  # list of rows while logging
        self.hands = []

    # ------------------------------------------------------------ helpers
    def _locked_keys(self, exclude=None):
        return {s.key for lab, s in self.states.items()
                if s.mode == "knob" and lab != exclude}

    def _someone_pinching(self, exclude=None):
        return any(s.mode == "pinch" for lab, s in self.states.items() if lab != exclude)

    def _event(self, t, text):
        self.events.append((t, text))

    def mode_of(self, label):
        s = self.states.get(label)
        return s.mode if s else "idle"

    # ------------------------------------------------------------ main update
    def update(self, hands, t):
        self.hands = hands
        seen = set()
        for h in hands:
            st = self.states.setdefault(h.label, HandState())
            st.last_seen = t
            seen.add(h.label)
        # tracking lost: release the lock and keep the parameter (proposal 4.1.1)
        for lab, st in list(self.states.items()):
            if lab not in seen:
                if st.mode != "idle":
                    st.mode = "idle"
                    st.key = None
                if t - st.last_seen > 1.0:
                    del self.states[lab]

        clapped = self._clap(hands, t)
        for h in hands:
            self._hand(h, self.states[h.label], t, single=(len(hands) == 1), clapped=clapped)

    def _hand(self, h, st, t, single, clapped):
        cell = self.cell_of(h.center)
        if st.mode == "idle":
            # 1) pinch -> volume/pitch
            if (h.gap_ti < C.PINCH_ON and h.gap_ti <= h.gap_tm
                    and not self._someone_pinching(h.label)):
                st.pinch_frames += 1
                if st.pinch_frames >= C.PINCH_CONFIRM_FRAMES:
                    self._start_pinch(h, st)
                    return
            else:
                st.pinch_frames = 0
            # 2) snap -> reset the cell under the palm
            if single and not clapped:
                self._snap(h, st, t, cell)
            # 3) can grip held over a cell -> lock that knob
            if cell is not None and self._grip_ok(h, False) and cell not in self._locked_keys(h.label):
                if cell == st.dwell_cell:
                    st.dwell += 1
                else:
                    st.dwell_cell, st.dwell = cell, 1
                if st.dwell >= C.GRIP_DWELL_FRAMES:
                    self._start_knob(h, st, cell)
            else:
                st.dwell_cell, st.dwell = None, 0
        elif st.mode == "knob":
            if self._grip_ok(h, True):
                st.release = 0
                self._knob(h, st, t)
            else:
                st.release += 1
                if st.release >= C.GRIP_RELEASE_FRAMES:
                    st.mode, st.key = "idle", None
                    st.dwell_cell, st.dwell = None, 0
        elif st.mode == "pinch":
            if h.gap_ti > C.PINCH_OFF:
                st.mode = "idle"
                st.pinch_frames = 0
            else:
                self._pinch(h, st, t)

    # ------------------------------------------------------------ knob
    @staticmethod
    def _grip_ok(h, gripping):
        m = C.GRIP_RELEASE_MARGIN if gripping else 0.0
        return (C.GRIP_CURL_MIN - m <= h.curl <= C.GRIP_CURL_MAX + m
                and C.GRIP_GAP_MIN - m <= h.grip_gap <= C.GRIP_GAP_MAX + m)

    @staticmethod
    def _theta(h, offset2):
        a1, l1, a2, l2 = h.orientation()
        a2 = a2 - offset2                       # align vector 2 with vector 1
        return a1 + wrap(a2 - a1) * l2 / (l1 + l2 + 1e-9)

    def _start_knob(self, h, st, key):
        a1, _, a2, _ = h.orientation()
        st.mode, st.key = "knob", key
        st.offset2 = wrap(a2 - a1)
        st.prev_theta = self._theta(h, st.offset2)
        st.total = 0.0
        st.hist.clear()
        st.release = 0
        st.dz_sign = 0.0
        st.u0 = self.p.effects[key].to_norm()
        self.p.focus = key

    def _knob(self, h, st, t):
        th = self._theta(h, st.offset2)
        st.total += wrap(th - st.prev_theta)     # unwrap the +-180 deg jump
        st.prev_theta = th
        st.hist.append(math.degrees(st.total))
        ctrl = sum(st.hist) / len(st.hist)       # moving average of the last N frames
        st.ctrl_raw, st.ctrl = math.degrees(st.total), ctrl
        e = self.p.effects[st.key]
        self.p.focus = st.key
        if st.dz_sign == 0.0:
            if abs(ctrl) < C.KNOB_DEADZONE_DEG:
                self._log(t, st, e.key, e.value)
                return
            st.dz_sign = math.copysign(1.0, ctrl)
            e.active = True                      # the effect switches on once it is turned
        eff = ctrl - st.dz_sign * C.KNOB_DEADZONE_DEG
        u = st.u0 + eff / C.KNOB_FULL_RANGE_DEG
        if u > 1.0 or u < 0.0:                  # re-anchor so turning back responds at once
            u = min(1.0, max(0.0, u))
            st.u0 = u - eff / C.KNOB_FULL_RANGE_DEG
        e.value = e.from_norm(u)
        self._log(t, st, e.key, e.value)

    # ------------------------------------------------------------ pinch: volume / pitch
    def _start_pinch(self, h, st):
        st.mode = "pinch"
        st.w0 = h.palm_w
        st.ratio0 = h.palm_w / h.palm_len
        st.y0 = h.center[1]
        st.vol0, st.semi0 = self.p.volume_db, self.p.semitone
        st.axis = None if C.PINCH_AXIS_LOCK else "both"
        st.vhist.clear()
        st.yhist.clear()
        st.vol_dz_sign = 0.0

    def _pinch(self, h, st, t):
        st.vhist.append(h.palm_w / st.w0 - 1.0)
        st.yhist.append((st.y0 - h.center[1]) / self.view_h)   # up = positive
        rel = sum(st.vhist) / len(st.vhist)
        dy = sum(st.yhist) / len(st.yhist)
        side_turned = abs((h.palm_w / h.palm_len) / st.ratio0 - 1.0) > C.VOL_SIDE_TURN_TOL

        if st.axis is None:
            sv = abs(rel) / C.AXIS_LOCK_VOL_REL if not side_turned else 0.0
            sp = abs(dy) / C.AXIS_LOCK_PITCH_FRAC
            if max(sv, sp) >= 1.0:
                st.axis = "volume" if sv >= sp else "pitch"
        do_vol = st.axis in ("volume", "both")
        do_pitch = st.axis in ("pitch", "both")

        if do_vol and not side_turned:
            self.p.focus = "volume"
            if st.vol_dz_sign == 0.0 and abs(rel) >= C.VOL_DEADZONE_REL:
                st.vol_dz_sign = math.copysign(1.0, rel)
            if st.vol_dz_sign != 0.0:
                db = st.vol0 + C.VOL_DB_PER_REL * (rel - st.vol_dz_sign * C.VOL_DEADZONE_REL)
                self.p.volume_db = min(C.VOLUME_MAX_DB, max(C.VOLUME_MIN_DB, db))
        if do_pitch:
            self.p.focus = "pitch"
            cont = st.semi0 + dy / C.PITCH_FULL_FRAC * C.PITCH_SEMIS_PER_FULL
            if abs(cont - self.p.semitone) >= C.PITCH_HYST:
                self.p.semitone = int(min(C.PITCH_MAX, max(C.PITCH_MIN, round(cont))))
        st.ctrl_raw, st.ctrl = rel, dy
        self._log(t, st, st.axis or "pinch", self.p.volume_db if st.axis == "volume" else self.p.semitone)

    # ------------------------------------------------------------ snap (visual only)
    def _snap(self, h, st, t, cell):
        ready = h.gap_tm < C.SNAP_READY_GAP and h.gap_tm <= h.gap_ti + 0.05
        if ready:
            st.ready_t, st.ready_cell = t, cell
            return
        fired = (t - st.ready_t <= C.SNAP_WINDOW_S
                 and h.gap_tm > C.SNAP_FIRED_GAP
                 and h.middle_curl < C.SNAP_MIDDLE_CURL)
        if not fired:
            return
        st.ready_t = -1e9
        if (cell is None or cell != st.ready_cell
                or t - self.last_snap < C.SNAP_COOLDOWN_S
                or t - self.last_clap < C.CLAP_SUPPRESS_SNAP_S):
            return
        self.last_snap = t
        self.p.reset_one(cell)
        self.p.focus = cell
        self._event(t, f"Snap: reset {self.p.effects[cell].label}")

    # ------------------------------------------------------------ clap (two hands)
    def _fire_clap(self, t):
        self.clap_armed = False
        self.last_clap = t
        self.p.reset_all()
        for st in self.states.values():
            st.mode, st.key = "idle", None
        self._event(t, "Clap: reset all")
        return True

    def _clap(self, hands, t):
        if len(hands) >= 2:
            a, b = sorted(hands, key=lambda hh: -hh.palm_w)[:2]
            d = float(((a.center - b.center) ** 2).sum() ** 0.5)
            scale = 0.5 * (a.palm_w + b.palm_w)
            mid = 0.5 * (a.center + b.center)
            if d > C.CLAP_APART * scale:
                self.clap_armed = True
                self.clap_apart_t = t
                self.clap_scale = scale
            self.prev_pair.append((d, mid))
            if (self.clap_armed and d < C.CLAP_TOGETHER * self.clap_scale
                    and t - self.clap_apart_t <= C.CLAP_WINDOW_S):
                return self._fire_clap(t)
            return False
        # Two hands pressed together are often detected as one (or none) for a frame:
        # accept it if they were closing in fast and the survivor sits at the midpoint.
        if (C.CLAP_MERGE_FALLBACK and len(hands) == 1 and self.clap_armed
                and len(self.prev_pair) >= 2 and t - self.clap_apart_t <= C.CLAP_WINDOW_S):
            (d1, _), (d2, mid) = self.prev_pair[-2], self.prev_pair[-1]
            near_mid = float(((hands[0].center - mid) ** 2).sum() ** 0.5) < 1.2 * self.clap_scale
            if d2 < d1 and d2 < 1.6 * self.clap_scale and near_mid:
                self.prev_pair.clear()
                return self._fire_clap(t)
        if len(hands) < 2:
            self.prev_pair.clear()
        return False

    # ------------------------------------------------------------ logging
    def _log(self, t, st, what, value):
        if self.trace is not None:
            self.trace.append((round(t, 4), st.mode, what, round(st.ctrl_raw, 4),
                               round(st.ctrl, 4), round(float(value), 4)))
