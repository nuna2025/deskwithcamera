"""Hand-on-button ("dwell") buttons.

The user holds a hand on a projected button for a moment; the camera sees that the button area has
changed compared with the picture of the EMPTY buttons, and after BUTTON_HOLD seconds the button fires.

Rules that make it reliable
  * After every screen change the program waits (hands away!), then takes a picture of the empty
    buttons (the "baseline"). That is why the header says "Hands away: preparing buttons ...".
  * The detection zone is the INNER part of a button. The progress bar is drawn in the rim around it,
    so our own animation is never mistaken for a hand. The text on a button never changes: a changing
    value (e.g. the current color) is shown as a caption BELOW the button, outside of the zone.
  * A button fires once; then the hand must leave (and stay away BUTTON_RELEASE seconds) before any
    button works again.
  * A "witness" zone between the buttons detects changes of the whole picture (exposure, bumped
    camera): then the baseline is simply taken again and nobody is "pressed".
  * The mouse pointer counts as a hand too (BUTTON_MOUSE), so everything can be tested without camera.

Slots (top row of the content area):   (left) ................ [right2] [right]
  "left" is the ROUND button (HOME on every module screen, EXIT on the Home screen); "right" / "right2"
  are the small rectangular buttons, vertically centered on the round one.
A slot can also be a tuple (x, y, w, h) in fractions of the content area (used for the Home tiles).
"""
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pygame

from core import config
from core.opts import opt

CAPTURE_RELAX_AFTER = 1e9      # (off: the empty-button picture needs a really clear table - like before. Seconds after which only the buttons would have to be clear)


@dataclass
class ButtonSpec:
    name: str
    label: str                              # never changes while the module is on screen
    action: Callable                        # action(app)
    slot: object = "right"                  # "left" | "right" | "right2" | (x, y, w, h)
    hold: Optional[float] = None            # seconds (default: BUTTON_HOLD or BUTTON_HOLD_DANGER)
    danger: bool = False                    # red + longer hold (EXIT)
    enabled: Optional[Callable] = None      # enabled(app) -> bool   (disabled = dim, no reaction)
    caption: Optional[Callable] = None      # caption(app) -> str    drawn BELOW the button
    min_frac: Optional[float] = None        # fraction of the button zone that must change (default: BUTTON_PRESENT_FRAC); higher = needs a clearer hand
    alt_labels: tuple = ()                  # other labels shown at THIS place at other times (NEW / RESET): their letters are not counted either

    def hold_seconds(self):
        if self.hold is not None:
            return self.hold
        return opt("BUTTON_HOLD_DANGER") if self.danger else opt("BUTTON_HOLD")


# --- geometry ---------------------------------------------------------------------------
NAVY_SPOTS = ((0.20, 0.02), (0.30, 0.02), (0.40, 0.02), (0.60, 0.02), (0.70, 0.02), (0.80, 0.02))   # where the navy is measured: the thin strip above the button row
                                                                                                      # (no module draws there: a big painting / light below must not change the value)
ROW_Y = 0.035                           # top of the button row (fraction of the content height)


def row_center(h):
    """y of the middle of the button row = middle of the round button (also used for the counters)."""
    return round((ROW_Y + opt("CIRCLE_D") / 2) * h)


def slot_rect(slot, w, h):
    if isinstance(slot, tuple):
        x, y, sw, sh = slot
        return pygame.Rect(round(x * w), round(y * h), round(sw * w), round(sh * h))
    inset = round(0.06 * h)             # keeps the corner buttons clear of the rounded frame corners
    if slot == "left":                  # round button: a square rectangle, drawn as a circle
        d = round(opt("CIRCLE_D") * h)
        return pygame.Rect(inset, round(ROW_Y * h), d, d)
    bw, bh = round(opt("BUTTON_W") * w), round(opt("BUTTON_H") * h)
    gap = round(opt("BUTTON_GAP") * w)
    if slot == "right":
        x = w - inset - bw
    elif slot == "right2":
        x = w - inset - 2 * bw - gap
    else:
        raise ValueError(f"unknown button slot: {slot!r}")
    return pygame.Rect(x, row_center(h) - bh // 2, bw, bh)


def witness_rect(w, h):
    """Quiet strip in the middle of the button row: no button here, used to notice whole-picture changes."""
    d = round(opt("CIRCLE_D") * h)
    return pygame.Rect(round(0.45 * w), round(ROW_Y * h), round(0.10 * w), d)


def is_round(rect):
    return rect.w == rect.h


def fit_size(board, text, size, max_w, weight):
    """Largest font size (<= size) in which the text is at most max_w pixels wide."""
    size = int(size)
    while size > 8:
        if board.font(size, weight).size(text)[0] <= max_w:
            return size
        size -= 2
    return 8


def fit_font(board, text, size, max_w, weight=None):
    return board.font(fit_size(board, text, size, max_w, weight or opt("BUTTON_WEIGHT")), weight or opt("BUTTON_WEIGHT"))


class _State:
    def __init__(self):
        self.mode = "idle"          # idle | holding | wait (fired, waiting for the hand to leave)
        self.t = 0.0                # seconds held
        self.gap = 0.0              # seconds the hand has been missing while holding
        self.absent = 0.0           # seconds without a hand (for arming / release)
        self.armed = False          # False right after a screen change: the hand must leave first


class ButtonPanel:
    def __init__(self):
        self.specs = []
        self.states = {}
        self.rects = {}
        self.phase = "live"         # settle -> baseline -> live
        self._t = 0.0
        self._base = {}
        self._acc = {}
        self._acc_n = 0
        self._stuck = 0.0           # seconds a fired button has been waiting although it may be a stale baseline
        self._rebase = False
        self._dt = 0.0
        self._en_prev = {}          # enabled state of every button in the last frame
        self._resettle = {}         # button -> seconds left to wait after its look changed (dim <-> bright)
        self._frac = {}             # last changed fraction per zone (for the log line when a button fires)
        self._weak_t = {}           # seconds a zone differed a bit, but not enough (for the log line)
        self._global_t = 0.0        # seconds the WHOLE picture has been different (shadow of a body, exposure change)
        self._prev_cells = {}       # coarse picture of every zone in the last frame (to see movement)
        self._base_old = None       # the picture of the empty buttons from BEFORE the last 'new normal' (see _presence)
        self._base_old_t = 0.0      # seconds since that 'new normal'
        self._navy0 = None          # the navy of the empty table, measured before every module starts (gray value)
        self._navy_live = None      # the navy now (follows slow exposure changes inside the allowed range)
        self._navy_acc = []         # spot values collected while the module is about to start
        self._navy_min = self._navy_max = None
        self._faces = {}            # button -> mask of its navy face (without the letters)
        self.last_bgr = None        # colour picture of the same view (set by the app; ONLY used for the statistics)
        self.capture_wanted = False # a module asked for the picture of the empty buttons (taken at its next button set-up)
        self._real_specs = None     # while the picture is taken: the buttons that work afterwards
        self.capture_patience = 0.0 # seconds the picture of the empty buttons may take at most (0 = the normal BUTTON_CAPTURE_MAX); the app sets more after a calibration
        self._cap = None            # state of the picture-taking
        self._cap_msg = ""
        self._refs = {}             # button place (x, y, w, h in px) -> picture of the empty button zone
        self._ref_table = None      # navy of the table at the top while the pictures were taken (to follow exposure changes)
        self._ref_size = None
        self._mode = ""

    # --- setup ---------------------------------------------------------------------------
    def exposure_unstable(self, seconds=3.0):
        """True shortly after the camera picture jumped in brightness (0.45x .. 2.2x of the start): looks at cards are unreliable then."""
        return time.time() - getattr(self, "exposure_jump_t", -1e9) < seconds

    def global_change_recent(self, seconds=3.0):
        """True shortly after almost all buttons changed at once (the projector shows something else, the light or the exposure jumped)."""
        return time.time() - getattr(self, "global_change_t", -1e9) < seconds

    def request_capture(self):
        """A module asks for the picture of its empty buttons: it is taken at the next set_buttons (all buttons shown for a moment, the table clear)."""
        self.capture_wanted = bool(opt("BUTTON_CAPTURE_MODE"))

    def set_buttons(self, specs, capture_specs=None):
        try:                                                # (diagnosis: who sets new buttons)
            import sys
            f = sys._getframe(2)
            who = f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno} {f.f_code.co_name}"
        except Exception:
            who = "?"
        if self.phase == "capture" and self.capture_wanted:      # a detail of the screen changed during the picture-taking: only the real buttons are noted
            self._real_specs = list(specs)
            return
        if self.capture_wanted and capture_specs:
            self._real_specs = list(specs)
            self._cap = None
            self._install(capture_specs)
            self.phase = "capture"
            print(f"[buttons] picture of the empty buttons {[sp.name for sp in capture_specs]} (from {who}): the table must be clear")
            return
        self.capture_wanted = False
        self._real_specs = None
        self._install(specs)
        mode = "its picture from the start" if self._ref_ok() else (
            "then the empty-button picture is taken" if not self._navy_ok() else "")
        print(f"[buttons] new buttons {[sp.name for sp in specs]} (from {who}): working after "
              f"{(opt('BUTTON_SETTLE_NAVY') if (self._ref_ok() or self._navy_ok()) else opt('BUTTON_SETTLE')):.1f} s, {mode}")

    def _install(self, specs):
        self.specs = list(specs)
        self.states = {s.name: _State() for s in self.specs}
        self.phase, self._t = "settle", 0.0
        self._base, self._acc, self._acc_n = {}, {}, 0
        self._faces = {}
        self._stuck, self._rebase = 0.0, False
        self._en_prev, self._resettle = {}, {}
        self._looks = {}            # button -> {enabled?: picture of its empty zone}: both looks (dim / bright) are remembered
        self._base_old, self._base_old_t = None, 0.0

    # --- the picture of the empty buttons, taken once when a module starts ------------------------------------------
    @staticmethod
    def _key(rect):
        return (rect.x, rect.y, rect.w, rect.h)

    def _ref_ok(self):
        """True when every button on the screen has its picture from the start (buttons at the same place share it: AGAIN uses LEARN's)."""
        if not (opt("BUTTON_CAPTURE_MODE") and self._refs and self.specs and self.rects):
            return False
        return all(self._key(self.rects[s.name]) in self._refs for s in self.specs if s.name in self.rects)

    def _table_clear(self, gray, size, app, cap):
        """Is the table empty (no hand, no object), and everything still? Several independent checks. Returns (True, '') or (False, reason)."""
        import cv2
        small = cv2.resize(np.asarray(gray, np.float32), (48, 27), interpolation=cv2.INTER_AREA)
        hud = int(opt("HUD_FRAC") * 27) + 1
        region = np.zeros(small.shape, bool)
        region[hud:26, 2:46] = True
        region[:, 23:26] = False                                                    # (the centre line)
        sx, sy = 48.0 / size[0], 27.0 / size[1]
        for s in self.specs:                                                        # (the buttons themselves and drawn texts are no 'objects':
            r = self.rects.get(s.name)                                              #  buttons in the middle of the table - Home tiles - would count)
            if r is not None:
                region[max(int(r.top * sy) - 1, 0):int(r.bottom * sy) + 2, max(int(r.left * sx) - 1, 0):int(r.right * sx) + 2] = False
        mod0 = getattr(app, "module", None)
        for fx, fy, fw, fh in (mod0.capture_ignore(app) if mod0 is not None and hasattr(mod0, "capture_ignore") else []):
            region[max(int(fy * 27) - 1, 0):int((fy + fh) * 27) + 2, max(int(fx * 48) - 1, 0):int((fx + fw) * 48) + 2] = False
        m = float(np.median(small[region]))
        if m < 6.0:
            return False, "the camera picture is too dark"
        far = (np.abs(small - m) > max(30.0, 0.45 * m)) & region
        relax = bool(cap.get("relax"))                                             # (after a few seconds only the BUTTONS themselves must be clear)
        if int(far.sum()) >= 4 and not relax:
            ys, xs = np.nonzero(far)
            where = ", ".join(f"({100 * (x + 0.5) / 48:.0f}%,{100 * (y + 0.5) / 27:.0f}%: {small[y, x] - m:+.0f})" for y, x in list(zip(ys, xs))[:6])
            return False, (f"{int(far.sum())} places of the table differ from the rest (a hand or an object?) - at x%,y%: gray vs table {m:.0f}: {where}")
        prev = cap.get("prev")
        cap["prev"] = small
        if prev is not None and float(np.abs(small - prev)[region].mean()) > 2.0:
            return False, "something moves"
        mod = getattr(app, "module", None)
        if not relax and mod is not None and (getattr(mod, "_hand", False) or getattr(mod, "cards", None) or getattr(mod, "hands", None)):
            return False, "the module sees a hand or cards"
        meds = {}
        for s in self.specs:
            r = self.rects.get(s.name)
            if r is None:
                continue
            z = self._zone(r, np.asarray(gray, np.float32), size)
            face = self._face_mask(s, r, z.shape, app, size)
            if int(face.sum()) < 20:
                continue
            ek = 9 if is_round(r) else 5                                          # (a round button: its bright ring lies right at the face - the camera is a little off)
            inner = cv2.erode(face.astype(np.uint8), np.ones((ek, ek), np.uint8)).astype(bool)     # (not the glow of the letters / the rim)
            if int(inner.sum()) < 20:
                inner = face
            p20, p50, p80 = np.percentile(z[inner], (20, 50, 80))
            p90 = float(np.percentile(z[inner], 90))
            spread_max = max(25.0, 0.3 * m)
            p90_max = m * 2.5 + 20                                                  # (the rim of a round button glows into its zone: not an object)
            if p80 - p20 > spread_max or p90 > p90_max:
                self._save_capture_fail(s, r, gray, size, z, face)
                return False, (f"something on the {s.label} button (face gray 20/50/80/90 % = {p20:.0f}/{p50:.0f}/{p80:.0f}/{p90:.0f}, "
                               f"allowed spread {spread_max:.0f} and top {p90_max:.0f}, table {m:.0f})")
            meds[s.label] = float(np.median(z[face]))
        if len(meds) >= 2:                                      # a hand lying still on ONE button is only a little brighter: the buttons must look alike
            lo, hi = min(meds, key=meds.get), max(meds, key=meds.get)
            if meds[hi] - meds[lo] > max(18.0, 0.2 * m):
                return False, (f"the {hi} button ({meds[hi]:.0f} gray) looks different from the {lo} button ({meds[lo]:.0f}): "
                               "something on it?")
        return True, ""

    def _save_capture_fail(self, spec, rect, gray, size, z, face):
        """Once per button and capture: a picture of WHAT the camera sees on a button that 'has something on it' (whole picture with the button
        framed | its zone enlarged | the part used for the check)."""
        done = getattr(self, "_fail_saved", set())
        key = (spec.name, id(self._cap))
        if key in done:
            return
        try:
            import cv2
            self._fail_saved = done | {key}
            g = np.clip(np.asarray(gray, np.float32), 0, 255).astype(np.uint8)
            gh, gw = g.shape[:2]
            whole = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            sx, sy = gw / size[0], gh / size[1]
            cv2.rectangle(whole, (int(rect.left * sx), int(rect.top * sy)), (int(rect.right * sx), int(rect.bottom * sy)), (0, 255, 255), 1)
            whole = cv2.resize(whole, (640, int(640 * gh / gw)), interpolation=cv2.INTER_AREA)
            zz = cv2.cvtColor(np.clip(z, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            ff = cv2.cvtColor((face.astype(np.uint8) * 255), cv2.COLOR_GRAY2BGR)
            h0 = whole.shape[0]
            zz = cv2.resize(zz, (int(zz.shape[1] * h0 / zz.shape[0]), h0), interpolation=cv2.INTER_NEAREST)
            ff = cv2.resize(ff, (zz.shape[1], h0), interpolation=cv2.INTER_NEAREST)
            os.makedirs(os.path.join("data", "debug"), exist_ok=True)
            path = os.path.join("data", "debug", f"capture_fail_{spec.name}.png")
            cv2.imwrite(path, np.hstack([whole, zz, ff]))
            print(f"[buttons] saved {path} (whole picture with the button framed | the button zone | the face used)")
        except Exception as e:
            print(f"[buttons] capture picture not saved: {e}")

    def _capture_step(self, dt, app, size, gray):
        cap = self._cap
        if cap is None:
            cap = self._cap = {"t": 0.0, "all": 0.0, "frames": [], "prev": None, "tries": 0, "last_log": -9.0}
            self._refs = {}                                       # a new picture is being taken: the old ones are not valid any more (camera / calibration may have changed)
        cap["all"] += dt
        self._cap_msg = opt("BUTTON_CAPTURE_TEXT")
        if cap["all"] > max(opt("BUTTON_CAPTURE_MAX"), self.capture_patience) or (gray is None and cap["all"] > 3.0):
            print(f"[buttons] the picture of the empty buttons could not be taken in {cap['all']:.0f} s "
                  f"({'no camera picture' if gray is None else cap.get('why', '?')}): the old way is used")
            self._stats({"capture": "failed", "seconds": round(cap["all"], 1), "why": cap.get("why", "no camera picture")})
            self._capture_done(None)
            return
        if gray is None:
            return
        cap["t"] += dt
        if cap["t"] < opt("BUTTON_CAPTURE_SETTLE"):
            return
        if cap["all"] > CAPTURE_RELAX_AFTER and not cap.get("relax"):
            cap["relax"] = True
            print(f"[buttons] still not clear after {CAPTURE_RELAX_AFTER:.0f} s ({cap.get('why', '?')}): from now on only the buttons themselves "
                  "have to be clear (the old way - every button reacting at once - is worse than measuring them next to something on the table)")
        ok, why = self._table_clear(gray, size, app, cap)
        if not ok:
            cap["frames"], cap["why"] = [], why
            cap["t"] = opt("BUTTON_CAPTURE_SETTLE") - 0.3                   # (a short pause after the table has been cleared)
            if cap["all"] - cap["last_log"] > 3.0:
                cap["last_log"] = cap["all"]
                cap["tries"] += 1
                print(f"[buttons] picture of the empty buttons: not yet - {why}")
            return
        cap["frames"].append(np.asarray(gray, np.float32).copy())
        if len(cap["frames"]) >= int(opt("BUTTON_CAPTURE_FRAMES")):
            med = np.median(np.array(cap["frames"]), axis=0).astype(np.float32)
            self._capture_done(med, size, app, cap)

    def _capture_done(self, med, size=None, app=None, cap=None):
        real = self._real_specs or []
        if med is None:
            self._refs = {}                                       # failed: the OLD pictures (taken before a camera move / calibration) must not stay in use
        if med is not None:
            self._refs = {}
            table = self._spot_values(med)
            self._ref_table = float(np.median(table))
            self._ref_size = tuple(size)
            parts = []
            for s in self.specs:                                  # (the buttons that were shown: HOME, LEARN, RESET)
                r = self.rects.get(s.name)
                if r is None:
                    continue
                z = self._zone(r, med, size)
                self._refs[self._key(r)] = z
                face = self._face_mask(s, r, z.shape, app, size)
                spots = self._face_spots(z, face)
                parts.append(f"{s.name} {np.mean(spots):.0f} ({min(spots):.0f}-{max(spots):.0f})")
                self._stats({"capture": s.name, "spots": [round(float(v), 1) for v in spots], "mean": round(float(np.mean(spots)), 1),
                             "std": round(float(np.std(spots)), 1), "table_top": [round(float(v), 1) for v in table],
                             "tries": cap["tries"] if cap else 0, "seconds": round(cap["all"], 1) if cap else None,
                             "face_bgr": self._face_bgr(r, face, size)})
            print(f"[buttons] picture of the empty buttons taken in {cap['all']:.1f} s (6 places per button, mean and range): "
                  + ", ".join(parts) + f"; table at the top {self._ref_table:.0f}")
        self.capture_wanted = False
        self._cap = None
        self._cap_msg = ""
        self._install(real)
        self._real_specs = None

    @staticmethod
    def _face_spots(z, face):
        """Median gray of the button's navy face in six places (3 x 2 blocks of the zone)."""
        h, w = z.shape
        out = []
        for i in range(2):
            for j in range(3):
                y0, y1, x0, x1 = i * h // 2, (i + 1) * h // 2, j * w // 3, (j + 1) * w // 3
                f = face[y0:y1, x0:x1]
                out.append(float(np.median(z[y0:y1, x0:x1][f])) if int(f.sum()) >= 5 else float(np.median(z[face])))
        return out

    def _face_bgr(self, rect, face, size):
        try:
            zb = self._zone_bgr(rect, self.last_bgr, size, face.shape)
            return None if zb is None else [int(v) for v in np.median(zb[face].reshape(-1, 3), axis=0)]
        except Exception:
            return None

    def _presence_ref(self, gray, size, app, pres):
        """A hand is on a button when at least half of its navy face is clearly BRIGHTER than in the picture of the empty button taken at the start
        (the letters themselves do not count: they are cut out with the button's own label, so AGAIN can use LEARN's picture). The picture is
        never replaced; exposure changes are followed with the navy of the table at the top."""
        vals = self._spot_values(gray)
        g_raw = float(np.median(vals) / max(self._ref_table, 1.0))
        g = float(np.clip(g_raw, 0.6, 1.6))
        self._global_t = 0.0
        self._mode = "ref"
        if not 0.45 <= g_raw <= 2.2:                                   # the camera's exposure jumped (a big bright picture on the table): no reliable look
            now = time.time()
            self.exposure_jump_t = now
            if now - getattr(self, "_exp_log", 0.0) > 5.0:
                self._exp_log = now
                print(f"[buttons] the camera picture became {g_raw:.2f} x as bright as at the start (exposure jumped): buttons paused until it is back")
            return
        for s in self.specs:
            r = self.rects[s.name]
            ref = self._refs.get(self._key(r))
            z = self._zone(r, gray, size)
            if ref is None or ref.shape != z.shape:
                continue
            face = self._face_mask(s, r, z.shape, app, size)
            dif = z - ref * g
            thr_d = opt("BUTTON_DIFF_THR")
            lit = (dif > thr_d) if opt("BUTTON_ONLY_BRIGHTER") else (np.abs(dif) > thr_d)     # a hand can be brighter OR darker than the empty button
            lim = lit
            frac = float(lit[face].mean()) if int(face.sum()) >= 20 else 0.0
            self._frac[s.name] = frac
            self._parts = {**getattr(self, "_parts", {}), s.name: (frac, None)}
            self._cur_z = {**getattr(self, "_cur_z", {}), s.name: z}
            self._cur_zb = {**getattr(self, "_cur_zb", {}), s.name: self._zone_bgr(r, self.last_bgr, size, z.shape)}
            self._navy_face = {**getattr(self, "_navy_face", {}), s.name: (face, lim, float(z[face].mean()) if face.any() else 0.0)}
            self._ref_info = {**getattr(self, "_ref_info", {}), s.name: (ref, g)}
            if self._resettle.get(s.name, 0) > 0:
                self._resettle[s.name] -= self._dt
                continue
            d = dif[face] if face.any() else np.zeros(1)
            if abs(float(np.median(d))) > 8 or frac > 0.2:                                     # something lies on the button: how much brighter is it than the empty picture?
                self._diag_t = {**getattr(self, "_diag_t", {}), s.name: getattr(self, "_diag_t", {}).get(s.name, 0.0) + self._dt}
                if self._diag_t[s.name] >= 1.0:
                    self._diag_t[s.name] = -1.0
                    q = np.percentile(d, (20, 50, 80))
                    print(f"[buttons] {s.name}: something on the button - brighter than the empty picture by (20/50/80 % of the face) "
                          f"{q[0]:+.0f}/{q[1]:+.0f}/{q[2]:+.0f}, counts beyond +-{opt('BUTTON_DIFF_THR'):.0f} -> {frac:.0%} of the face "
                          f"(needs {self._thr(s.name):.0%}); exposure factor {g:.2f}")
            else:
                self._diag_t = {**getattr(self, "_diag_t", {}), s.name: 0.0}
            if opt("BUTTON_ADAPT_FRAC") < frac <= self._thr(s.name):
                self._weak_t[s.name] = self._weak_t.get(s.name, 0.0) + self._dt
                if self._weak_t[s.name] >= 2.0:
                    self._weak_t[s.name] = 0.0
                    print(f"[buttons] {s.name}: only {frac:.0%} of the button is covered (needs {self._thr(s.name):.0%}): hand only partly on the button?")
            else:
                self._weak_t[s.name] = 0.0
            moving = self._moving(s.name, z)
            if moving:
                self._last_move = {**getattr(self, "_last_move", {}), s.name: time.time()}
            if frac > self._thr(s.name) and not moving:
                pres[s.name] = True
        if len(self.specs) >= 3 and sum(1 for s in self.specs if self._frac.get(s.name, 0.0) > 0.8) >= max(3, int(0.75 * len(self.specs))):
            now = time.time()                                          # (one hand cannot cover almost ALL buttons: light / exposure changed)
            self.global_change_t = now                                 # (modules: the whole projection / the light changed - no photo, no hand)
            if now - getattr(self, "_all_log", 0.0) > 5.0:
                self._all_log = now
                print("[buttons] almost all buttons changed at once (light or exposure, not a hand): no press now")
            for k in list(pres):
                pres[k] = False

    # --- camera zones -----------------------------------------------------------------------
    @staticmethod
    def _covered(base, cur):
        """How much of the button is covered by a hand now? 0 = nothing, 1 = all of it. None = no usable picture of the empty button.
        Two signs, the larger one counts:
          1. BACKGROUND lit up: the dark part of the empty button (between the letters, not next to them) becomes clearly brighter. A hand
             over the button is lit by the projector, and the projector even draws the button's text on the hand - so the text alone is
             NOT a safe sign. Dark values hardly move with exposure / flicker, a hand moves them a lot.
          2. TEXT gone: the letters are no longer found (a shadow, a dark glove). Brightness, contrast and a 1-2 px shift do not matter."""
        try:
            import cv2
        except ImportError:
            return None
        h, w = base.shape
        b = base.astype(np.float32)
        lo, hi = float(np.percentile(b, 10)), float(np.percentile(b, 90))
        res = 0.0
        ok = False
        lit_frac, tx_val = None, None
        if hi - lo >= opt("BUTTON_TEXT_MIN_STD"):
            bright = (b > lo + 0.35 * (hi - lo)).astype(np.uint8)          # the letters / frame
            near = cv2.dilate(bright, np.ones((5, 5), np.uint8))           # ... and their surroundings (edge jitter lives there)
            dark = near == 0
            if int(dark.sum()) >= 0.15 * h * w:
                lit = (cur.astype(np.float32) - b) > opt("BUTTON_HAND_STEP")
                res = float(lit[dark].mean())
                lit_frac = res
                ok = True
        m = max(2, int(round(0.12 * min(h, w))))
        if h > 2 * m + 3 and w > 2 * m + 3:
            t = cv2.GaussianBlur(b, (0, 0), 0.8)[m:h - m, m:w - m]
            if float(t.std()) >= opt("BUTTON_TEXT_MIN_STD"):
                z = cv2.GaussianBlur(cur.astype(np.float32), (0, 0), 0.8)
                match = float(cv2.matchTemplate(z, np.ascontiguousarray(t), cv2.TM_CCOEFF_NORMED).max())
                tx = 1.0 if not np.isfinite(match) else float(np.clip(1.0 - max(match, 0.0) ** 2, 0.0, 1.0))
                tx_val = tx
                if res < 0.1:                       # the background did not light up: a shadow / dark glove -> the text decides
                    res = max(res, tx)              # (a lit hand: the lit part decides - the text shown ON the hand says little)
                ok = True
        ButtonPanel._parts_last = (lit_frac, tx_val)
        return res if ok else None

    def _thr(self, name):
        """How much must be different for a hand: the button's own value, or the general one (text mode: BUTTON_COVER_FRAC =
        the part of the text that must be covered; else BUTTON_PRESENT_FRAC = the part of the zone whose brightness changed)."""
        for sp in self.specs:
            if sp.name == name and sp.min_frac is not None:
                return sp.min_frac
        return opt("BUTTON_COVER_FRAC") if opt("BUTTON_TEXT_MODE") else opt("BUTTON_PRESENT_FRAC")

    def _zone(self, rect, gray, size):
        w, h = size
        gh, gw = gray.shape
        k = opt("BUTTON_ZONE_SHRINK")
        r = rect.inflate(-2 * k * rect.w, -2 * k * rect.h)
        x0, y0 = int(r.left * gw / w), int(r.top * gh / h)
        x1, y1 = max(int(r.right * gw / w), x0 + 1), max(int(r.bottom * gh / h), y0 + 1)
        return gray[y0:y1, x0:x1].astype(np.float32)

    def _halo_report(self, gray, size, app):
        """One line per button (only a measurement, changes nothing): how bright is the navy of the EMPTY button next to its letters / rim,
        how bright further away from them, and how bright is the navy of the table at the top?"""
        try:
            import cv2
            table = self._spot_values(np.asarray(gray, np.float32))
            for s in self.specs:
                b = self._base.get(s.name)
                if b is None:
                    continue
                face = self._face_mask(s, self.rects[s.name], b.shape, app, size)
                k = max(3, int(0.15 * b.shape[0])) | 1
                far = cv2.erode(face.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
                near = face & ~far
                if int(far.sum()) < 10 or int(near.sum()) < 10:
                    continue
                print(f"[buttons] {s.name} (empty): navy of the button NEXT to the letters {float(np.median(b[near])):.0f}, "
                      f"FAR from them {float(np.median(b[far])):.0f}, letters/rim themselves {float(np.percentile(b[~face], 90)):.0f}; "
                      f"navy of the table at the top {min(table):.0f}-{max(table):.0f}")
        except Exception as e:
            print(f"[buttons] (halo measurement not possible: {e})")

    def _zone_bgr(self, rect, bgr, size, zshape):
        """The same zone as _zone(), but from the colour picture (None if there is none or it does not fit)."""
        if bgr is None:
            return None
        w, h = size
        gh, gw = bgr.shape[:2]
        k = opt("BUTTON_ZONE_SHRINK")
        r = rect.inflate(-2 * k * rect.w, -2 * k * rect.h)
        x0, y0 = int(r.left * gw / w), int(r.top * gh / h)
        x1, y1 = max(int(r.right * gw / w), x0 + 1), max(int(r.bottom * gh / h), y0 + 1)
        zb = bgr[y0:y1, x0:x1]
        return zb if zb.shape[:2] == tuple(zshape) else None

    def _press_colour(self, name):
        """Colour of what lies on the button (the bright part of its face) and of the empty navy table, for the statistics. Never used to decide."""
        out = {}
        try:
            import cv2
            zb, nf = getattr(self, "_cur_zb", {}).get(name), getattr(self, "_navy_face", {}).get(name)
            z = self._cur_z.get(name)
            if zb is not None and nf is not None and z is not None:
                face, thr, _ = nf
                m = (thr if getattr(thr, "dtype", None) == bool else (z > thr)) & face
                if int(m.sum()) >= 20:
                    bgr = np.median(zb[m].reshape(-1, 3), axis=0)
                    hsv = cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2HSV)[0, 0]
                    out.update({"object_bgr": [int(x) for x in bgr], "object_hue": int(hsv[0]), "object_sat": int(hsv[1]), "object_val": int(hsv[2]),
                                "object_pixels": int(m.sum())})
            if self.last_bgr is not None:
                gh, gw = self.last_bgr.shape[:2]
                px, py = max(3, int(0.02 * gw)), max(3, int(0.02 * gh))
                cols = []
                for fx, fy in NAVY_SPOTS:
                    cx, cy = int(fx * gw), int(fy * gh)
                    cols.append(np.median(self.last_bgr[max(cy - py, 0):cy + py + 1, max(cx - px, 0):cx + px + 1].reshape(-1, 3), axis=0))
                out["table_bgr"] = [int(x) for x in np.median(np.array(cols), axis=0)]
        except Exception:
            pass
        return out

    def _all_rects(self, size):
        rects = dict(self.rects)
        rects["_witness"] = self._free_witness(size)
        return rects

    def _free_witness(self, size):
        """The quiet strip sits in the middle of the row; if a button is there (e.g. NEW), it moves to a free gap."""
        w, h = size
        base = witness_rect(w, h)
        taken = [r.inflate(round(0.02 * w), 0) for r in self.rects.values()]
        if not any(base.colliderect(t) for t in taken):
            return base
        for cx in (0.30, 0.26, 0.34, 0.22, 0.70, 0.74):
            r = base.copy()
            r.centerx = round(cx * w)
            if not any(r.colliderect(t) for t in taken):
                return r
        return base

    @staticmethod
    def _cells(z):
        """Zone reduced to about 8 x 4 block averages (camera noise averages out, real movement stays)."""
        h, w = z.shape
        ch, cw = max(h // 4, 1), max(w // 8, 1)
        return z[:h // ch * ch, :w // cw * cw].reshape(h // ch, ch, w // cw, cw).mean(axis=(1, 3))

    def _moving(self, name, z):
        """True while the picture in this zone changes from frame to frame (an arm passing by, not a hand held still)."""
        c = self._cells(z)
        prev = self._prev_cells.get(name)
        self._prev_cells[name] = c
        return prev is not None and prev.shape == c.shape and float(np.abs(c - prev).mean()) > opt("BUTTON_MOTION_THR")

    def _frac_changed(self, name, cur):
        base = self._base.get(name)
        if base is None or base.shape != cur.shape:
            return None
        if name != "_witness" and opt("BUTTON_TEXT_MODE"):
            c = self._covered(base, cur)
            if c is not None:
                self._parts = {**getattr(self, "_parts", {}), name: getattr(ButtonPanel, "_parts_last", (None, None))}
                self._cur_z = {**getattr(self, "_cur_z", {}), name: cur}
                return c
            # (no usable picture on this button: the old brightness rule, scaled so that its 28 % counts like 50 % of the text)
            d0 = cur - base
            d0 = d0 if opt("BUTTON_ONLY_BRIGHTER") else np.abs(d0)
            return min(1.0, float((d0 > opt("BUTTON_DIFF_THR")).mean()) * opt("BUTTON_COVER_FRAC") / opt("BUTTON_PRESENT_FRAC"))
        d = cur - base                                    # a hand lit by the projector is BRIGHTER than the dark button;
        if not opt("BUTTON_ONLY_BRIGHTER"):               # a shadow (or the arm's shade) is only darker -> ignore it
            d = np.abs(d)
        return float((d > opt("BUTTON_DIFF_THR")).mean())

    # --- one step --------------------------------------------------------------------------------
    def update(self, dt, app, size, board_gray=None, mouse=None):
        """Call once per frame. size = content area (w, h). board_gray = gray top-down view or None.
        mouse = pointer position inside the content area or None. Runs the actions of fired buttons."""
        w, h = size
        self.rects = {s.name: slot_rect(s.slot, w, h) for s in self.specs}
        if not self.specs:
            return
        self._t += dt
        self._dt = dt
        if self.phase == "capture":                         # all buttons shown bright; the picture of the empty buttons is taken (table clear)
            self._capture_step(dt, app, size, board_gray)
            return

        if self.phase == "settle":
            if self._ref_ok() or self._navy_ok():
                if self._t >= opt("BUTTON_SETTLE_NAVY"):
                    self.phase, self._t = "live", 0.0
            elif self._t >= opt("BUTTON_SETTLE"):
                self.phase, self._t = ("baseline" if board_gray is not None else "live"), 0.0
            return
        if self.phase == "baseline":
            if board_gray is None:
                self.phase = "live"
                return
            for name, r in self._all_rects(size).items():
                z = self._zone(r, board_gray, size)
                self._acc[name] = self._acc.get(name, 0) + z
            self._acc_n += 1
            if self._t >= opt("BUTTON_BASELINE_SECONDS") and self._acc_n >= 3:
                self._base = {n: a / self._acc_n for n, a in self._acc.items()}
                self.phase = "live"
                self._base_time = {n: time.time() for n in self._base}
                self._halo_report(board_gray, size, app)
                print("[buttons] empty-button picture taken (gray mean / contrast): "
                      + ", ".join(f"{n} {float(b.mean()):.0f}/{float(b.std()):.0f}" for n, b in self._base.items() if n != "_witness"))
            return

        presence = self._presence(board_gray, mouse, size, app)
        fired = []
        for s in self.specs:
            st, here = self.states[s.name], presence[s.name]
            if st.mode == "idle" and not st.armed:
                st.absent = 0.0 if here else st.absent + dt
                st.armed = st.absent >= opt("BUTTON_RELEASE")
            elif st.mode == "idle":
                if here:
                    st.mode, st.t, st.gap = "holding", 0.0, 0.0
                    print(f"[buttons] {s.name}: hold started (changed fraction {self._frac.get(s.name, 0):.2f})" + self._why(s.name))
            elif st.mode == "holding":
                if here:
                    st.gap = 0.0
                    st.t += dt
                    if st.t >= s.hold_seconds() + opt("BUTTON_FIRE_DELAY"):
                        st.mode, st.absent = "wait", 0.0
                        fired.append(s)
                else:
                    st.gap += dt
                    if st.gap > opt("BUTTON_GAP_TOLERANCE"):
                        print(f"[buttons] {s.name}: hold stopped after {st.t:.1f} s (hand gone)")
                        st.mode, st.t = "idle", 0.0
            elif st.mode == "wait":
                st.absent = 0.0 if here else st.absent + dt
                if st.absent >= opt("BUTTON_RELEASE"):
                    st.mode, st.t, st.armed = "idle", 0.0, True
        for s in self.specs:                                    # a line every 0.5 s while a hand holds / must leave: how much is covered, how long
            st = self.states[s.name]
            if st.mode in ("holding", "wait"):
                self._curve_t = getattr(self, "_curve_t", {})
                self._curve_t[s.name] = self._curve_t.get(s.name, 0.0) + dt
                if self._curve_t[s.name] >= 0.5:
                    self._curve_t[s.name] = 0.0
                    print(f"[buttons] {s.name}: {st.mode}, held {st.t:.1f} s, covered {self._frac.get(s.name, 0):.2f} (counts above {self._thr(s.name):.2f}), "
                          f"hand {'on' if presence.get(s.name) else 'NOT seen'}")
            elif getattr(self, "_curve_t", {}).get(s.name):
                self._curve_t[s.name] = 0.0
        # a button that waits for the hand to leave for too long: the picture of the empty buttons is stale
        # (e.g. the camera exposure changed) -> take a new one instead of nagging the user forever
        if any(st.mode == "wait" for st in self.states.values()):
            self._stuck += dt
            if self._stuck >= opt("BUTTON_STUCK_SECONDS"):
                self._rebase, self._stuck = True, 0.0
                print("[buttons] a button still sees 'a hand' after "
                      f"{opt('BUTTON_STUCK_SECONDS'):.0f} s: taking a new picture of the empty buttons")
        else:
            self._stuck = 0.0
        # while one button waits for the hand to leave, no other button may start
        if any(st.mode == "wait" for st in self.states.values()):
            for st in self.states.values():
                if st.mode == "holding":
                    st.mode, st.t = "idle", 0.0
        self._track_events(app, fired)
        for s in fired:
            print(f"[buttons] {s.name} fired (changed fraction {self._frac.get(s.name, 0):.2f}, "
                  f"threshold {self._thr(s.name):.2f})")
            s.action(app)

    # --- every press (and every false start) is written down, with what can tell a hand from something else ---------------------
    def _track_events(self, app, fired):
        ev = getattr(self, "_ev", None)
        if ev is None:
            ev = self._ev = {}
            self._ev_count = 0
        for s in self.specs:
            st = self.states[s.name]
            cur = ev.get(s.name)
            if st.mode in ("holding", "wait"):
                if cur is None:
                    self._ev_count += 1
                    mod = getattr(app, "module", None)
                    lm = getattr(self, "_last_move", {}).get(s.name)
                    cur = ev[s.name] = {"id": self._ev_count, "button": s.name, "t0": time.time(), "samples": [], "fired": False,
                                        "moved_before_s": None if lm is None else round(time.time() - lm, 1),
                                        "module": getattr(mod, "title", None), "cards": len(getattr(mod, "cards", []) or []),
                                        "hand_in_view": getattr(mod, "_hand", None), "phase": getattr(mod, "phase", None)}
                cur["samples"].append(self._frac.get(s.name, 0.0))
                if s in fired and not cur["fired"]:          # the press is confirmed (held long enough): only these are written down
                    cur["fired"] = True
                    self._write_press(s.name, cur)
                    self._last_event = cur
            elif cur is not None:
                ev.pop(s.name)

    def _write_press(self, name, cur):
        smp = np.array(cur["samples"] or [0.0])
        nf = getattr(self, "_navy_face", {}).get(name)
        info = {k: v for k, v in cur.items() if k not in ("samples", "t0")}
        self._stats({**info, "kind": "press", "outcome": "fired", "seconds": round(time.time() - cur["t0"], 1),
                     "covered_mean": round(float(smp.mean()), 2), "covered_std": round(float(smp.std()), 3), "covered_min": round(float(smp.min()), 2),
                     "face_gray": None if nf is None else round(nf[2], 1), "navy_live": None if self._navy_live is None else round(self._navy_live, 1),
                     **self._press_colour(name), "label": "unknown"})

    def mark_last(self, label):
        """F1 = the last CONFIRMED press (held long enough, the button fired) was NOT a hand (false), F2 = it was a real hand.
        Written as a separate line with the press id."""
        ev = getattr(self, "_last_event", None)
        if ev is None:
            print("[buttons] no press to mark yet")
            return
        self._stats({"kind": "label", "id": ev["id"], "button": ev["button"], "label": label})
        print(f"[buttons] the last press (#{ev['id']}, {ev['button']}) is marked as: {'NOT A HAND (false press)' if label == 'false' else 'REAL HAND'}")

    def _why(self, name):
        """For the log line when a hold starts: what exactly looks covered (the background lit up / the text gone), how old the empty-button
        picture is, how it differs from the picture now - and the three pictures are saved (data/debug/button_<name>_start.png)."""
        try:
            nf = getattr(self, "_navy_face", {}).get(name)
            if self._mode == "ref" and nf is not None:
                face, lim, mean = nf
                z = self._cur_z.get(name)
                ref, g = getattr(self, "_ref_info", {}).get(name, (None, 1.0))
                out = (f" | start picture: {self._frac.get(name, 0):.2f} of the button face is brighter than the empty picture by more than "
                       f"{opt('BUTTON_DIFF_THR'):.0f} (brighter or darker; face now {mean:.0f} gray, exposure factor {g:.2f})")
                if z is not None and ref is not None and time.time() - getattr(self, "_start_dump_t", {}).get(name, 0.0) > 10.0:
                    import cv2
                    from pathlib import Path
                    self._start_dump_t = {**getattr(self, "_start_dump_t", {}), name: time.time()}
                    row = cv2.resize(np.hstack([np.clip(ref * g, 0, 255), np.clip(z, 0, 255), face.astype(np.float32) * 255,
                                                lim.astype(np.float32) * 255]).astype(np.uint8), None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
                    d = Path("data") / "debug"
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"button_{name}_start.png"), row)
                    out += f" | saved data/debug/button_{name}_start.png (empty | now | face used | brighter part)"
                return out
            if self._navy_ok() and nf is not None:
                face, thr, mean = nf
                z = self._cur_z.get(name)
                out = (f" | navy mode: {self._frac.get(name, 0):.2f} of the button face is brighter than {thr:.0f} "
                       f"(face now {mean:.0f} gray, navy {self._navy_live:.0f}, fixed at start {self._navy0:.0f})")
                if z is not None and time.time() - getattr(self, "_start_dump_t", {}).get(name, 0.0) > 10.0:
                    import cv2
                    from pathlib import Path
                    self._start_dump_t = {**getattr(self, "_start_dump_t", {}), name: time.time()}
                    row = cv2.resize(np.hstack([np.clip(z, 0, 255), face.astype(np.float32) * 255, (z > thr).astype(np.float32) * 255]).astype(np.uint8),
                                     None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
                    d = Path("data") / "debug"
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"button_{name}_start.png"), row)
                    out += f" | saved data/debug/button_{name}_start.png (button now | face used | bright part)"
                return out
            lit, tx = getattr(self, "_parts", {}).get(name, (None, None))
            b, z = self._base.get(name), getattr(self, "_cur_z", {}).get(name)
            age = time.time() - getattr(self, "_base_time", {}).get(name, time.time())
            out = (f" | background lit {'-' if lit is None else f'{lit:.2f}'}, text gone {'-' if tx is None else f'{tx:.2f}'}, "
                   f"empty picture {age:.0f} s old")
            if b is not None and z is not None and b.shape == z.shape:
                out += f", gray mean/contrast then {float(b.mean()):.0f}/{float(b.std()):.0f} now {float(z.mean()):.0f}/{float(z.std()):.0f}"
                if time.time() - getattr(self, "_start_dump_t", {}).get(name, 0.0) > 10.0:
                    import cv2
                    from pathlib import Path
                    self._start_dump_t = {**getattr(self, "_start_dump_t", {}), name: time.time()}
                    diff = (np.clip(z - b, 0, 255) * 4).clip(0, 255)
                    row = cv2.resize(np.hstack([np.clip(b, 0, 255), np.clip(z, 0, 255), diff]).astype(np.uint8), None, fx=6, fy=6,
                                     interpolation=cv2.INTER_NEAREST)
                    d = Path("data") / "debug"
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"button_{name}_start.png"), row)
                    out += f" | saved data/debug/button_{name}_start.png (empty | now | brighter x4)"
            return out
        except Exception as e:
            return f" | (no details: {e})"

    def _dump_if_stuck(self, name, z, frac):
        """Something is on a button zone (more than 4 % differs) for 2 s, but it does not count as a hand: save what the camera sees there
        (data/debug/button_<name>.png: empty-button picture | now | the difference) - to find out why a hand does not press."""
        if name == "_witness" or frac is None or frac <= 0.04 or frac > self._thr(name):
            self._seen_t = {**getattr(self, "_seen_t", {}), name: 0.0}
            return
        t = getattr(self, "_seen_t", {})
        t[name] = t.get(name, 0.0) + self._dt
        self._seen_t = t
        if t[name] < 2.0 or time.time() - getattr(self, "_dump_t", {}).get(name, 0.0) < 20.0:
            return
        t[name] = 0.0
        self._dump_t = {**getattr(self, "_dump_t", {}), name: time.time()}
        try:
            import cv2
            from pathlib import Path
            b = self._base[name]
            diff = (np.abs(z - b) > opt("BUTTON_DIFF_THR")).astype(np.float32) * 255
            row = np.hstack([np.clip(b, 0, 255), np.clip(z, 0, 255), diff]).astype(np.uint8)
            row = cv2.resize(row, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
            d = Path("data") / "debug"
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"button_{name}.png"), row)
            print(f"[buttons] {name}: {frac:.0%} differs - saved data/debug/button_{name}.png (empty | now | difference)")
        except Exception:
            pass

    def _presence(self, gray, mouse, size, app):
        pres = {s.name: False for s in self.specs}
        for s in self.specs:                            # a button changes its look when it becomes (dis)abled (dim <-> bright):
            en = s.enabled is None or bool(s.enabled(app))
            if self._en_prev.get(s.name, en) != en:
                # The old look's empty picture is kept. If the new look was seen before, its empty picture is simply used again:
                # a hand may well be on the button right now, and learning the new look 'from the picture now' would take the hand as 'empty'.
                looks = self._looks.setdefault(s.name, {})
                if s.name in self._base:
                    looks[not en] = self._base[s.name].copy()
                if en in looks:
                    self._base[s.name] = looks[en].copy()
                    self._resettle[s.name] = 0.0
                else:
                    self._resettle[s.name] = opt("BUTTON_RESETTLE")    # ... first time: wait, then learn the new look as 'empty'
                self.states[s.name] = _State()
                self.states[s.name].armed = True
            self._en_prev[s.name] = en
        if gray is not None and self._ref_ok():
            self._presence_ref(gray, size, app, pres)
        elif gray is not None and self._navy_ok():
            self._mode = "navy"
            self._presence_navy(gray, size, app, pres)
        elif gray is not None and self._base:
            rects = self._all_rects(size)
            cur = {n: self._zone(r, gray, size) for n, r in rects.items()}
            wb = self._base.get("_witness")
            if wb is not None and wb.shape == cur["_witness"].shape and cur["_witness"].mean() > 1:
                g = float(wb.mean() / cur["_witness"].mean())     # the quiet strip got brighter/darker: exposure
                if 0.5 < g < 2.0 and abs(g - 1) > 0.03:           # -> bring every zone back to the old brightness
                    cur = {n: np.clip(z * g, 0, 255) for n, z in cur.items()}
            wfrac = self._frac_changed("_witness", cur["_witness"])
            if self._rebase:
                self._rebase = False
                self._base = dict(cur)
                self._base_time = {n: time.time() for n in self._base}
                self._frac = {}
                for s in self.specs:
                    self.states[s.name] = _State()
                    self.states[s.name].armed = True
                return pres
            if wfrac is None:
                self._base = dict(cur)
            elif wfrac > 0.5:
                # The WHOLE picture changed: a body in the beam (shadow) or a new exposure. Nobody presses now, but the old
                # picture of the empty buttons is kept: when the shadow leaves again, everything is as before. Only when
                # the change stays, it becomes the new normal.
                if self._base_old is not None:
                    # A 'new normal' was taken a moment ago. If the picture now looks like the OLD empty buttons again, the
                    # change was only an arm or a shadow (and the new 'normal' may even contain a hand): go back to the old one.
                    self._base_old_t += self._dt
                    ow = self._base_old.get("_witness")
                    if self._base_old_t > opt("BUTTON_RESTORE_SECONDS"):
                        self._base_old = None
                    elif ow is not None and ow.shape == cur["_witness"].shape and \
                            float((np.abs(cur["_witness"] - ow) > opt("BUTTON_DIFF_THR")).mean()) < 0.2:
                        self._base, self._base_old, self._global_t = self._base_old, None, 0.0
                        for s in self.specs:
                            self.states[s.name] = _State()
                            self.states[s.name].armed = True
                        print("[buttons] the old picture of the empty buttons is back (it was only an arm / shadow): using it again")
                        return pres
                if self._global_t == 0.0:
                    print("[buttons] the whole picture changed (arm, shadow or exposure): buttons paused")
                self._global_t += self._dt
                if self._global_t >= opt("BUTTON_GLOBAL_SECONDS"):
                    self._base_old, self._base_old_t = self._base, 0.0
                    self._base, self._global_t = dict(cur), 0.0
                    self._base_time = {n: time.time() for n in self._base}
                    print(f"[buttons] the change stays for {opt('BUTTON_GLOBAL_SECONDS'):.1f} s: taking it as the new normal")
                for s in self.specs:
                    if self.states[s.name].mode == "holding":
                        self.states[s.name].mode, self.states[s.name].t = "idle", 0.0
                return pres
            else:
                self._global_t = 0.0
                for name, z in cur.items():
                    if self._resettle.get(name, 0) > 0:           # look of this button just changed: learn it, no hand
                        self._resettle[name] -= self._dt
                        self._base[name] = z
                        self._base_time = {**getattr(self, "_base_time", {}), name: time.time()}
                        continue
                    frac = self._frac_changed(name, z)
                    self._frac[name] = frac or 0.0
                    if frac is None:
                        self._base[name] = z
                    elif name == "_witness" or frac <= self._thr(name):
                        # follow slow lighting drift. A zone that differs a good deal (more than ADAPT_FRAC, but not yet a hand)
                        # is followed 10x slower: lighting drift still gets through in minutes, a hand covering 20-30 % of the
                        # zone is not learned as 'empty' within the 2 s it takes to press.
                        a = opt("BUTTON_BASELINE_ALPHA") * (1.0 if (name == "_witness" or frac <= opt("BUTTON_ADAPT_FRAC")) else 0.1)
                        self._base[name] = self._base[name] + a * (z - self._base[name])
                    if name != "_witness" and frac is not None and opt("BUTTON_ADAPT_FRAC") < frac <= self._thr(name):
                        self._weak_t[name] = self._weak_t.get(name, 0.0) + self._dt         # something is there, but too little to count
                        if self._weak_t[name] >= 2.0:
                            self._weak_t[name] = 0.0
                            print(f"[buttons] {name}: only {frac:.0%} of the button is covered (needs {self._thr(name):.0%}): "
                                  "hand only partly on the button?")
                    else:
                        self._weak_t[name] = 0.0
                    moving = self._moving(name, z)
                    self._dump_if_stuck(name, z, frac)
                    if name != "_witness" and frac is not None and frac > self._thr(name) and not moving:
                        pres[name] = True              # (a hand that is still moving does not press: it is just passing)
        if mouse is not None and opt("BUTTON_MOUSE"):
            for s in self.specs:
                if self.rects[s.name].collidepoint(mouse):
                    pres[s.name] = True
        for s in self.specs:                            # disabled buttons never react
            if s.enabled is not None and not s.enabled(app):
                pres[s.name] = False
                self.states[s.name] = _State()
                self.states[s.name].armed = True
        return pres

    # --- navy mode: the dark navy of the button turns bright = a hand ------------------------------------
    def _navy_ok(self):
        return bool(opt("BUTTON_NAVY_MODE")) and self._navy0 is not None

    @staticmethod
    def _spot_values(gray):
        """Gray value of the empty table at the top, at five places (median of a small patch each)."""
        gh, gw = gray.shape
        px, py = max(3, int(0.02 * gw)), 3                     # (a flat strip: only a few rows high)
        vals = []
        for fx, fy in NAVY_SPOTS:
            cx, cy = int(fx * gw), int(fy * gh)
            vals.append(float(np.median(gray[max(cy - py, 0):cy + py + 1, max(cx - px, 0):cx + px + 1])))
        return vals

    def navy_reset_sampling(self):
        self._navy_acc = []

    def navy_sample(self, gray, dt=0.0):
        """Call every frame while the module is about to start (the screen shows only the empty navy table)."""
        if gray is not None:
            self._navy_acc.append(self._spot_values(np.asarray(gray, np.float32)))

    def navy_finish(self):
        """The module starts now: fix today's navy from what was seen. A place in shadow is darker than the rest, a card or hand brighter:
        places far from the middle value are dropped, of the others the BRIGHTEST counts (a shadow must not make the navy too dark)."""
        acc, self._navy_acc = self._navy_acc, []
        if len(acc) < 6:
            return
        v = np.median(np.array(acc), axis=0)
        m = float(np.median(v))
        if m < 2.0:
            print(f"[buttons] navy of the table could not be measured (picture too dark: {m:.1f}): the old way (picture of the empty buttons) is used")
            return
        keep = [float(x) for x in v if 0.6 * m <= x <= 1.6 * m]
        if not keep:
            return
        old = self._navy0
        self._stats({"navy_spots": [round(float(x), 1) for x in v], "navy_used": round(max(keep), 1), "places_kept": len(keep),
                     "previous_navy": None if old is None else round(old, 1),
                     "live_min": None if self._navy_min is None else round(self._navy_min, 1),
                     "live_max": None if self._navy_max is None else round(self._navy_max, 1)})
        self._navy0 = self._navy_live = max(keep)
        self._navy_min = self._navy_max = self._navy0
        print("[buttons] navy of the empty table (gray values at 5 places, top): " + ", ".join(f"{x:.0f}" for x in v)
              + f" -> {self._navy0:.0f} ({len(keep)} places used); bright = above {self._navy0 * opt('BUTTON_NAVY_MULT') + opt('BUTTON_NAVY_ADD'):.0f}")

    @staticmethod
    def _stats(entry):
        """One line per event in data/button_stats.json lines (navy values of every start, hand values): to see how big the navy range must be."""
        try:
            from pathlib import Path
            d = Path("data")
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "button_stats.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}) + "\n")
        except OSError:
            pass

    def _face_mask(self, spec, rect, zshape, app, size):
        """Mask (zone shape) of the button's NAVY face: the zone without the letters (the label is drawn here the same way as on the screen,
        then made a bit wider: the camera sees the letters a little blurred and shifted)."""
        key = (spec.name, rect.size, zshape)
        got = self._faces.get(key)
        if got is not None:
            return got
        import cv2
        w, h = size
        board = app.board
        rnd = is_round(rect)
        font = board.font(self._font_sizes(board, w, h)[rnd], opt("BUTTON_WEIGHT"))
        surf = pygame.Surface(rect.size)
        surf.fill((0, 0, 0))
        for lab in (spec.label,) + tuple(spec.alt_labels):
            img = font.render(lab, True, (255, 255, 255))
            surf.blit(img, img.get_rect(center=(rect.w // 2, rect.h // 2)))
        arr = pygame.surfarray.array3d(surf)[:, :, 0].T.astype(np.uint8)
        k = opt("BUTTON_ZONE_SHRINK")
        dx, dy = int(round(k * rect.w)), int(round(k * rect.h))
        crop = arr[dy:rect.h - dy, dx:rect.w - dx]
        zh, zw = zshape
        text = cv2.resize(crop, (zw, zh), interpolation=cv2.INTER_AREA) > 20
        ks = max(3, int(0.2 * zh)) | 1
        text = cv2.dilate(text.astype(np.uint8), np.ones((ks, ks), np.uint8)) > 0
        face = ~text
        self._faces[key] = face
        return face

    def _presence_navy(self, gray, size, app, pres):
        """A button is pressed when at least half of its navy face (the zone without the letters) is brighter than the navy: a hand lit by
        the projector. Nothing is compared with an earlier picture. The navy itself is looked at every frame at five places at the top
        (it follows exposure changes, but only inside a wide range around today's value)."""
        vals = self._spot_values(gray)
        lo, hi = opt("BUTTON_NAVY_LOW") * self._navy0, opt("BUTTON_NAVY_HIGH") * self._navy0
        now = float(np.clip(np.median(vals), lo, hi))
        self._navy_live += 0.1 * (now - self._navy_live)
        self._navy_min = min(self._navy_min, self._navy_live)
        self._navy_max = max(self._navy_max, self._navy_live)
        thr = self._navy_live * opt("BUTTON_NAVY_MULT") + opt("BUTTON_NAVY_ADD")
        self._global_t = 0.0
        for s in self.specs:
            r = self.rects[s.name]
            z = self._zone(r, gray, size)
            face = self._face_mask(s, r, z.shape, app, size)
            frac = float((z > thr)[face].mean()) if int(face.sum()) >= 20 else 0.0
            self._frac[s.name] = frac
            self._parts = {**getattr(self, "_parts", {}), s.name: (frac, None)}
            self._cur_z = {**getattr(self, "_cur_z", {}), s.name: z}
            self._cur_zb = {**getattr(self, "_cur_zb", {}), s.name: self._zone_bgr(r, self.last_bgr, size, z.shape)}
            self._navy_face = {**getattr(self, "_navy_face", {}), s.name: (face, thr, float(z[face].mean()) if face.any() else 0.0)}
            if self._resettle.get(s.name, 0) > 0:
                self._resettle[s.name] -= self._dt
                continue
            if face.any() and float(z[face].mean()) > self._navy_live * 1.25 + 8:        # something lies on the button: what does the camera see there?
                self._diag_t = {**getattr(self, "_diag_t", {}), s.name: getattr(self, "_diag_t", {}).get(s.name, 0.0) + self._dt}
                if self._diag_t[s.name] >= 1.0:
                    self._diag_t[s.name] = -1.0                                           # (the next line in 2 s)
                    q = np.percentile(z[face], (20, 50, 80))
                    print(f"[buttons] {s.name}: something on the button - gray of its face (20/50/80 % of the pixels) {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}, "
                          f"navy {self._navy_live:.0f}, counts as hand above {thr:.0f} -> {frac:.0%} of the face (needs {self._thr(s.name):.0%})")
            else:
                self._diag_t = {**getattr(self, "_diag_t", {}), s.name: 0.0}
            if opt("BUTTON_ADAPT_FRAC") < frac <= self._thr(s.name):
                self._weak_t[s.name] = self._weak_t.get(s.name, 0.0) + self._dt
                if self._weak_t[s.name] >= 2.0:
                    self._weak_t[s.name] = 0.0
                    print(f"[buttons] {s.name}: only {frac:.0%} of the button is covered (needs {self._thr(s.name):.0%}): hand only partly on the button?")
            else:
                self._weak_t[s.name] = 0.0
            moving = self._moving(s.name, z)
            if moving:
                self._last_move = {**getattr(self, "_last_move", {}), s.name: time.time()}
            if frac > self._thr(s.name) and not moving:
                pres[s.name] = True                    # (a hand that is still moving does not press: it is just passing)

    def busy(self):
        """True while a hand is on a button (holding) or the user has to take it away (fired)."""
        return any(st.mode in ("holding", "wait") for st in self.states.values())

    # --- header message ------------------------------------------------------------------------------
    def message(self):
        """(text, mode) for the header's second line while the panel needs the user's attention, else None."""
        if not self.specs:
            return None
        if self.phase == "capture":
            return (self._cap_msg or opt("BUTTON_CAPTURE_TEXT")), "blink"
        if self.phase in ("settle", "baseline"):
            return "Hands away: preparing buttons ...", "blink"
        for s in self.specs:
            if self.states[s.name].mode == "wait":
                return f"{s.label}! Now take your hand away", "blink"
        for s in self.specs:
            if self.states[s.name].mode == "holding":
                return f"Keep holding ... {s.label}", "info"
        return None

    # --- drawing --------------------------------------------------------------------------------------
    def _font_sizes(self, board, w, h):
        """One font size per group (round buttons / rectangular buttons): all buttons of a kind look alike."""
        weight = opt("BUTTON_WEIGHT")
        sizes = {}
        for s in self.specs:
            r = self.rects.get(s.name) or slot_rect(s.slot, w, h)
            group = is_round(r)
            size = fit_size(board, s.label, min(r.h * 0.42, h * 0.05), r.w * (0.72 if group else 0.8), weight)
            sizes[group] = min(size, sizes.get(group, size))
        return sizes

    def draw(self, surf, app):
        w, h = surf.get_size()
        capture = self.phase == "capture"                      # (while the picture is taken every button is shown bright, like a pressable one)
        live = self.phase == "live" or capture
        board = app.board
        weight = opt("BUTTON_WEIGHT")
        sizes = self._font_sizes(board, w, h)
        for s in self.specs:
            r = self.rects.get(s.name) or slot_rect(s.slot, w, h)
            st = self.states[s.name]
            enabled = capture or s.enabled is None or s.enabled(app)
            rnd = is_round(r)
            if s.danger:
                col = config.CAM_LABEL_COLOR                                   # the red of the title
            elif rnd:
                col = config.CAM_ON_COLOR                                      # HOME: bright green
            else:
                col = config.LINE_COLOR
            if not (live and enabled):
                col = _mix(col, config.BG_COLOR, 0.55)                       # dim
            # feedback color (progress, "fired"): green; on the green HOME button the red of the title
            fb = config.CAM_LABEL_COLOR if (rnd and not s.danger) else config.CAM_ON_COLOR
            ring = col if st.mode != "wait" else fb
            if rnd:
                rad, width = r.w // 2, opt("CIRCLE_RING")
                pygame.draw.circle(surf, config.BG_COLOR, r.center, rad)     # face (also hides the center line)
                pygame.draw.circle(surf, ring, r.center, rad, width)
            else:
                width = 6 if st.mode == "wait" else 3
                pygame.draw.rect(surf, config.BG_COLOR, r, border_radius=14)
                pygame.draw.rect(surf, ring, r, width, border_radius=14)
            font = board.font(sizes[rnd], weight)
            img = font.render(s.label, True, col)
            surf.blit(img, img.get_rect(center=r.center))
            if st.mode == "holding":                                         # progress in the rim
                frac = min(1.0, st.t / s.hold_seconds())
                if rnd:
                    self._progress_ring(surf, r, frac, fb)
                else:
                    bar = pygame.Rect(r.left + 10, r.bottom - 9, r.w - 20, 5)
                    pygame.draw.rect(surf, _mix(config.LINE_COLOR, config.BG_COLOR, 0.7), bar, border_radius=3)
                    pygame.draw.rect(surf, fb, (bar.x, bar.y, round(bar.w * frac), bar.h),
                                     border_radius=3)
            if s.caption is not None:
                text = s.caption(app)
                if text:
                    small = board.font(max(10, h * 0.032), weight)
                    cap = small.render(text, True, config.CAM_ON_COLOR)
                    surf.blit(cap, cap.get_rect(midtop=(r.centerx, r.bottom + round(0.003 * h))))

    @staticmethod
    def _progress_ring(surf, r, frac, color):
        """Arc on the ring of a round button, growing clockwise from the top."""
        width = opt("CIRCLE_RING")
        radius = r.w / 2 - width / 2
        steps = max(2, int(120 * frac))
        for i in range(steps + 1):
            a = -math.pi / 2 + 2 * math.pi * frac * i / steps
            pos = (round(r.centerx + radius * math.cos(a)), round(r.centery + radius * math.sin(a)))
            pygame.draw.circle(surf, color, pos, max(2, width // 2))


def _mix(a, b, t):
    """Blend color a toward color b by t (0..1)."""
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))
