"""Oil painting: put a photo in the middle of the table, take it away, its oil painting appears there.

Flow
    1. Calibrate first (key 2). The program takes the empty-table picture by itself a few seconds after the
       module starts ("Clear the table").
    2. phase "place":  "Place your photo in the center" (dashed frame). The photo is found and painted.
    3. phase "ready":  the painting is done: "Take the photo away: your painting is ready".
    4. phase "show":   the table has been empty for a moment -> the painting is projected in the middle.
                       Hold a hand on NEW for another photo.

Buttons (hold a hand on them): HOME, STROKE (Light / Medium / Strong), COLOR (Pure / Natural / Vivid / Warm / Cool / Muted), NEW (in the middle, always: with a photo = next photo; without a photo = also the empty-table picture again, like the old RESET).
STROKE / COLOR paint the same photo again (they work with or without a photo).
Keys (projection window AND camera preview window): B = new empty-table picture (same as RESET), N = new photo, T = stroke, C = color
"""
import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pygame

from core import config
from core.buttons import ROW_Y, ButtonSpec
from core.module import Module
from core.opts import opt
from core.shapes import draw_lower_bg
from projects.mushroom import screens as mscreens
from projects.mushroom import settings as mcfg
from projects.oil_painting import dataset, styles
from projects.mushroom.cards import StabilityTracker, clean_reference, crop_inner, crop_raw, detect_cards, has_art, order_box, rectify

try:
    import cv2
except ImportError:
    cv2 = None

PREVIEW_WINDOW = "Oil painting   (B = empty table, N = new photo, T = stroke, C = color, D = mask)"
CROP_INNER = 0.93            # cut off the table / paper edge around the photo (a bit more than the white light's margin: only lit picture is used)
LIGHT_LEVEL = 170            # gray value of the white light on the photo (the camera must not be dazzled: a too strong light washes the colors out)
CROP_INNER_LIT = 0.985       # the painting is made from the LIT patch itself (it is already a bit smaller than the photo): hardly any further cut
LIGHT_WAIT = 1.2             # seconds the white light shines on the photo before the camera picture is used (exposure / light settle)
LIGHT_GONE = 0.8             # seconds without a picture under the light: the photo was taken away (the light goes out)
PAINT_SIDE = 1440            # long side of the painting that is computed and SAVED (about 0.7 s)
SHOW_SAT = 1.9               # the camera sees the projection through a veil (black level ~85, colors ~30 % paler): the painting is sent
SHOW_GAMMA = 1.6            # to the table with MORE color and darker mid-tones (>1 = darker) so that it arrives like the saved painting
SHOW_DIM = 1.0               # brightness of the painting ON THE TABLE only (1.0 = unchanged); the saved file is not dimmed
SHOW_SIDE = 960              # the copy shown on the table is scaled to this (the projector has only 1080 lines)
REF_DELAY = 6.0              # seconds after the module starts until the empty-table picture is taken
RESET_DELAY = 4.0            # ... after RESET / key B
REF_WINDOW = 2.5             # the empty-table picture is the MEDIAN of the last 2.5 s: an arm passing by drops out
MAX_LONG_FRAC = 0.62         # a photo may be this long (fraction of the board width); cards are smaller
EDGE_FRAC = 0.03             # a photo must stay this far (fraction of the width) from the left, right and bottom edge
EMPTY_SECONDS = 1.0          # the table must be empty this long before the painting is shown
AFTER_NEW_SECONDS = 2.5      # after NEW: ignore the table for a moment (the painting disappears from it)
AUTO_RETAKE = False          # True: a crooked patch that stays takes a new empty-table picture BY ITSELF. Off: that took the picture with the (dark, 'irregular') photo still lying there -> after taking it away the table looked like a phantom photo -> light + painting of an EMPTY table
ODD_SECONDS = 5.0             # only unusable shapes at the edge for this long: the hint asks to check the camera / clear the table
BAD_SECONDS = 6.0             # a big crooked patch must stay this long before the empty-table picture is taken again
OIL_MIN_DIFF = 35           # photos: keep 35 (the card modules use MIN_DIFF from their settings.py; lower values also find glare/exposure changes; 26 made the mask crooked and the empty-table picture was retaken)
OIL_OTSU_SCALE = None        # changes of the empty table (tried 20 / 0.25: the box then grew into a tilted shape up to the buttons)
DASH_COLOR = config.LINE_COLOR          # (the table is dark navy: the 'put the photo here' frame is drawn in the light line color)


def projector_look(img):
    """More saturated and darker mid-tones for the projector (the table + camera add a veil that makes everything pale)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * SHOW_SAT, 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** SHOW_GAMMA * SHOW_DIM, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


class OilPainting(Module):
    title = "Photo to painting"
    area = "Oil painting"
    menu_label = "Oil painting"
    menu_caption = "Photo to painting"

    def __init__(self):
        self._preview_on = config.CAMERA_PREVIEW
        self.data_dir = dataset.DATA_DIR
        self.stroke = 1                       # index in styles.STROKE_LEVELS (Medium)
        self.color = styles.COLOR_GRADES.index("Vivid")   # index in styles.COLOR_GRADES (start with the boldest colors)
        self.reset()

    def reset(self):
        self.reference, self._ref_H = None, None
        self._ref_buf, self._buf_t = [], 0.0
        self._ref_countdown = 0.0             # > 0: seconds until the reference is taken (hands away!)
        self.board, self.cards, self.photo = None, [], None
        self.tracker = StabilityTracker()
        self.phase = "place"                  # place | lighting | ready | show
        self._lit_box = None                  # the photo's box while our white light shines on it (board pixels), None = no light
        self._light_t = 0.0                   # seconds the light has been on (phase lighting)
        self._gone_t = 0.0                    # seconds there has been no picture under the light
        self._M = None                        # measured map 'where we draw -> where the camera sees it' (from the Classification module's measurement)
        self._spot_off = np.zeros(2)          # its small correction of where the card light lands
        self._ring_shift = (0, 0)
        self._lit_seen = None                 # the lit patch as the camera saw it (4 corners, board pixels): the painting is made from this
        self._lit_ref = None                  # the photo's surroundings as the camera saw them just BEFORE the light (to see only what the light adds)
        self._lit_total, self._last_meas, self._aim_tries, self._settled = 0.0, 0.0, 0, False
        self._empty_t = 0.0                   # seconds the table has been empty (phase ready)
        self._hold = 0.0                      # seconds to ignore the table (after NEW)
        self._note = ("", 0.0)                # (text, until when) shown in the header after STROKE / COLOR: the person sees that the button worked
        self._giant_t = 0.0                   # seconds something table-sized has been seen
        self._odd_t = 0.0                     # seconds the detector has seen only unusable 'photos' (all flagged) - camera moved? stale empty-table picture?
        self._bad_t = 0.0                     # seconds a big crooked 'something' has stayed on the table (phase place)
        self._photo_box = None                # where the photo lay (board pixels): 'photo taken away' is checked there
        self._mask = None                     # what the detector sees (half-size), latest
        self.show_mask = False                # key D: show it in the preview window
        self.source = None                    # cut-out photo (BGR), kept so STROKE / COLOR can paint it again
        self.frame = None                     # latest full camera frame (saved with the capture)
        self._ref_norm = None                 # brightness-independent copy of the empty-table picture
        self.folder = None                    # session folder of the current photo (None = nothing saved yet)
        self.result = None                    # painted image (BGR)
        self.surface = None                   # result as pygame surface (cache)

    # --- lifecycle ---------------------------------------------------------
    def on_enter(self, app):
        self.reset()
        self._ref_countdown = REF_DELAY
        self._load_align(app)

    def _load_align(self, app):
        """Where our white light lands in the camera picture: the measurement of the Classification module (same projector and camera)."""
        self._M, self._spot_off, self._ring_shift = None, np.zeros(2), tuple(mcfg.RING_SHIFT_PX)
        try:
            d = json.loads((mcfg.DATA_DIR / "light_alignment.json").read_text(encoding="utf-8"))
            if np.allclose(np.array(d["H"], float), app.calib.H, rtol=1e-3, atol=1e-4):
                self._M, self._ring_shift = np.array(d["M"], np.float32), (0, 0)
                try:                                                  # what the photo light learned last time (a flat photo is not a thick card: its own offset)
                    o = json.loads((self.data_dir / "light_offset.json").read_text(encoding="utf-8"))
                    if np.allclose(np.array(o["H"], float), app.calib.H, rtol=1e-3, atol=1e-4):
                        self._spot_off = np.array(o["off"], float)
                except (OSError, ValueError, KeyError, TypeError):
                    pass
                print(f"[oil painting] saved light alignment loaded (photo light correction {self._spot_off[0]:+.0f}, {self._spot_off[1]:+.0f} px)")
                return
        except (OSError, ValueError, KeyError, TypeError):
            pass
        print("[oil painting] no saved light alignment for this calibration: the light uses the plain shift (measure it in the Classification module)")

    def _draw_light(self, surf):
        w, h = surf.get_size()
        bw, bh = self.board.shape[1], self.board.shape[0]
        quad = [(float(x) * w / bw, float(y) * h / bh) for x, y in self._light_quad()]
        short = min(math.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]), math.hypot(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1]))
        pygame.draw.polygon(surf, (LIGHT_LEVEL,) * 3, mscreens._expanded_quad(quad, -max(3.0, mscreens.SPOT_INSET * short)))

    def _light_quad(self):
        """Where to DRAW the white light so that the camera sees it on the photo."""
        pts = np.asarray(self._lit_box, float)
        dx, dy = self._ring_shift
        if self._M is None:
            drawn = pts + (dx, dy)
        else:
            A, t = self._M[:, :2], self._M[:, 2]
            drawn = (pts - t) @ np.linalg.inv(A).T + (dx, dy)
        return drawn - self._spot_off

    def on_exit(self, app):
        if cv2 is not None and self._preview_on:
            try:
                cv2.destroyWindow(PREVIEW_WINDOW)
            except cv2.error:
                pass

    def handle_event(self, event, app):
        if event.type == pygame.KEYDOWN:
            ch = {pygame.K_b: "b", pygame.K_n: "n", pygame.K_t: "t", pygame.K_c: "c", pygame.K_d: "d"}.get(event.key)
            if ch:
                self.key(ch)

    def key(self, ch, app=None):
        if ch == "b":
            self.start_reference(app, RESET_DELAY)
        elif ch == "n":
            self.new_photo(app)
        elif ch == "t":
            self.stroke = (self.stroke + 1) % len(styles.STROKE_LEVELS)
            self._repaint()
            self._say("Stroke: " + styles.STROKE_LEVELS[self.stroke][0])
        elif ch == "c":
            self.color = (self.color + 1) % len(styles.COLOR_GRADES)
            self._repaint()
            self._say("Color: " + styles.COLOR_GRADES[self.color])
        elif ch == "d":
            self.show_mask = not self.show_mask          # what the detector sees (preview window)

    def _say(self, text):
        """Tell the person that STROKE / COLOR worked (the painting itself only shows once the photo is taken away)."""
        if self.phase in ("lighting", "ready"):
            text += "  (the painting shows when you take the photo away)"
        elif self.phase == "place":
            text += "  (used for the next photo)"
        self._note = (text, time.time() + 3.5)
        print(f"[oil painting] {text}")

    def start_reference(self, app=None, seconds=RESET_DELAY):
        """RESET / key B: forget the empty-table picture and take it again after `seconds` (hands away!)."""
        self.reference, self._ref_norm = None, None
        self._ref_countdown = seconds
        self._ref_buf, self._buf_t = [], 0.0
        self.new_photo(app)

    def _take_reference(self, app):
        """Median of the pictures of the last REF_WINDOW seconds, objects already lying there removed."""
        frames = self._ref_buf or [self.board]
        ref = np.median(np.array(frames), axis=0).astype(np.uint8)
        self.reference, n_there = clean_reference(ref)
        if n_there:
            print(f"[oil painting] {n_there} object(s) were on the table when the empty-table picture was taken (removed from it)")
        self._ref_H = app.calib.H.copy()
        self._ref_norm = None
        self._ref_buf = []

    def new_photo(self, app=None):
        """NEW: forget the photo and the painting, wait for the next photo."""
        self.cards, self.photo, self.source, self.result, self.surface = [], None, None, None, None
        self.folder = None
        self._photo_box = None
        self.tracker.reset()
        self._empty_t = 0.0
        self._hold = AFTER_NEW_SECONDS
        if app is not None and getattr(app, "panel", None) is not None:
            app.panel.request_capture()      # like at the start: a new quick picture of the empty buttons (and of the table navy)
        self._set_phase("place", app)

    def _set_phase(self, phase, app=None):
        changed = phase != self.phase
        self.phase = phase
        if changed and app is not None:
            app.refresh_buttons()

    # --- buttons -----------------------------------------------------------
    def buttons(self, app):
        row_mid = ROW_Y + opt("CIRCLE_D") / 2
        new_slot = (0.5 - opt("BUTTON_W") / 2, row_mid - opt("BUTTON_H") / 2, opt("BUTTON_W"), opt("BUTTON_H"))
        specs = [
            ButtonSpec("color", "COLOR", lambda app: self.key("c", app), "right",
                       caption=lambda app: styles.COLOR_GRADES[self.color]),
            ButtonSpec("stroke", "STROKE", lambda app: self.key("t", app), "right2",
                       caption=lambda app: styles.STROKE_LEVELS[self.stroke][0]),
        ]
        specs.append(ButtonSpec("new", "NEW", lambda app: self._press_new(app), new_slot))      # always there, with or without a photo
        return specs

    def _press_new(self, app):
        """NEW works at any time. With a photo (lit / painted): forget it, wait for the next one. Without a photo: start fresh,
        which also takes the picture of the empty table again (what RESET did) - hands away for RESET_DELAY seconds."""
        if self.phase in ("lighting", "ready", "show"):
            self.new_photo(app)
        else:
            self.start_reference(app, RESET_DELAY)

    def watch_camera(self, app):
        return self.phase not in ("lighting", "ready", "show")      # the lit photo and the painting reach the frame lines

    def capture_ignore(self, app):
        """The dashed 'put the photo here' frame and its text are drawn in the middle of the table: not an object on it."""
        return [(0.15, opt("HUD_FRAC"), 0.70, 1.0 - opt("HUD_FRAC"))]

    def capture_buttons(self, app):
        """The buttons as they look when they can be pressed: photographed once on the empty table (NEW and RESET share their place)."""
        row_mid = ROW_Y + opt("CIRCLE_D") / 2
        new_slot = (0.5 - opt("BUTTON_W") / 2, row_mid - opt("BUTTON_H") / 2, opt("BUTTON_W"), opt("BUTTON_H"))
        return [ButtonSpec("color", "COLOR", lambda a: None, "right"),
                ButtonSpec("stroke", "STROKE", lambda a: None, "right2"),
                ButtonSpec("new", "NEW", lambda a: None, new_slot)]

    # --- per frame ------------------------------------------------------------
    def update(self, dt, app):
        if cv2 is None or not app.calib.ok:
            return
        frame = app.camera.latest()
        if frame is None:
            return
        self.frame = frame
        self.board = rectify(frame, app.calib.H)
        if self._ref_H is not None and not np.allclose(self._ref_H, app.calib.H):
            self.reference, self._ref_norm = None, None

        if self._ref_countdown > 0:
            self._ref_countdown -= dt
            self._buf_t += dt
            if self._ref_countdown < REF_WINDOW and self._buf_t >= 0.25:
                self._buf_t = 0.0
                self._ref_buf.append(self.board)
            if self._ref_countdown <= 0:
                self._take_reference(app)
        elif self.reference is not None:
            self._look_at_table(dt, app)

        if self._preview_on:
            self._show_preview(app)

    def _look_at_table(self, dt, app):
        if self.phase == "show":
            return                                          # our own painting is on the table: do not look
        if self._hold > 0:
            self._hold -= dt
            self.cards = []
            return
        if self.phase == "place" and getattr(app.panel, "global_change_recent", lambda: False)():
            if self.cards:                                  # the whole projection changed (e.g. the projector shows the desktop for a moment): that is no photo
                print("[oil painting] the whole picture changed at once (not a photo): waiting")
            self.cards = []
            self.tracker.reset()
            self._empty_t = 0.0
            return
        if self.phase in ("lighting", "ready"):
            self._light_step(dt, app)
            return
        bw = self.board.shape[1]
        cards = self._detect()
        if len(cards) > 1:                                  # small specks next to the photo (a lit corner, a shadow) are no second photo
            biggest = max(c.size[0] for c in cards)
            cards = [c for c in cards if c.size[0] >= 0.35 * biggest or biggest < 0.2 * bw]
        for c in cards:                                     # the photo lies in the middle and may be big
            c.flags = [f for f in c.flags if f not in ("crosses_center", "too_big")]
            if c.size[0] > MAX_LONG_FRAC * bw:
                c.flags.append("too_big")
            (x0, y0), (x1, y1) = c.box.min(axis=0), c.box.max(axis=0)
            m = EDGE_FRAC * bw
            if x0 < m or x1 > bw - m or y1 > self.board.shape[0] - m:
                c.flags.append("touches_edge")              # a photo lies in the middle; arms and hands come from outside
        self.cards = cards
        odd = bool(cards) and all(c.flags for c in cards) and any("touches_edge" in c.flags or "touches_hud" in c.flags for c in cards)
        was = self._odd_t >= ODD_SECONDS
        self._odd_t = self._odd_t + dt if odd else 0.0
        if self._odd_t >= ODD_SECONDS and not was:
            print("[oil painting] the table looks different from the empty-table picture for %.0f s (no usable photo, shapes at the edge): "
                  "camera moved, or something lies on the table? Clear it and press NEW (or B)" % ODD_SECONDS)
        if any(c.size[0] > 0.85 * bw for c in cards):       # the whole table looks 'new': the empty-table picture is stale
            self._giant_t += dt
            if self._giant_t >= 3.0:
                self._giant_t = 0.0
                print("[oil painting] the whole table differs from the empty-table picture: taking it again")
                self.start_reference(app, 3.0)
        else:
            self._giant_t = 0.0
        # A big crooked patch that does not go away (the camera's exposure after our painting disappeared, a lasting shadow) is
        # no photo and no hand: after a while the empty-table picture is taken again (4 s warning: 'Clear the table').
        bad = self.phase == "place" and any(("too_big" in c.flags or "irregular" in c.flags) and c.size[0] > 0.3 * bw for c in cards)
        self._bad_t = self._bad_t + dt if bad else 0.0
        if self._bad_t >= BAD_SECONDS:
            self._bad_t = 0.0
            if AUTO_RETAKE:
                print("[oil painting] something big and crooked stays on the table: taking a new empty-table picture")
                self.start_reference(app, RESET_DELAY)
                return
            print("[oil painting] something big and crooked stays on the table (not touching the empty-table picture: with the table empty press NEW or B)")
        self.tracker.update(self.cards)
        self.photo = self.cards[0] if len(self.cards) == 1 else None

        if self.phase == "place":
            if self.photo is not None and not self.photo.flags and self.tracker.stable:
                self._lit_box = self.photo.box.copy()       # the photo holds still: it gets its white light, then the camera sees its own colors
                self._light_t, self._gone_t, self._empty_t = 0.0, 0.0, 0.0
                self._lit_total, self._last_meas, self._aim_tries, self._settled = 0.0, 0.0, 0, False
                self._lit_ref = self._light_window(self.board)
                self._lit_seen = None
                self._set_phase("lighting", app)

    def _light_step(self, dt, app):
        """The photo lies under our white light (phase lighting: wait, then paint; phase ready: wait until it is taken away)."""
        has = self._lit_box is not None and has_art(self.board, self._lit_box, min_std=6.0)
        if self.phase == "lighting":
            self._light_t += dt
            self._gone_t = 0.0 if (has or self._light_t < 0.6) else self._gone_t + dt          # (the picture changes while the light comes on)
            if self._gone_t >= LIGHT_GONE:                                                      # taken away again: no painting
                self._lit_box, self.photo, self.cards = None, None, []
                self.tracker.reset()
                self._hold = 1.0
                self._set_phase("place", app)
            else:
                self._lit_total += dt
                if self._light_t >= 0.6 and self._lit_total - self._last_meas >= 0.7 and not self._settled:
                    self._last_meas = self._lit_total
                    self._aim(app)                                                              # does the light lie on the photo? move it if not
                if self._light_t >= LIGHT_WAIT and (self._settled or self._aim_tries >= 8 or self._lit_total >= LIGHT_WAIT + 2.5):
                    self._paint_photo(app)                                                    # (the camera frame now shows the lit photo)
                    self._empty_t, self._gone_t = 0.0, 0.0
                    self._set_phase("ready", app)
            return
        if self._lit_box is not None:                                                         # ready, light still on
            self._gone_t = 0.0 if has else self._gone_t + dt
            if self._gone_t >= LIGHT_GONE:
                self._lit_box = None                                                          # the photo is gone: the light goes out
                self._empty_t = 0.0
            return
        self._detect()                                                                        # light is out: is the table empty now?
        # Empty = no picture where the photo lay. (The detector's mask can stay 'different' there - the frame, the light and the exposure
        # changed since the empty-table picture - and would keep "Take the photo away" on the screen for ever.)
        no_picture = self._photo_box is None or not has_art(self.board, self._photo_box, min_std=6.0)
        if no_picture or self._photo_gone():
            self._empty_t += dt
            if self._empty_t >= EMPTY_SECONDS:
                self._set_phase("show", app)
        else:
            self._empty_t = 0.0

    def _box_short(self):
        b = np.asarray(self._lit_box, float)
        return min(math.hypot(*(b[1] - b[0])), math.hypot(*(b[2] - b[1])))

    def _light_window(self, board):
        """((x0, y0), blurred gray picture) of the photo's surroundings (the box grown by half its short side)."""
        short = self._box_short()
        h, w = board.shape[:2]
        x0, y0 = np.maximum((self._lit_box.min(axis=0) - 0.5 * short).astype(int), 0)
        x1, y1 = np.minimum((self._lit_box.max(axis=0) + 0.5 * short).astype(int), (w - 1, h - 1))
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        return (int(x0), int(y0)), cv2.GaussianBlur(cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)[y0:y1 + 1, x0:x1 + 1], (5, 5), 0)

    def _spot_error(self):
        """Where does our white light really lie, compared with the photo? (ex, ey) in board pixels, None = cannot tell.
        Only what the light ADDED is looked at (the picture before the light is subtracted), its outline is compared with the outline the light should have."""
        got = self._light_window(self.board)
        if got is None:
            return None
        (x0, y0), g = got
        ref = self._lit_ref
        if ref is None or ref[0] != (x0, y0) or ref[1].shape != g.shape:
            return None
        g = cv2.subtract(g, ref[1])
        if int(g.max()) < 40:
            return None                                       # (no light seen yet / too weak to measure)
        thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cnts, _ = cv2.findContours((g > thr).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        bx, by, bw_, bh_ = cv2.boundingRect(c)
        if bx <= 1 or by <= 1 or bx + bw_ >= g.shape[1] - 1 or by + bh_ >= g.shape[0] - 1:
            return None                                       # reaches the edge of the window: do not trust
        box = np.asarray(self._lit_box, float)
        short = self._box_short()
        long_ = max(math.hypot(*(box[1] - box[0])), math.hypot(*(box[2] - box[1])))
        inset = max(3.0, mscreens.SPOT_INSET * short)
        expect = max(long_ - 2 * inset, 1.0) * max(short - 2 * inset, 1.0)
        filled = np.zeros(g.shape, np.uint8)
        cv2.drawContours(filled, [c], -1, 255, thickness=cv2.FILLED)
        if not (0.6 * expect < float(cv2.countNonZero(filled)) < 1.6 * expect):
            return None
        self._lit_seen_try = order_box(cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32) + np.array([x0, y0], np.float32))
        cq = box.mean(axis=0)
        k = max(0.5, 1.0 - 2.0 * inset / max(short, 1.0))
        quad = cq + (box - cq) * k                            # the box, shrunk as we draw the light
        rl, rt = quad.min(axis=0) - (x0, y0)
        rr = quad[:, 0].max() - x0
        return np.array([((bx - rl) + (bx + bw_ - rr)) / 2.0, by - rt])     # left/right edges -> horizontal, top edge -> vertical error

    def _aim(self, app):
        """Move the light a bit towards the photo when it does not lie on it (like the card light of the Classification module)."""
        err = self._spot_error()
        if err is None:
            return
        n = math.hypot(*err)
        if n <= 2.0:
            self._settled = True
            self._lit_seen = getattr(self, "_lit_seen_try", None)
            self._save_offset(app)
            print(f"[oil painting] the light lies on the photo (off by {err[0]:+.0f}, {err[1]:+.0f} px)")
            return
        lim = 0.2 * self._box_short()
        self._spot_off = np.clip(self._spot_off + 0.8 * np.clip(err, -20.0, 20.0), -lim, lim)
        self._aim_tries += 1
        self._light_t = 0.6                                   # (the camera sees the moved light a moment later: look again then)
        print(f"[oil painting] the light landed ({err[0]:+.0f}, {err[1]:+.0f}) px beside the photo -> correction now ({self._spot_off[0]:+.0f}, {self._spot_off[1]:+.0f}) px")

    def _save_offset(self, app):
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            (self.data_dir / "light_offset.json").write_text(json.dumps(
                {"H": np.asarray(app.calib.H).tolist(), "off": [float(self._spot_off[0]), float(self._spot_off[1])]}), encoding="utf-8")
        except (OSError, TypeError, ValueError) as e:
            print(f"[oil painting] could not save the light correction: {e}")

    def _norm(self, img, excl=None):
        """Brightness-independent view of the table (used for finding the photo).

        Every pixel is divided by the blurred picture around it. A webcam that changes exposure / white balance
        by itself, a projector hot spot or a soft shadow then cancels out; a photo (small, with its own colors)
        stays. Without this the whole table differs from the empty-table picture and is taken for a giant photo.
        excl = mask (255 = photo): these pixels are left out of the blur, otherwise a dark photo would make the
        table around it look brighter (a halo that is taken for part of the photo)."""
        h, w = img.shape[:2]
        y0 = int(opt("HUD_FRAC") * h)
        low = img[y0:].astype(np.float32)
        wt = np.ones(low.shape[:2], np.float32) if excl is None else (1.0 - excl[y0:] / 255.0).astype(np.float32)
        sz = (w // 4, low.shape[0] // 4)
        small = cv2.resize(low * wt[..., None], sz, interpolation=cv2.INTER_AREA)
        wsmall = cv2.resize(wt, sz, interpolation=cv2.INTER_AREA)
        pad = sz[0] // 4
        border = lambda a: cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        sigma = 0.15 * sz[0]
        num = cv2.GaussianBlur(border(small), (0, 0), sigma)[pad:-pad, pad:-pad]
        den = cv2.GaussianBlur(border(wsmall), (0, 0), sigma)[pad:-pad, pad:-pad]
        blur = cv2.resize(num / np.maximum(den, 0.05)[..., None], (w, low.shape[0]), interpolation=cv2.INTER_LINEAR)
        out = np.full(img.shape, 128, np.float32)           # button area: constant (it is ignored anyway)
        out[y0:] = np.clip(low / (blur + 8.0) * 128.0, 0, 255)
        return out.astype(np.uint8)

    def _detect(self):
        """Photos on the table: first look with the plain brightness-independent view, then again with the
        found photo left out of the blur (sharper outline). Works on a half-size picture (speed); the
        results are scaled back to board pixels."""
        h, w = self.board.shape[:2]
        half = (w // 2, h // 2)
        board = cv2.resize(self.board, half, interpolation=cv2.INTER_AREA)
        if self._ref_norm is None or self._ref_norm[0] != self.reference.shape:
            ref = cv2.resize(self.reference, half, interpolation=cv2.INTER_AREA)
            self._ref_norm = (self.reference.shape, ref, self._norm(ref))
        _, ref, ref_norm = self._ref_norm
        cards, mask = detect_cards(self._norm(board), ref_norm, return_mask=True, exposure="global", refine=None, min_diff=OIL_MIN_DIFF, otsu_scale=OIL_OTSU_SCALE)
        if cards:
            excl = cv2.dilate(mask, np.ones((31, 31), np.uint8))
            cards, mask = detect_cards(self._norm(board, excl), self._norm(ref, excl), return_mask=True, exposure="global", refine=None, min_diff=OIL_MIN_DIFF, otsu_scale=OIL_OTSU_SCALE)
        self._mask = mask
        for c in cards:                                     # back to board pixels
            c.box = c.box * 2.0
            c.center = (c.center[0] * 2.0, c.center[1] * 2.0)
            c.size = (c.size[0] * 2.0, c.size[1] * 2.0)
            c.area *= 4.0
        return cards

    def _photo_gone(self):
        """True when the place where the photo lay is empty again. Only that place is checked, so a stale spot
        elsewhere in the empty-table picture (e.g. an arm that was there when it was taken) does not matter."""
        if self._photo_box is None or self._mask is None:
            return not self.cards
        box = self._photo_box.astype(np.float32)
        c = box.mean(axis=0)
        poly = ((box - c) * 0.8 + c) / 2.0                  # shrunk to 80 %, half-size like the mask
        fp = np.zeros(self._mask.shape[:2], np.uint8)
        cv2.fillPoly(fp, [poly.astype(np.int32)], 255)
        n = int((fp > 0).sum())
        if n < 50:
            return not self.cards
        return float((self._mask[fp > 0] > 0).mean()) < 0.15

    def _paint_photo(self, app):
        c = self.photo
        self._photo_box = c.box.copy()
        lit = self._lit_seen
        if lit is not None:                                  # (only what is lit AND belongs to the photo: no table beside it)
            try:
                area, inter = cv2.intersectConvexConvex(np.asarray(c.box, np.float32), np.asarray(lit, np.float32))
                if area > 0.5 * cv2.contourArea(np.asarray(lit, np.float32)):
                    lit = order_box(cv2.boxPoints(cv2.minAreaRect(inter.reshape(-1, 2))).astype(np.float32))
            except cv2.error:
                pass
        if lit is not None:                                  # the light lies on the photo: the painting is made from exactly the lit patch
            raw = self._crop_hires(app, SimpleNamespace(box=lit))
            self.source = crop_inner(raw, CROP_INNER_LIT)
            print("[oil painting] painting made from the lit patch")
        else:
            raw = self._crop_hires(app, c)
            self.source = crop_inner(raw, CROP_INNER)
        self._repaint()
        try:                                                # saving must never stop the program
            self.folder = dataset.save_capture(self.data_dir, self.frame, self.board, self.reference,
                                               self._overlay_image(), self.source, raw, self.result,
                                               app.calib, styles.STROKE_LEVELS[self.stroke][0], styles.COLOR_GRADES[self.color])
            print(f"[oil painting] saved to {self.folder}")
        except Exception as e:
            self.folder = None
            print(f"[oil painting] could not save: {e}")

    def _crop_hires(self, app, card):
        """Cut the photo out of the ORIGINAL camera frame (not the 1280x720 board): the board is re-built at the
        camera's full resolution and the photo's corners are scaled to it, so the photo keeps all its detail."""
        try:
            fh, fw = self.frame.shape[:2]
            bh, bw = self.board.shape[:2]
            if fw > bw:
                hi = rectify(self.frame, app.calib.H, size=(fw, fh))
                box = card.box.astype(np.float32) * np.array([fw / bw, fh / bh], np.float32)
                return crop_raw(hi, SimpleNamespace(box=box))
        except Exception as e:
            print(f"[oil painting] full-resolution crop failed, using the board: {e}")
        return crop_raw(self.board, card)

    def _repaint(self):
        """Paint the stored photo with the current stroke / color."""
        if self.source is None or cv2 is None:
            return
        self.result = styles.paint(self.source, self.stroke, self.color, PAINT_SIDE, upscale=True)   # large: saved as is
        shown = self.result
        if max(shown.shape[:2]) > SHOW_SIDE:                # smaller copy for the table
            k = SHOW_SIDE / max(shown.shape[:2])
            shown = cv2.resize(shown, (int(shown.shape[1] * k), int(shown.shape[0] * k)), interpolation=cv2.INTER_AREA)
        shown = projector_look(shown)                       # pre-compensated for the veil; the saved file stays as painted
        rgb = cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)
        self.surface = pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")
        if self.folder is not None:                         # same capture, new look: keep the file up to date
            try:
                dataset.update_painting(self.folder, self.result, styles.STROKE_LEVELS[self.stroke][0], styles.COLOR_GRADES[self.color])
            except Exception as e:
                print(f"[oil painting] could not update the saved painting: {e}")

    def _overlay_image(self):
        img = self.board.copy()
        for c in self.cards:
            cv2.polylines(img, [c.box.astype(np.int32)], True, (0, 0, 255) if c.flags else (255, 170, 60), 3)
        return img

    # --- header hint ---------------------------------------------------------------
    def screen_title(self, app):
        """Top right of the header: what is happening."""
        if self.reference is None or self._ref_countdown > 0:
            return "Empty table"
        return {"place": "Place a photo", "lighting": "Painting ...", "ready": "Painting ready", "show": "Your painting"}.get(self.phase, self.title)

    def hint(self, app):
        """(text, mode) for the second header line."""
        if cv2 is None:
            return "OpenCV missing", "warn"
        if not app.calib.ok:
            return "Calibrate first (key 2)", "warn"
        if not app.camera.is_on:
            return "Cam OFF", "warn"
        if self._ref_countdown > 0:
            return f"Clear the table: reference in {math.ceil(self._ref_countdown)}", "blink"
        if self.reference is None:
            return "Waiting for the camera ...", "info"
        if self._note[0] and time.time() < self._note[1]:
            return self._note[0], "info"
        if self.phase == "show":
            return "Your painting: hold a hand on NEW for another photo", "info"
        if self.phase == "ready":
            return "Take the photo away: your painting is ready", "blink"
        if self._odd_t >= ODD_SECONDS:
            return "Table looks different: camera moved? Clear the table, check the camera, press NEW", "blink"
        if len(self.cards) > 1:
            return "One photo at a time", "warn"
        if not self.cards:
            return "Place your photo in the center", "blink"
        flags = self.cards[0].flags
        if "touches_edge" in flags:
            return "Hands on the table? Only the photo, in the center", "warn"
        if "touches_hud" in flags:
            return "Photo too high: keep it below the buttons", "warn"
        if "too_big" in flags:
            return "Photo too big for the table", "warn"
        if "irregular" in flags:
            return "Unclear shape: flatten the photo", "warn"
        if not self.tracker.stable:
            return "Hold still ...", "info"
        return "Painting ...", "info"

    # --- drawing -----------------------------------------------------------------
    def draw(self, surf, app):
        w, h = surf.get_size()
        hud_y = round(opt("HUD_FRAC") * h)
        draw_lower_bg(surf, mscreens.LOWER_COLOR, divider=mscreens.DIVIDER_COLOR)     # dark navy table, no center line in this module
        area = pygame.Rect(0, hud_y, w, h - hud_y)
        if self._lit_box is not None and self.phase in ("lighting", "ready") and self.board is not None:
            self._draw_light(surf)                                                                            # white light on the photo
        if self.phase == "show" and self.surface is not None:
            self._draw_painting(surf, area, h)
        elif self.phase == "place":
            self._draw_frame(surf, app, area, h)

    def _draw_painting(self, surf, area, h):
        m = round(h * 0.015)
        box = area.inflate(-2 * m, -2 * m)
        sw, sh = self.surface.get_size()
        s = min(box.w / sw, box.h / sh)
        size = (max(int(sw * s), 1), max(int(sh * s), 1))
        scaled = pygame.transform.smoothscale(self.surface, size)
        mask = pygame.Surface(size, pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=round(h * 0.035))
        out = scaled.convert_alpha()
        out.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        surf.blit(out, out.get_rect(center=box.center))

    def _draw_frame(self, surf, app, area, h):
        """Dashed rounded frame in the middle: 'put the photo here'."""
        rect = pygame.Rect(0, 0, round(area.w * 0.52), round(area.h * 0.78))
        rect.center = area.center
        r = round(h * 0.05)
        dash, gap, wd = round(h * 0.035), round(h * 0.022), max(3, round(h * 0.004))
        # corners as arcs, straight parts dashed
        for cx, cy, a0 in ((rect.left + r, rect.top + r, math.pi / 2), (rect.right - r, rect.top + r, 0.0),
                           (rect.right - r, rect.bottom - r, -math.pi / 2), (rect.left + r, rect.bottom - r, math.pi)):
            pygame.draw.arc(surf, DASH_COLOR, pygame.Rect(cx - r, cy - r, 2 * r, 2 * r), a0, a0 + math.pi / 2, wd)
        for (x0, y0), (x1, y1) in (((rect.left + r, rect.top), (rect.right - r, rect.top)),
                                   ((rect.left + r, rect.bottom), (rect.right - r, rect.bottom)),
                                   ((rect.left, rect.top + r), (rect.left, rect.bottom - r)),
                                   ((rect.right, rect.top + r), (rect.right, rect.bottom - r))):
            length = math.hypot(x1 - x0, y1 - y0)
            n = max(int(length // (dash + gap)), 1)
            step = length / n
            ux, uy = (x1 - x0) / length, (y1 - y0) / length
            for i in range(n):
                a = i * step + gap / 2
                b = min(a + dash, (i + 1) * step - gap / 2)
                pygame.draw.line(surf, DASH_COLOR, (x0 + ux * a, y0 + uy * a), (x0 + ux * b, y0 + uy * b), wd)
        if not self.cards:
            font = app.board.font(h * 0.04)
            t = font.render("Place your photo here", True, DASH_COLOR)
            surf.blit(t, t.get_rect(center=rect.center))

    # --- laptop preview ------------------------------------------------------------
    def _show_preview(self, app):
        if self.board is None:
            return
        try:
            img = self.board.copy()
            if self.show_mask and self._mask is not None:
                m = cv2.resize(self._mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                img = cv2.addWeighted(img, 0.35, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), 0.65, 0)
            for c in self.cards:
                col = (0, 0, 255) if c.flags else (255, 170, 60)
                cv2.polylines(img, [c.box.astype(np.int32)], True, col, 3)
                if c.flags:                                   # say WHY a photo is red
                    cv2.putText(img, ",".join(c.flags), (int(c.center[0]) - 90, int(c.center[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
            if self._mask is not None and not self.show_mask:     # always: a small picture of what the detector sees (bottom right)
                mw = img.shape[1] // 3
                mh = int(self._mask.shape[0] * mw / self._mask.shape[1])
                small = cv2.cvtColor(cv2.resize(self._mask, (mw, mh), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
                cv2.rectangle(small, (0, 0), (mw - 1, mh - 1), (0, 255, 255), 2)
                img[img.shape[0] - mh - 8:img.shape[0] - 8, img.shape[1] - mw - 8:img.shape[1] - 8] = small
            if self.result is not None:
                r = self.result
                s = 300 / max(r.shape[:2])
                r = cv2.resize(r, None, fx=s, fy=s)
                img[10:10 + r.shape[0], img.shape[1] - 10 - r.shape[1]:img.shape[1] - 10] = r
            cv2.imshow(PREVIEW_WINDOW, img)
            k = cv2.waitKey(1) & 0xFF
            ch = {ord("b"): "b", ord("n"): "n", ord("t"): "t", ord("c"): "c", ord("d"): "d"}.get(k)
            if ch:
                self.key(ch, app)
        except cv2.error:
            self._preview_on = False
            print("[oil painting] preview window not available (install opencv-contrib-python)")
