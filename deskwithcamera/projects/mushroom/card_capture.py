"""Classification module: teach the computer with cards, then test it with a new card.

Step 1  "teach me":  put NEGATIVE cards on the left, POSITIVE cards on the right (completely inside their half, not
                     touching). Wait until the header says "Ready", then hold a hand on LEARN.
Clear the table:     the cards are saved (data/sessions/...); "Take the teaching cards away". The model already starts
                     learning in the background.
Learning:            when the table is empty: "Learning ..." with a moving bar until the model is ready (it learns from the
                     cards and from the saved sessions, see LEARN_USE_SAVED in settings.py).
Step 2  "test":      put a card to test on the table: a colored ring and a label say "negative" (red) or "positive" (blue)
                     with the confidence. AGAIN = teach from the start.

Before: calibrate (key 2). The empty-table picture is taken by itself a few seconds after the module starts.
Buttons (hold a hand on them): HOME, RESET (look at the table again), LEARN / AGAIN
Keys work in the projection window AND in the camera preview window on the laptop:
    B = new empty-table picture   S = only save the cards   L = learn   A = again   D = show/hide the detector's mask
    (ESC / C / Tab are handled by the app)
"""
import json
import math
import time

import numpy as np
import pygame

from core import config
from core.buttons import ROW_Y, ButtonSpec, row_center
from core.module import Module
from core.opts import opt
from projects.mushroom import settings as cfg
from projects.mushroom.cards import Card, StabilityTracker, _keep_lit, clean_reference, art_std, detect_cards, has_art, order_box, rectify
from projects.mushroom import screens
from projects.mushroom.cards import crop_inner, crop_raw, letterbox
from projects.mushroom.dataset import load_cards, save_session
from projects.mushroom.learner import Learner
from projects.mushroom.plus_minus_split import LABELS

try:
    import cv2
except ImportError:
    cv2 = None

PREVIEW_WINDOW = "Card capture   (B = empty table, S = save, L = learn, A = again, D = mask, G = detection dump)"
COLORS = {"+": (60, 120, 255), "-": (255, 170, 60)}          # BGR: + orange-red, - blue
BAD = (0, 0, 255)


REF_DELAY = 3.0              # seconds after the module starts until the empty-table picture is taken
RESET_DELAY = 2.5            # ... after RESET
LEARN_LATCH = 8.0            # LEARN stays usable this long after the table was 'Ready' (the arm on its way to the button disturbs the picture)
HAND_GRACE = 2.5             # a huge / irregular blob (hand, arm, shadow) shorter than this is ignored: the last result stays
UNEXPLAINED_SECONDS = 8.0     # a patch of table differs from the empty-table picture, no card explains it, no hand is on a button: it becomes 'empty table'
STALE_SECONDS = 6.0          # most of the table looks 'changed' for this long: take a new empty-table picture by itself
CARD_SPOT = getattr(cfg, "CARD_SPOT", True)              # project white light onto every recognized card (key W switches it)
SPOT_SETTLE = getattr(cfg, "SPOT_SETTLE", 0.7)           # seconds the light must be on before a card is saved / classified (projector + camera delay)
SPOT_MISS_FRAMES = getattr(cfg, "SPOT_MISS_FRAMES", 15)  # the card must be missing this many frames in a row before its light goes out
CARD_Z_FRAC = getattr(cfg, "CARD_Z_FRAC", 0.06)           # card thickness as a fraction of its short side (the light must hit the card's TOP)
CAM_FOCAL_FRAC = getattr(cfg, "CAM_FOCAL_FRAC", 0.8)       # camera focal length as a fraction of the picture width (typical webcam), for the camera position
AUTO_ALIGN = getattr(cfg, "AUTO_ALIGN", False)           # True: when the module starts, show 8 white test squares and measure where our light lands. Off (like Oil painting): the light is corrected by itself on every card; key M still measures once
ALIGN_SETTLE = 1.4           # seconds the test squares are shown before the camera looks (projector + camera delay)
ALIGN_FRAMES = 8             # camera frames that are averaged
ALIGN_DOT = 0.045            # side of a test square (x board width)
ALIGN_MAX_ERR = 10.0         # board pixels: the squares must fit an affine map this well, otherwise the measurement is not trusted
SPOT_INSET_FRAC = getattr(cfg, "SPOT_INSET", 0.03)       # (same as screens.SPOT_INSET: how much smaller than the card the light is)
SPOT_LEVEL_MIN = 120          # a light that washes out the card's picture (glare) is dimmed step by step, but not below this gray
SPOT_LEVEL_STEP = 25
SPOT_ART_STD = 5.0          # picture check under the light: the middle of the card must vary at least this much (std of gray); was 10 = too much for pale pictures
SPOT_CLIP = 245              # gray from which a pixel counts as clipped (pure white in the camera)
SPOT_CLIP_FRAC = 0.08        # more than this share of the face clipped = the light is too strong for this card (pale picture): dim it
SPOT_WASHED = 222            # the card's face in its light is brighter than this (mean gray) = washed out
SPOT_GRACE = 1.0             # seconds after the light went on before the card under it is checked (the picture changes while it lights up)
SPOT_MOVED = 0.45            # the card under its light looks this different (pattern only, brightness is ignored) from when it was lit = pushed / replaced
SPOT_MARGIN = 0.25           # the detector ignores the light's surroundings: card box grown by this fraction of its short side


def _box_dims(box):
    """(long side, short side) of a 4-corner box."""
    b = np.asarray(box, dtype=float)
    a, c = float(np.linalg.norm(b[1] - b[0])), float(np.linalg.norm(b[2] - b[1]))
    return max(a, c), min(a, c)


class CardCapture(Module):
    title = "Card capture"
    area = "Classification"
    menu_label = "Classification"
    menu_caption = "Teach and test cards"

    def __init__(self):
        self.learner = Learner()
        self.reset()
        self._preview_on = config.CAMERA_PREVIEW
        self.data_dir = cfg.DATA_DIR

    def reset(self):
        self.reference = None
        self._ref_H = None
        self._ref_frames = []
        self._ref_pending = 0
        self._ref_countdown = 0.0        # > 0: seconds until the reference is taken (hands away!)
        self._hand = False               # a hand / arm / shadow is in the picture right now
        self._hand_t = 0.0
        self._good = None                # (time, frame, board, cards) of the last moment the cards were ready to be learned
        self.cards = []
        self.tracker = StabilityTracker()
        self.board = None
        self.frame = None
        self.msg, self.msg_until = "", 0.0
        self.last_saved = None
        self.mask = None
        self.show_mask = False
        self.phase = "learn"             # learn (step 1) | clear (take the cards away) | learning | test (step 2)
        self._phase_t = 0.0              # seconds in the current phase
        self.n_train = (0, 0)            # (negative, positive) cards the model learns from
        self._clear_t = 0.0              # seconds the table has been empty in the 'clear' phase
        self._results = []               # [(center, side, confidence)] classified cards (step 2)
        self.ring_shift = tuple(cfg.RING_SHIFT_PX)       # see settings.py (keys 4 6 8 2 nudge it)
        self._ignore = None              # board-size picture: where WE project rings / labels in step 2 (not part of a card)
        self.card_size = None            # (long, short) side of a teaching card in board pixels (median)
        self._stale_t = 0.0              # seconds the detector has seen 'most of the table changed' (the empty-table picture is stale)
        self.spots_on = CARD_SPOT
        self._spot_off = np.zeros(2)     # measured: our white light lands this far (board pixels) beside the card (the card's top is higher than the table)
        self._spot_off_t = 0.0
        self._off_dirty = False          # the card-light correction changed and is not saved yet
        self._calH = None                # calibration matrix of the running session (for saving)
        self._n_lit = 0                  # number of lights on at the last frame (when it changes, the buttons learn their empty look again)
        self._cam = None                 # (key, nadir (x, y) in board px, camera height in board px): where the camera stands, from the calibration
        self._M = None                   # measured map "where we draw -> where the camera sees it" (2x3, board pixels), None = not measured
        self._align = None               # running alignment measurement
        self._want_align = False         # set in on_enter: only when there is no saved measurement for this calibration (or key M)
        self._dead = []                  # lights that just went out: (center, size, until)
        self._spots = []                 # white lights on the cards: [{"box", "center", "t_on", "miss"}] (board pixels, as the camera saw the card)

    # --- lifecycle --------------------------------------------------------
    def on_enter(self, app):
        app.panel.request_capture()  # one quick picture of the empty buttons (the table must be clear)
        self.reset()                 # exposure / lighting may have changed: take a new reference
        self._ref_countdown = REF_DELAY
        self._load_align(app)

    def on_exit(self, app):
        if cv2 is not None and self._preview_on:
            try:
                cv2.destroyWindow(PREVIEW_WINDOW)
            except cv2.error:
                pass

    def handle_event(self, event, app):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_b:
                self.key("b", app)
            elif event.key == pygame.K_s:
                self.key("s", app)
            elif event.key == pygame.K_d:
                self.key("d", app)
            elif event.key == pygame.K_l:
                self.key("l", app)
            elif event.key == pygame.K_a:
                self.key("a", app)
            elif event.key == pygame.K_w:
                self.key("w", app)
            elif event.key == pygame.K_m:
                self.key("m", app)
            elif event.key == pygame.K_g:
                self.key("g", app)
            else:
                ch = {pygame.K_4: "4", pygame.K_6: "6", pygame.K_8: "8", pygame.K_2: "2", pygame.K_5: "5", pygame.K_KP4: "4",
                      pygame.K_KP6: "6", pygame.K_KP8: "8", pygame.K_KP2: "2", pygame.K_KP5: "5"}.get(event.key)
                if ch:
                    self.key(ch, app)

    def key(self, ch, app):
        if ch in ("4", "6", "8", "2", "5"):                      # nudge the ring onto the card (numpad layout), 5 = no shift
            dx, dy = self.ring_shift
            dx, dy = {"4": (dx - 3, dy), "6": (dx + 3, dy), "8": (dx, dy - 3), "2": (dx, dy + 3), "5": (0, 0)}[ch]
            self.ring_shift = (dx, dy)
            print(f"[ring] shift now ({dx}, {dy}) board pixels  -> to keep it: RING_SHIFT_PX = ({dx}, {dy}) in settings.py")
        elif ch == "w":                                          # white light on the cards on / off (to compare)
            self.spots_on = not self.spots_on
            self._spots = []
            self.say("White light on the cards: " + ("ON" if self.spots_on else "OFF"), 2.5)
        elif ch == "b":
            self._spots = []
            self._ref_countdown = 0.0
            self._ref_frames, self._ref_pending = [], cfg.REFERENCE_FRAMES
            self.cards = []
            self.tracker.reset()
        elif ch == "m" and cv2 is not None and self._align is None:
            self._spots = []
            self._want_align = False
            self._align = {"t0": time.time(), "frames": [], "dots": self._align_dots()}
            self.cards = []
            self.tracker.reset()
            app.refresh_buttons()
        elif ch == "s":
            self.save(app)
        elif ch == "d":
            self.show_mask = not self.show_mask
        elif ch == "g":
            self._dump_detection()
        elif ch == "l" and self.phase == "learn":
            self.start_learning(app)
        elif ch == "a" and self.phase == "test":
            self.again(app)

    # --- buttons -----------------------------------------------------------
    def buttons(self, app):
        if self.phase in ("clear", "learning"):
            return []
        if self.phase == "test":
            return [ButtonSpec("again", "AGAIN", lambda app: self.again(app), self._again_slot(), alt_labels=("LEARN",))]
        return [
            ButtonSpec("learn", "LEARN", lambda app: self.start_learning(app), "right", enabled=lambda app: self.can_learn()),
            ButtonSpec("reset", "RESET", lambda app: self.reset_reference(), "right2"),
        ]

    def _set_phase(self, phase, app):
        self.phase, self._phase_t = phase, 0.0
        if phase in ("learning", "test"):
            self._spots = []                                      # (a new screen: the cards get their light again, when they are recognized)
        app.refresh_buttons()

    def reset_reference(self):
        """RESET: forget the cards found so far and look at the table again.

        The empty-table picture is KEPT, so cards that are already lying on the table are found again
        right away (no need to clear the table). Only if there is no empty-table picture yet, a new one
        is taken (clear the table first). Key B always takes a new empty-table picture."""
        print(f"[reset] RESET pressed ({time.strftime('%H:%M:%S')}), {len(self._spots)} light(s) on")      # (to find out what presses it by itself)
        if self.reference is not None and self.phase in ("learn", "test") and self.mask is not None:
            self._heal_unexplained(0.0, None, list(self.cards), force=True)      # what differs from the empty table and is no card: empty table now
        self.cards = []
        self._hand, self._hand_t = False, 0.0
        self._good = None
        self.tracker.reset()
        if self.reference is not None:
            self.say("Looking at the table again ...", 2.0)
            return
        self._ref_frames, self._ref_pending = [], 0
        self._ref_countdown = RESET_DELAY

    # --- per frame -----------------------------------------------------------
    def update(self, dt, app):
        self._phase_t += dt
        self._exp_unstable = bool(getattr(app.panel, "exposure_unstable", lambda: False)()
                                  or getattr(app.camera, "dipping", lambda seconds=3.0: False)(2.5))     # the camera picture got much darker / brighter a moment ago
        if self.phase in ("clear", "learning"):
            self._poll_learning(app)
        if cv2 is None or not app.calib.ok:
            return
        frame = app.camera.latest()
        if frame is None:
            return
        if self._ref_countdown > 0:
            self._ref_countdown -= dt
            if self._ref_countdown <= 0:
                if self._want_align and cv2 is not None:
                    self._want_align = False
                    self._align = {"t0": time.time(), "frames": [], "dots": self._align_dots()}
                    app.refresh_buttons()                 # the squares change the picture: the buttons must not take that for a hand
                else:
                    self.key("b", app)
        if app.panel.busy():                 # a hand is on a button: keep the last picture (cards, board) until it leaves
            if self._good is not None:       # ... and keep the last ready picture valid as long as the hand stays on the button
                self._good = (time.time(),) + self._good[1:]
            return
        self.frame = frame
        if self._ref_H is not None and not np.allclose(self._ref_H, app.calib.H):
            self.reference = None                         # calibration changed -> old reference is invalid
        self.board = rectify(frame, app.calib.H)
        self._camera_model(app)
        self._calH = np.asarray(app.calib.H, float)
        if len(self._spots) != self._n_lit:               # a light went on/off: the glow beside a button changes, the button must not take that for a hand
            self._n_lit = len(self._spots)
            app.refresh_buttons()
        if self._align is not None:                       # measuring where our light lands (table must be clear)
            self._run_align(app)
            if self._preview_on:
                self._show_preview(app)
            return

        if self._ref_pending or self._ref_countdown > 0:
            self._spots = []                              # the empty-table picture must be taken without our white light
        if self._ref_pending:
            self._ref_frames.append(self.board)
            self._ref_pending -= 1
            if self._ref_pending == 0:
                ref = np.median(np.array(self._ref_frames), axis=0).astype(np.uint8)
                self.reference, n_there = clean_reference(ref)      # cards that already lie on the table are not 'empty table'
                if n_there:
                    self.say(f"{n_there} card(s) were already on the table", 3.0)
                self._ref_H = app.calib.H.copy()
                self._ref_frames = []
        elif self.reference is not None and self.phase != "learning":
            ign = self._ignore if self.phase == "test" else None
            lit_area = self._spot_mask()                  # cards that already have their light: they are tracked by the light, not by the detector
            if lit_area is not None:                      # (the white patch next to a card must never be taken for part of the card)
                ign = lit_area if ign is None else cv2.bitwise_or(ign, lit_area)
            cards, self.mask = detect_cards(self.board, self.reference, return_mask=True, ignore_mask=ign, table_flag=True,
                                            card_area=self._card_area())
            table_blob = any("table" in c.flags for c in cards)   # the table itself (a half or all of it) 'changed': never a card
            cards = [c for c in cards if "table" not in c.flags]
            cards = self._filter_ghosts(cards)            # (a bright patch without a picture is no card: the light of our own ring / white light)
            cards = [c for c in cards if "too_big" in c.flags or has_art(self.board, c.box, min_std=6.0)]   # a flat patch of empty table (light/exposure changed there) is no card
            self._mark_oversize(cards)                    # a blob much bigger than the cards we already know: no card (hand, sleeve, merged shadow)
            cards = cards + self._spot_cards()            # the lit cards, with the box they had when they were lit
            hud = int(opt("HUD_FRAC") * self.mask.shape[0])
            if table_blob or float((self.mask[hud:] > 0).mean()) > 0.5:         # most of the table 'changed': not cards - the picture of the empty table is stale
                self._stale_t += dt
                if self._stale_t >= STALE_SECONDS and self._ref_countdown <= 0:
                    self._stale_t = 0.0
                    self._ref_countdown = RESET_DELAY
                    self.say("The table looks different (light changed): new empty-table picture - clear the table", 4.0)
            else:
                self._stale_t = 0.0
            self._heal_unexplained(dt, app, cards)
            odd = any("too_big" in c.flags or ("irregular" in c.flags and "touches_hud" not in c.flags) for c in cards)   # not a card: hand, arm, shadow
            # (a card cut by the button zone is NOT a hand: it is reported at once as "Card too high")
            self._hand_t = self._hand_t + dt if odd else 0.0
            grace = HAND_GRACE
            if app.panel.busy():
                grace = 10.0                                  # a hand is holding a button: that is the arm, however long it takes
            elif self._latched():
                grace = 6.0                                   # the cards were ready a moment ago: an arm now is most likely on its way to LEARN
            self._hand = odd and self._hand_t < grace
            if odd and self._hand_t >= HAND_GRACE + 1.5:      # still there long after any hand has gone: a patch of table that differs from the empty-table picture
                self._heal_reference()
            if not self._hand:                            # (while a hand is in view the last result stays)
                self.cards = cards
                self._update_spots()
                self.tracker.update(self.cards)
                if self.phase == "test":
                    self._classify_cards()
                elif self.phase == "clear":
                    self._clear_t = self._clear_t + dt if not self.cards else 0.0
                    if self._clear_t >= 1.0:                      # the table has been empty for a second
                        self._set_phase("learning", app)

        if self.phase == "learn" and self.can_save() and self.enough():
            self._good = (time.time(), self.frame, self.board, list(self.cards))
        elif self.phase == "learn" and self._good is not None and not self._hand and not self.reference is None:
            if self.problems() or len(self.cards) != len(self._good[3]):   # a real change on the table (no arm in view): the old picture is void
                self._good = None

        if self._preview_on:
            self._show_preview(app)

    # --- learn and test -------------------------------------------------------
    def start_learning(self, app):
        """LEARN: save the cards on the table, then let the model learn from them (and the saved sessions)."""
        if self.phase != "learn":
            return
        if not (self.can_save() and self.enough()):
            if not self._latched():
                self.say("Cannot learn yet: " + self.status_text(app)[0])
                return
            _, self.frame, self.board, self.cards = self._good      # the arm disturbs the picture: use the last ready one
        self._good = None
        folder, rows = save_session(self.data_dir, self.frame, self.board, self.reference,
                                    self.overlay_image(), self.cards, app.calib, LABELS)
        self.last_saved = folder
        sizes = np.array([c.size for c in self.cards if not c.flags], dtype=float)
        if len(sizes):                                   # how big a card looks from the camera (used to spot half-seen cards in step 2)
            self.card_size = (float(np.median(sizes[:, 0])), float(np.median(sizes[:, 1])))
        images, labels, _ = load_cards(self.data_dir, None if cfg.LEARN_USE_SAVED else [folder.name])
        n_neg, n_pos = labels.count("safe"), labels.count("poisonous")
        if n_neg < 1 or n_pos < 1:
            self.say("Learning needs cards on BOTH sides: negative (left) and positive (right)", 6.0)
            return
        self.n_train = (n_neg, n_pos)
        print(f"[learn] {n_neg} negative + {n_pos} positive cards, model {cfg.MODEL_ID}")
        self.learner.debug_dir = self.data_dir / "debug"
        self.learner.start(images, labels, cfg.MODEL_ID)          # learns in the background while the cards are taken away
        self._clear_t = 0.0
        self._set_phase("clear", app)

    def _poll_learning(self, app):
        st = self.learner.state
        if st == "ready" and self.phase == "learning" and self._phase_t >= 1.5:   # (at least 1.5 s on this screen)
            if self.learner.note:
                self.say(self.learner.note, 6.0)
            self._results = []
            self.tracker.reset()
            self._set_phase("test", app)
        elif st == "error":
            self.say("Learning failed: " + self.learner.error, 8.0)
            self._set_phase("learn", app)

    def again(self, app):
        """AGAIN: back to step 1 (teach from the start)."""
        self.cards, self._results, self._ignore = [], [], None
        self.tracker.reset()
        app.panel.request_capture()                               # back at the first screen: a new quick picture of the empty buttons
        self._set_phase("learn", app)

    def _board_wh(self):
        if self.board is not None:
            return self.board.shape[1], self.board.shape[0]
        return cfg.BOARD_SIZE

    def _classify_cards(self):
        """Step 2: classify every card once it holds still (and again if it moved)."""
        bw, _ = self._board_wh()
        tol_move = cfg.PREDICT_MOVE_TOL_FRAC * bw
        results = []
        for c in self.cards:
            if self._flags_of(c):
                continue
            hit = [r for r in self._results if math.hypot(r[1][0] - c.center[0], r[1][1] - c.center[1]) <= tol_move
                   and self._size_ok(_box_dims(r[0]))]          # (a result with a wrong size is dropped and looked at again)
            if hit:
                # keep the SIZE of the box from the first look (the projected ring is seen by the camera and would otherwise
                # be taken for part of the card, so the ring would grow a little with every frame) - but let it FOLLOW the
                # card when the card is pushed a little: same size, new place (and turn), softly, ignoring tiny jitter
                box, ctr, side, conf = hit[0]
                if self._size_ok(c.size) and not self._flags_of(c) and \
                        math.hypot(c.center[0] - ctr[0], c.center[1] - ctr[1]) > 3.0:
                    ctr = (ctr[0] + 0.5 * (c.center[0] - ctr[0]), ctr[1] + 0.5 * (c.center[1] - ctr[1]))
                    box = self._follow_box(box, ctr, c.box)
                results.append((box, ctr, side, conf))
            elif self.tracker.stable and self.learner.state == "ready" and self._size_ok(c.size) and self._lit(c) \
                    and not getattr(self, "_exp_unstable", False):       # (not in the dark moment after an exposure jump: the colours would be wrong)
                # (only a card that has the size of the teaching cards: a card that is still being moved or only half
                # seen would get a wrong, tiny ring - and our own ring would then hide the rest of the card)
                crop = letterbox(crop_inner(crop_raw(self.board, c)))
                side, conf = self.learner.classify(crop)
                results.append((c.box, c.center, side, conf))
                self._log_classify(c, crop, side, conf)
        self._results = results

    def _log_classify(self, c, crop, side, conf):
        """Console line + the crop the model saw (data/debug/test_NN.png): to see WHY a card was called positive/negative."""
        self._n_classified = getattr(self, "_n_classified", 0) + 1
        k = self._n_classified % 12
        gray = crop.mean(axis=(0, 1)) if crop is not None and crop.size else (0, 0, 0)
        print(f"[classify] card at ({c.center[0]:.0f}, {c.center[1]:.0f}) -> {side} {conf:.2f} (model score {self.learner.last_score:+.2f}, "
              f"crop colour BGR {gray[0]:.0f}/{gray[1]:.0f}/{gray[2]:.0f}) saved: data/debug/test_{k:02d}.png")
        try:
            d = self.data_dir / "debug"
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"test_{k:02d}.png"), crop)
        except (OSError, cv2.error):
            pass

    @staticmethod
    def _follow_box(old_box, center, cur_box):
        """A box with the size of old_box, around `center`, turned like cur_box (the card as seen right now)."""
        cb = np.asarray(cur_box, float)
        e0, e1 = cb[1] - cb[0], cb[2] - cb[1]
        u = e0 if np.hypot(*e0) >= np.hypot(*e1) else e1
        u = u / max(float(np.hypot(*u)), 1e-6)
        v = np.array([-u[1], u[0]])
        long_, short = _box_dims(old_box)
        c = np.asarray(center, float)
        a, b = u * long_ / 2.0, v * short / 2.0
        return np.array([c - a - b, c + a - b, c + a + b, c - a + b])

    def _size_ok(self, dims, tol=0.35):
        """dims = (long, short) in board pixels. True if it has about the size of the teaching cards (+/- 35 %)."""
        if self.card_size is None:
            return True
        return all(abs(d / s - 1.0) <= tol for d, s in zip(dims, self.card_size))

    # --- saving --------------------------------------------------------------
    def counts(self):
        n = {"+": 0, "-": 0}
        for c in self.cards:
            n[c.side] += 1
        return n

    def _flags_of(self, c):
        """Problems of one card. In step 2 (test) there is no center line, so crossing it is no problem."""
        if self.phase == "test":
            return [f for f in c.flags if f != "crosses_center"]
        return list(c.flags)

    @staticmethod
    def _again_slot():
        """AGAIN sits where LEARN sits (its empty picture is the one of LEARN's place)."""
        return "right"

    def capture_buttons(self, app):
        """The buttons of the first screen, as they look when they can be pressed (LEARN bright): photographed once on the empty table."""
        return [ButtonSpec("learn", "LEARN", lambda a: None, "right"), ButtonSpec("reset", "RESET", lambda a: None, "right2")]

    def problems(self):
        return [f for c in self.cards for f in c.flags]

    def enough(self):
        """At least MIN_TEACH_CARDS cards on each side (step 1)."""
        n = self.counts()
        return min(n["-"], n["+"]) >= cfg.MIN_TEACH_CARDS

    def screen_title(self, app):
        """Top right of the header: the step we are in."""
        return {"learn": "Step 1 · Teach", "clear": "Step 2 · Learn", "learning": "Step 2 · Learn",
                "test": "Step 3 · Test"}.get(self.phase, self.title)

    def can_save(self):
        if self.reference is None or self._hand or not self.tracker.stable or not self.cards or self.problems():
            return False
        return all(self._lit(c) for c in self.cards)           # the camera must see the cards in the white light

    def _latched(self):
        return (self.phase == "learn" and self._good is not None and
                time.time() - self._good[0] < LEARN_LATCH)

    def can_learn(self):
        """LEARN is usable when the cards are ready - and for a few seconds after that, even if the arm on its way to the
        button makes the picture unquiet (hand blob, flickering cards): then the last ready picture is used."""
        return (self.can_save() and self.enough()) or self._latched()

    def save(self, app):
        if not self.can_save():
            self.say("Cannot save yet: " + self.status_text(app)[0])
            return
        folder, rows = save_session(self.data_dir, self.frame, self.board, self.reference,
                                    self.overlay_image(), self.cards, app.calib, LABELS)
        self.last_saved = folder
        self.say(f"Saved {len(rows)} cards")
        print(f"[capture] saved {len(rows)} cards to {folder}")

    def say(self, text, seconds=4.0):
        self.msg, self.msg_until = text, time.time() + seconds

    # --- status line -------------------------------------------------------------
    def status_text(self, app):
        """(text, is_ok)"""
        if cv2 is None:
            return "OpenCV missing", False
        if not app.calib.ok:
            return "Calibrate first (key 2)", False
        if not app.camera.is_on:
            return "Cam OFF", False
        if self._align is not None:
            return "Aligning the light: keep the table clear ...", True
        if self.phase == "learning":
            return "Learning ...", True
        if self.phase == "clear":
            return "Take the teaching cards away - learning starts when the table is empty", True
        if self._ref_countdown > 0:
            return f"Clear the table: reference in {math.ceil(self._ref_countdown)}", True
        if self._ref_pending:
            return "Taking reference ...", True
        if self.reference is None:
            return "Waiting for the camera ...", True
        if self._latched() and (self._hand or not self.can_save()) and (self._hand or not self.problems()):
            return "Ready: hold your hand on LEARN", True
        if self._hand:
            return "Hand in view ...", True
        probs = self.problems()
        if self.phase == "test":
            probs = [p for p in probs if p != "crosses_center"]       # no center line in step 2
        if "crosses_center" in probs:
            return "Card on the center line", False
        if "touches_hud" in probs:
            return "Card too high: keep below the line", False
        if "too_big" in probs:
            return "Cards touching? move them apart", False
        if "irregular" in probs:
            return "Unclear shape: move cards apart", False
        if self.phase == "test":
            if not self.cards:
                return "Step 3 of 3: put a card to test - positive or negative?", True
            if not self.tracker.stable:
                return "Hold still ...", True
            if not all(self._lit(c) for c in self.cards if not self._flags_of(c)):
                return "Lighting the card ...", True
            return "Put another card to test, or hold a hand on AGAIN", True
        if not self.cards:
            return "Step 1 of 3: teach me - negative cards left, positive cards right", True
        if not self.enough():
            n = self.counts()
            return f"Step 1 of 3: add cards - {cfg.MIN_TEACH_CARDS} per side needed (now {n['-']} / {n['+']})", True
        if not self.tracker.stable:
            return "Hold still ...", True
        if not all(self._lit(c) for c in self.cards):
            return "Lighting the cards ...", True
        return "Ready: hold your hand on LEARN", True

    def hint(self, app):
        """(text, mode) for the second header line."""
        if time.time() < self.msg_until:
            return self.msg, "info"
        text, ok = self.status_text(app)
        if not ok:
            return text, "warn"
        if text.startswith(("Ready", "Clear the table", "Step", "Take the teaching")):
            return text, "blink"                # needs the user to act
        return text, "info"

    # --- automatic alignment of our light ----------------------------------------------------
    # The projector and the camera never agree to the pixel (the calibration only knows the frame). So when the module starts,
    # a few white squares are projected on the empty table, the camera finds them, and from where they really appear we
    # compute how everything we project (rings, labels, white light) has to be moved to land where we want it.
    def _align_dots(self):
        bw, bh = self._board_wh()
        hud = int(opt("HUD_FRAC") * bh)
        xs = [0.14, 0.38, 0.62, 0.86]
        ys = [hud + 0.28 * (bh - hud), hud + 0.72 * (bh - hud)]
        return [(x * bw, y) for y in ys for x in xs]

    def _run_align(self, app):
        a = self._align
        if time.time() - a["t0"] < ALIGN_SETTLE:
            return
        a["frames"].append(cv2.cvtColor(self.board, cv2.COLOR_BGR2GRAY))
        if len(a["frames"]) >= ALIGN_FRAMES:
            self._finish_align(app)

    def _finish_align(self, app=None):
        a, self._align = self._align, None
        gray = np.median(np.array(a["frames"]), axis=0).astype(np.uint8)
        bw, bh = self._board_wh()
        hud = int(opt("HUD_FRAC") * bh)
        g = cv2.GaussianBlur(gray, (5, 5), 0)
        g[:hud + 4] = 0                                           # buttons / header: not ours to measure
        thr, _ = cv2.threshold(g[hud + 4:], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        n, _, stats, cent = cv2.connectedComponentsWithStats((g > max(60, thr)).astype(np.uint8))
        side = ALIGN_DOT * bw
        blobs = [cent[i] for i in range(1, n) if 0.4 * side * side < stats[i, cv2.CC_STAT_AREA] < 2.5 * side * side]
        seen, drawn = [], []
        for d in a["dots"]:
            if not blobs:
                break
            j = int(np.argmin([math.hypot(b[0] - d[0], b[1] - d[1]) for b in blobs]))
            if math.hypot(blobs[j][0] - d[0], blobs[j][1] - d[1]) < 0.15 * bw:
                drawn.append(d)
                seen.append(tuple(blobs[j]))
                blobs.pop(j)
        ok = False
        if len(seen) >= max(5, len(a["dots"]) - 1):
            P, Q = np.array(drawn, np.float32), np.array(seen, np.float32)
            for _ in range(2):                                    # a square that does not fit (half hidden, a reflection) is dropped, once or twice
                M, _inl = cv2.estimateAffine2D(P, Q, method=cv2.LMEDS)
                if M is None or len(P) < 6:
                    break
                res = np.hypot(*((P @ M[:, :2].T + M[:, 2]) - Q).T)
                err, det = float(res.max()), float(np.linalg.det(M[:, :2]))
                if err <= ALIGN_MAX_ERR and 0.8 < det < 1.25 and abs(M[0, 2]) < 0.2 * bw and abs(M[1, 2]) < 0.2 * bh:
                    self._M, self.ring_shift, ok = M, (0, 0), True
                    self._spot_off = np.zeros(2)
                    msg = (f"Light aligned: it landed ({-M[0, 2]:+.0f}, {-M[1, 2]:+.0f}) px off, corrected "
                           f"(fit error {err:.1f} px, {len(P)} squares)")
                    break
                keep = res < res.max()                            # drop the worst square and fit again
                P, Q = P[keep], Q[keep]
        if not ok:
            self._align_tries = getattr(self, "_align_tries", 0) + 1
            self.ring_shift = (0, 0)                              # (the old manual shift belongs to an old camera position)
            msg = f"Light alignment failed ({len(seen)} of {len(a['dots'])} squares found)"
            if self._align_tries < 3:
                msg += " - trying again"
                self._want_align = True
            else:
                msg += ": the cards' light corrects itself while it runs (keys 4 6 8 2 = manual shift)"
        else:
            self._align_tries = 0
        print("[align] " + msg)
        if ok and app is not None:
            self._save_align(app)
        self.say(msg, 6.0)
        self._ref_countdown = 0.8                             # squares off, a moment for the camera, then the empty-table picture
        if app is not None:
            app.refresh_buttons()                             # squares gone: the buttons look at their (empty) zones again from scratch

    def _camera_model(self, app):
        """Where does the camera stand? (from the calibration homography and a typical webcam lens; recomputed when the calibration changes)
        Gives the point on the table straight below the camera and the camera height, both in board pixels."""
        H = app.calib.H
        key = np.round(np.asarray(H, float), 8).tobytes()
        if self._cam is not None and self._cam[0] == key:
            return
        self._cam = (key, None, None)
        try:
            cw, ch = app.calib.cam_size
            bw, bh = self._board_wh()
            f = CAM_FOCAL_FRAC * cw
            K = np.array([[f, 0, cw / 2], [0, f, ch / 2], [0, 0, 1.0]])
            G = np.linalg.inv(np.diag([bw, bh, 1.0]) @ np.asarray(H, float))      # board px -> camera px
            B = np.linalg.inv(K) @ G
            a, b, t = B[:, 0], B[:, 1], B[:, 2]
            sc = 2.0 / (np.linalg.norm(a) + np.linalg.norm(b))
            r1, r2, t = a * sc, b * sc, t * sc
            if t[2] < 0:
                r1, r2, t = -r1, -r2, -t
            r3 = np.cross(r1, r2)
            C = -np.array([r1 @ t, r2 @ t, r3 @ t])
            h = abs(C[2])
            if h > 1e-6 and np.all(np.isfinite(C)):
                self._cam = (key, C[:2].copy(), float(h))
                print(f"[align] camera model: stands above board point ({C[0]:.0f}, {C[1]:.0f}), height {h:.0f} px "
                      f"(board {bw}x{bh}); card tops are shown moved away from that point")
        except (np.linalg.LinAlgError, ValueError, TypeError, ZeroDivisionError):
            pass

    def _lift(self, center, short):
        """The card's TOP lies higher than the table, so the camera sees it moved away from the point below the camera.
        The detected box (footprint + side of the card) is therefore centred about half that move beside the top: where the light
        must go (board px, as the camera sees it) = box centre + this vector."""
        if self._cam is None or self._cam[1] is None:
            return np.zeros(2)
        c, h = self._cam[1], self._cam[2]
        z = min(CARD_Z_FRAC * short, 0.5 * h)
        k = z / (h - z)
        d = 0.5 * k * (np.asarray(center, float) - c)
        n = math.hypot(*d)
        lim = 0.12 * short
        return d * (lim / n) if n > lim else d

    def _align_file(self):
        return self.data_dir / "light_alignment.json"

    def _load_align(self, app):
        """Reuse the saved light measurement while the camera/calibration is unchanged; measure only if there is none."""
        self._want_align = False
        try:
            d = json.loads(self._align_file().read_text(encoding="utf-8"))
            if np.allclose(np.array(d["H"], float), app.calib.H, rtol=1e-3, atol=1e-4):
                self._M, self.ring_shift = np.array(d["M"], np.float32), (0, 0)
                self._spot_off = np.array(d.get("spot_off", [0.0, 0.0]), float)     # what the card-light correction learned last time
                print(f"[align] saved light alignment loaded (card correction {self._spot_off[0]:+.0f}, {self._spot_off[1]:+.0f} px; press M to measure again)")
                return
        except (OSError, ValueError, KeyError, TypeError):
            pass
        self._M = None
        self._want_align = AUTO_ALIGN and cv2 is not None

    def _save_align(self, app=None):
        H = app.calib.H if app is not None else self._calH
        if self._M is None or H is None:
            return
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self._align_file().write_text(json.dumps({"M": np.asarray(self._M).tolist(), "H": np.asarray(H).tolist(),
                                                      "spot_off": [float(self._spot_off[0]), float(self._spot_off[1])]}),
                                          encoding="utf-8")
        except (OSError, TypeError, ValueError) as e:
            print(f"[align] could not save: {e}")

    def _affine(self):
        """2x3 map: where a point we DRAW appears in the camera picture (board pixels)."""
        dx, dy = self.ring_shift
        if self._M is None:
            return np.float32([[1, 0, -dx], [0, 1, -dy]])
        A, t = self._M[:, :2], self._M[:, 2]
        return np.hstack([A, (t - A @ np.array([dx, dy]))[:, None]]).astype(np.float32)

    def _to_draw(self, pts):
        """Points as the camera should see them (board pixels) -> where to draw them so that the camera sees them there."""
        pts = np.asarray(pts, float)
        dx, dy = self.ring_shift
        if self._M is None:
            return pts + (dx, dy)
        A, t = self._M[:, :2], self._M[:, 2]
        return (pts - t) @ np.linalg.inv(A).T + (dx, dy)

    # --- white light on the cards ------------------------------------------------------
    # A card is found by the detector while it lies in the dark navy. Once it holds still it gets its white light, and from then
    # on the light "owns" it: the card keeps the box it had before the light went on, the detector ignores the card's
    # surroundings (a light that falls a little beside the card would otherwise be taken for part of the card, the box would
    # grow or wander, and the light would follow it). The light goes out when the card under it is gone, pushed or replaced.
    def _spot_mask(self):
        """Board-size picture, 255 around every lit card (card box + margin), or None."""
        if not self._spots or cv2 is None:
            return None
        bw, bh = self._board_wh()
        m = np.zeros((bh, bw), np.uint8)
        for sp in self._spots:
            quad = screens._expanded_quad(sp["box"], SPOT_MARGIN * sp["size"][1])
            cv2.fillPoly(m, [np.array(quad, np.int32)], 255)
        return m

    def _snap(self, box):
        """Small gray picture of the inside of a card box (to see whether the card under its light changed)."""
        b = np.asarray(box, np.float32)
        ctr = b.mean(axis=0)
        q = (ctr + (b - ctr) * 0.8).astype(np.int32)
        x0, y0 = np.maximum(q.min(axis=0), 0)
        x1, y1 = q.max(axis=0)
        g = cv2.cvtColor(self.board, cv2.COLOR_BGR2GRAY)[y0:y1 + 1, x0:x1 + 1]
        if g.size < 16:
            return np.zeros((16, 16), np.float32)
        v = cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        return (v - v.mean()) / (v.std() + 1.0)               # only the PATTERN counts: the projector / camera may get a bit brighter or darker

    def _near_spot(self, c):
        """True if the blob c lies close to one of our white lights - or to one that went out a moment ago (the camera still
        sees it for a few frames): a leftover of the light, not a card or a hand."""
        now = time.time()
        self._dead = [d for d in self._dead if d[2] > now]
        return any(math.hypot(ctr[0] - c.center[0], ctr[1] - c.center[1]) < 1.8 * size[0]
                   for ctr, size in [(sp["center"], sp["size"]) for sp in self._spots] + [(d[0], d[1]) for d in self._dead])

    def _filter_ghosts(self, cards):
        """Step 2 (and whenever lights are on): a blob without any picture is no card. Next to our lights even a
        crooked leftover of the light is dropped; a hand / arm far from the lights stays, as before."""
        if not (self.phase == "test" or self._spots or self._dead):
            return cards
        out = []
        for c in cards:
            art = has_art(self.board, c.box, min_std=6.0)                   # (a card that is still unlit is dark: low contrast)
            if self._near_spot(c):
                if art and not c.flags:
                    out.append(c)
            elif art or c.flags:
                out.append(c)
        return out

    def _heal_unexplained(self, dt, app, cards, force=False):
        """The root fix for 'Hand in view' that never goes away: whatever differs from the empty-table picture for a long time, and is
        explained by nothing (no card with a picture, no lit card), is table - it is copied into the empty-table picture. A real card is
        never touched (it is a card with a picture, or it has its light); a hand lies there for seconds, not for 8 s without a button."""
        if self.reference is None or self.mask is None or cv2 is None:
            return
        hud = int(opt("HUD_FRAC") * self.mask.shape[0])
        expl = np.zeros(self.mask.shape, np.uint8)
        for c in cards:
            if "too_big" in c.flags or "irregular" in c.flags:
                continue                                      # (a blob that is no card does not explain itself)
            cv2.fillPoly(expl, [np.asarray(c.box, np.int32)], 255)
        lit = self._spot_mask()
        if lit is not None:
            expl = cv2.bitwise_or(expl, lit)
        expl = cv2.dilate(expl, np.ones((9, 9), np.uint8))
        un = (self.mask > 0) & (expl == 0)
        un[:hud] = False
        if force:                                             # RESET: do it now (the hand is on the button, that is no reason to wait)
            if int(un.sum()) < 50:
                return
        elif int(un.sum()) < 300 or app.panel.busy():
            self._unexpl_t = 0.0
            return
        else:
            self._unexpl_t = getattr(self, "_unexpl_t", 0.0) + dt
            if self._unexpl_t < UNEXPLAINED_SECONDS:
                return
        self._unexpl_t = 0.0
        n = int(un.sum())
        self._dump_blob(un.astype(np.uint8) * 255, un)         # (the pictures of this moment: data/debug/blob_*.png)
        self.reference = self.reference.copy()
        self.reference[un] = self.board[un]
        print(f"[reference] {n} px of the table differed for {UNEXPLAINED_SECONDS:.0f} s and no card explains it: taken as empty table")

    def _dump_detection(self):
        """Key G: what does the detector see right now? Prints the regions that differ from the empty table (how strongly, and whether that is above
        the threshold) and saves one picture: now | empty table | difference x4 | detector mask. For a card that is not recognized."""
        if self.board is None or self.reference is None or cv2 is None:
            print("[detect] no table picture yet")
            return
        from pathlib import Path
        from projects.mushroom.cards import _match_exposure
        board, ref = self.board, self.reference
        hud = int(opt("HUD_FRAC") * board.shape[0])
        board = _match_exposure(board, ref, hud)
        diff = cv2.GaussianBlur(cv2.absdiff(board, ref).max(axis=2), (5, 5), 0)
        otsu, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(cfg.MIN_DIFF, int(otsu * cfg.OTSU_SCALE))
        print(f"[detect] threshold {thr} (MIN_DIFF {cfg.MIN_DIFF}, Otsu {otsu:.0f} x {cfg.OTSU_SCALE}); cards known: {len(self.cards)}")
        weak = (diff > 12).astype(np.uint8) * 255
        weak[:hud] = 0
        weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(weak, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rows = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < 1500:
                continue
            m = np.zeros(diff.shape, np.uint8)
            cv2.drawContours(m, [c], -1, 255, -1)
            v = diff[m > 0]
            rows.append((x + w // 2, y + h // 2, w, h, float(v.mean()), float(np.percentile(v, 90)), float((v > thr).mean())))
        rows.sort(key=lambda r: -r[2] * r[3])
        for r in rows[:10]:
            print(f"[detect] region at ({r[0]}, {r[1]}) {r[2]}x{r[3]} px: difference to the empty table: mean {r[4]:.0f}, 90% {r[5]:.0f}; "
                  f"share of it above the threshold {r[6] * 100:.0f} %")
        if not rows:
            print("[detect] nothing differs from the empty table by more than 12")
        for sp in self._spots:                                  # how strong is each card's light, and what does the camera make of the face?
            m_g, clip = self._face_stats(sp)
            std = art_std(self.board, sp.get("face") if sp.get("face") is not None else sp["box"], shrink=0.55)
            if m_g is not None:
                print(f"[detect] light at ({sp['center'][0]:.0f}, {sp['center'][1]:.0f}): level {sp.get('level') or screens.SPOT_COLOR[0]}, "
                      f"face gray {m_g:.0f}, {clip * 100:.0f} % of the face pure white, picture variation {std if std is not None else 0:.1f}")
        d = Path("data") / "debug"
        d.mkdir(parents=True, exist_ok=True)
        gray3 = lambda a: cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        mask = self.mask if self.mask is not None else np.zeros(diff.shape, np.uint8)
        vis = np.hstack([board, ref, gray3(np.clip(diff.astype(np.int32) * 4, 0, 255).astype(np.uint8)), gray3(mask)])
        cv2.imwrite(str(d / "detect_dump.png"), cv2.resize(vis, None, fx=0.5, fy=0.5))
        print("[detect] saved data/debug/detect_dump.png (picture now | empty table | difference x4 | what the detector sees)")

    def _heal_reference(self):
        """A big odd blob that stays: part of the table no longer looks like the empty-table picture (the projector or camera changed
        its brightness there, a light left a glow ...). Cards are bright, the table is not: in the blob, everything that is NOT card-bright
        is table - copy it from the current picture into the empty-table picture, so it stops counting as 'changed'."""
        now = time.time()
        if self.reference is None or now - getattr(self, "_heal_t", 0.0) < 1.0 or cv2 is None:
            return
        bad = [c for c in self.cards if getattr(c, "spot", None) is None and ("too_big" in c.flags or "irregular" in c.flags)]
        if not bad or self.mask is None:
            return
        self._heal_t = now
        hud = int(opt("HUD_FRAC") * self.board.shape[0])
        blob = np.zeros(self.mask.shape, np.uint8)
        for c in bad:
            cv2.fillPoly(blob, [np.asarray(c.box, np.int32)], 255)
        core = _keep_lit(blob, self.board, hud, local=True)           # the cards (bright) in there, with their dark frame
        heal = (blob > 0) & (core == 0)
        heal[:hud] = False
        n = int(heal.sum())
        if n < 200:
            return
        self._dump_blob(blob, heal)
        self.reference = self.reference.copy()
        self.reference[heal] = self.board[heal]
        print(f"[reference] {n} px of the table did not match the empty-table picture (no card there): picture updated")

    def _dump_blob(self, blob, heal):
        """Once in a while: what the detector saw (data/debug/blob_*.png) - to find out why a patch of table counted as changed."""
        now = time.time()
        if now - getattr(self, "_dump_t", 0.0) < 30.0:
            return
        self._dump_t = now
        try:
            d = self.data_dir / "debug"
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / "blob_board.png"), self.board)
            cv2.imwrite(str(d / "blob_reference.png"), self.reference)
            cv2.imwrite(str(d / "blob_mask.png"), self.mask)
            cv2.imwrite(str(d / "blob_healed.png"), heal.astype(np.uint8) * 255)
            print("[reference] pictures saved: data/debug/blob_board.png, blob_reference.png, blob_mask.png, blob_healed.png")
        except (OSError, cv2.error):
            pass

    def _card_area(self):
        """Area of one card in board pixels (from the teaching cards or the lit cards), None if unknown."""
        sizes = [sp["size"] for sp in self._spots]
        if sizes:
            return float(np.median([a * b for a, b in sizes]))
        if self.card_size is not None:
            return float(self.card_size[0] * self.card_size[1])
        return None

    def _mark_oversize(self, cards):
        """Cards are all the same size: an unlit blob clearly bigger than the lit ones (or than the teaching cards) is flagged 'too_big'
        and never gets a light (otherwise a hand or a merged shadow would be lit as one huge 'card')."""
        sizes = [sp["size"] for sp in self._spots]
        if sizes:
            ref = (float(np.median([a for a, _ in sizes])), float(np.median([b for _, b in sizes])))
        else:
            ref = self.card_size
        bw, _ = self._board_wh()
        for c in cards:
            if getattr(c, "spot", None) is not None or "too_big" in c.flags:
                continue
            if ref is not None:
                big = c.size[0] > 1.5 * ref[0] or c.size[1] > 1.5 * ref[1]
            else:
                big = c.size[1] > 0.2 * bw or c.size[0] > 0.3 * bw
            if big:
                c.flags.append("too_big")

    @staticmethod
    def _boxes_overlap(a, b, frac=0.1):
        """True if two card boxes cover more than `frac` of the smaller one."""
        pa, pb = np.asarray(a, np.float32), np.asarray(b, np.float32)
        area, _ = cv2.intersectConvexConvex(pa, pb)
        return area > frac * min(cv2.contourArea(pa), cv2.contourArea(pb))

    def _picture_strength(self, box):
        """How much picture (contrast) lies in the middle of the box: a card has a mushroom there, a wrongly lit patch is flat."""
        box = np.asarray(box, np.float32)
        ctr = box.mean(axis=0)
        q = (ctr + (box - ctr) * 0.5).astype(np.int32)
        m = np.zeros(self.board.shape[:2], np.uint8)
        cv2.fillPoly(m, [q], 255)
        vals = cv2.cvtColor(self.board, cv2.COLOR_BGR2GRAY)[m > 0]
        return float(vals.std()) if vals.size else 0.0

    def _overlapping_lights(self):
        """Two cards never overlap. If two lights do, one of them was put on something that is no card (a hand, a shadow, a
        merged blob): the one with the weaker picture in its middle goes out. Returns the ids of the lights to switch off."""
        kill = set()
        sp = self._spots
        for i in range(len(sp)):
            for j in range(i + 1, len(sp)):
                if id(sp[i]) in kill or id(sp[j]) in kill:
                    continue
                if self._boxes_overlap(sp[i]["box"], sp[j]["box"]):
                    weak = sp[i] if self._picture_strength(sp[i]["box"]) < self._picture_strength(sp[j]["box"]) else sp[j]
                    kill.add(id(weak))
        return kill

    def _face_stats(self, sp):
        """(mean gray, share of clipped pixels) of the middle of the card's lit face; (None, None) if it cannot be measured.
        Clipped = the camera shows it (almost) pure white: there the picture is gone (a pale picture in strong light)."""
        quad = np.asarray(sp.get("face") if sp.get("face") is not None else sp["box"], np.float32)
        ctr = quad.mean(axis=0)
        q = (ctr + (quad - ctr) * 0.55).astype(np.int32)
        x0, y0 = np.maximum(q.min(axis=0), 0)
        x1, y1 = q.max(axis=0)
        g = cv2.cvtColor(self.board, cv2.COLOR_BGR2GRAY)[y0:y1 + 1, x0:x1 + 1]
        if g.size < 16:
            return None, None
        return float(g.mean()), float((g >= SPOT_CLIP).mean())

    def _face_mean(self, sp):
        """Mean gray of the middle of the card's lit face (None if it cannot be measured)."""
        return self._face_stats(sp)[0]

    def _spot_has_art(self, sp):
        """Is there still a PICTURE in the middle of the light's patch? The light lies on the card's top face (measured), so the middle of
        THAT is looked at - not of the detected box, which is bigger and also holds the edge of the patch and the dark table: that edge
        alone has so much contrast that an empty patch of light looked like a card with a picture (and its light never went out).
        A pale picture (white mushroom on a white card) has little contrast in white light, so the limit is low (SPOT_ART_STD);
        an empty patch of light is flat (std about 1-3). The measured value is kept for the log."""
        quad = sp.get("face")
        if quad is None:
            quad = sp["box"]
        std = art_std(self.board, quad, shrink=0.55)
        sp["art_std"] = std
        return std is None or std >= SPOT_ART_STD

    def _spot_cards(self):
        """Check every light (is the card still there, unchanged?) and give back the lit cards as Card objects."""
        if not self._spots or self.board is None:
            return []
        bw, _ = self._board_wh()
        now = time.time()
        keep, out, errs, errs_info = [], [], [], []
        kill = self._overlapping_lights()
        for sp in self._spots:
            ok, why = True, ""
            if not getattr(self, "_exp_unstable", False) and now - sp["t_on"] > SPOT_GRACE:
                lvl = sp.get("level") or screens.SPOT_COLOR[0]
                mean_g, clip = self._face_stats(sp)
                if mean_g is not None and (mean_g > SPOT_WASHED or clip > SPOT_CLIP_FRAC) and lvl > SPOT_LEVEL_MIN:   # glare: the picture of the card is washed out by our own light
                    sp["level"] = max(SPOT_LEVEL_MIN, lvl - SPOT_LEVEL_STEP)
                    sp["t_on"], sp["snap"], sp["snap_after"] = now, None, now + 1.0              # (look again after the change)
                    print(f"[light] the card at ({sp['center'][0]:.0f}, {sp['center'][1]:.0f}) is washed out (gray {mean_g:.0f}, {clip * 100:.0f} % of the face pure white): light {lvl} -> {sp['level']}")
            if getattr(self, "_exp_unstable", False):
                sp["snap"], sp["snap_after"] = None, now + 1.0           # the exposure jumped: no judging now, the card is looked at again once it is steady
            elif now - sp["t_on"] > SPOT_GRACE:
                if not self._spot_has_art(sp):                    # only a bright patch without a picture: the card was taken away
                    ok, why = False, "no picture under the light" + (f" (variation {sp['art_std']:.1f}, needs {SPOT_ART_STD:.0f})" if sp.get("art_std") is not None else "")
                elif sp["snap"] is None:
                    if now >= sp.get("snap_after", 0.0):
                        sp["snap"] = self._snap(sp["box"])        # the card as it looks in its light
                else:
                    d = float(np.abs(self._snap(sp["box"]) - sp["snap"]).mean())
                    if d > SPOT_MOVED:
                        ok, why = False, f"card changed ({d:.2f})"    # pushed, replaced or covered
                    sp["why"] = why
            sp["miss"] = 0 if ok else sp["miss"] + 1
            if why:
                sp["why"] = why
            if id(sp) in kill:
                sp["miss"], sp["why"] = SPOT_MISS_FRAMES + 1, "overlaps a stronger card light"
            if sp["miss"] > SPOT_MISS_FRAMES:                     # (some bad frames in a row, not just one: no flicker)
                print(f"[light] off at ({sp['center'][0]:.0f}, {sp['center'][1]:.0f}): {sp.get('why', '?')}")
                self._dead.append((sp["center"], sp["size"], now + 2.0))     # (for 2 s: what the camera still sees of the light is no card)
                continue
            keep.append(sp)
            if ok and sp["snap"] is not None and now - sp["t_on"] > SPOT_GRACE + 0.5:
                e = self._spot_error(sp)
                if e is not None:
                    errs.append(e)
                    errs_info.append((sp["center"], sp["angle"], e))
            cx, cy = sp["center"]
            box = np.asarray(sp["box"], np.float32).copy()
            flags = []                                            # a lit card can lie wrongly too (left from the test: on the center line / in the button zone)
            if box[:, 0].min() < bw / 2 < box[:, 0].max():
                flags.append("crosses_center")
            if box[:, 1].min() <= int(opt("HUD_FRAC") * self._board_wh()[1]) + 3:
                flags.append("touches_hud")
            c = Card(box, (cx, cy), sp["size"], sp["angle"], sp["area"], "-" if cx < bw / 2 else "+", flags)
            c.spot = sp
            out.append(c)
        self._spots = keep
        if self._off_dirty and errs and now - self._spot_off_t > 0.7 and math.hypot(*np.median(np.array(errs), axis=0)) <= 1.5:
            self._off_dirty = False                               # the correction has settled: keep it for the next start
            self._save_align()
        if errs and now - self._spot_off_t > 0.7:             # the light is moved a bit towards the card, every 0.7 s (the camera sees the change late)
            med = np.clip(np.median(np.array(errs), axis=0), -8.0, 8.0)       # (one wild reading - a hand, a card being pushed - must not throw the light off)
            self._spot_off_t = now
            if math.hypot(*med) > 1.5:
                lim = 0.2 * float(np.median([sp["size"][1] for sp in keep]))      # (a small residual correction only: it must never run away)
                self._spot_off = np.clip(self._spot_off + 0.5 * med, -lim, lim)
                self._off_dirty = True
                for sp in keep:                                   # the light moved: look at the cards again in their new light
                    sp["snap"], sp["snap_after"] = None, now + 0.8
                print(f"[align] card light: it landed ({med[0]:+.0f}, {med[1]:+.0f}) px beside the card -> total correction ({self._spot_off[0]:+.0f}, {self._spot_off[1]:+.0f})"
                      + "   cards (x,y turn: error): " + "; ".join(f"({c[0]:.0f},{c[1]:.0f}) {a:.0f}°: {e[0]:+.0f},{e[1]:+.0f}" for c, a, e in errs_info))
        return out

    def _spot_window(self, sp):
        box = np.asarray(sp["box"], np.float32)
        short = sp["size"][1]
        h, w = self.board.shape[:2]
        x0, y0 = np.maximum((box.min(axis=0) - 0.5 * short).astype(int), 0)
        x1, y1 = np.minimum((box.max(axis=0) + 0.5 * short).astype(int), (w - 1, h - 1))
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        return int(x0), int(y0), int(x1), int(y1)

    def _spot_ref(self, sp):
        win = self._spot_window(sp)
        if win is None:
            return None
        x0, y0, x1, y1 = win
        g = cv2.GaussianBlur(cv2.cvtColor(self.board, cv2.COLOR_BGR2GRAY)[y0:y1 + 1, x0:x1 + 1], (5, 5), 0)
        return (x0, y0), g

    def _spot_error(self, sp):
        """Where does our white light really lie, compared with the card? = (centre of the lit area) - (centre of the card box).
        The lit area is the bright patch: card top where the light hits it + the table next to the card where it spills.
        (The card's top is a little higher than the table, so the table-plane alignment is a few pixels off for cards.)"""
        if self.phase == "test":
            return None                                           # (the ring and the label we project beside the card would be measured as 'light')
        box = np.asarray(sp["box"], np.float32)
        short = sp["size"][1]
        h, w = self.board.shape[:2]
        x0, y0 = np.maximum((box.min(axis=0) - 0.5 * short).astype(int), 0)
        x1, y1 = np.minimum((box.max(axis=0) + 0.5 * short).astype(int), (w - 1, h - 1))
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        g = cv2.GaussianBlur(cv2.cvtColor(self.board, cv2.COLOR_BGR2GRAY)[y0:y1 + 1, x0:x1 + 1], (5, 5), 0)
        ref = sp.get("ref")
        if ref is not None and ref[0] == (int(x0), int(y0)) and ref[1].shape == g.shape:
            g = cv2.subtract(g, ref[1])                           # ONLY what our light added: not the paper of the card, not the table
            if int(g.max()) < 40:
                return None                                       # (no light seen yet / light too weak to measure)
        thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cnts, _ = cv2.findContours((g > thr).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        bx, by, bw_, bh_ = cv2.boundingRect(c)
        if bx <= 1 or by <= 1 or bx + bw_ >= g.shape[1] - 1 or by + bh_ >= g.shape[0] - 1:
            return None                                       # reaches the edge of the window: a neighbour is in it, do not trust
        inset = max(3.0, SPOT_INSET_FRAC * short)
        expect = max(sp["size"][0] - 2 * inset, 1.0) * max(sp["size"][1] - 2 * inset, 1.0)
        filled = np.zeros(g.shape, np.uint8)
        cv2.drawContours(filled, [c], -1, 255, thickness=cv2.FILLED)        # (dark parts of the picture on the card are holes: filled)
        area = float(cv2.countNonZero(filled))
        if not (0.6 * expect < area < 1.6 * expect):
            return None
        # Compare the EDGES of the lit patch with the edges the light should have (the card's top face, shrunk as we draw it).
        # Not the centre: the light that falls too low also lights the side of the card and the table below it, which pulls the centre down.
        # Top edge -> vertical error; left and right edges -> horizontal error (a widening by spill cancels there).
        if sp.get("face") is not None:
            quad = np.asarray(sp["face"], float)
        else:
            quad = np.asarray(sp["box"], float) + self._lift(sp["center"], sp["size"][1])
        cq = quad.mean(axis=0)
        k = max(0.5, 1.0 - 2.0 * inset / max(short, 1.0))
        quad = cq + (quad - cq) * k
        rl, rt = quad.min(axis=0) - (x0, y0)
        rr = quad[:, 0].max() - x0
        ex = ((bx - rl) + (bx + bw_ - rr)) / 2.0
        ey = by - rt
        return np.array([ex, ey])

    def _lit(self, c):
        """True if card c is lit by its white light for long enough (or the light is switched off: nothing to wait for)."""
        if not self.spots_on:
            return True
        sp = getattr(c, "spot", None)
        return sp is not None and time.time() - sp["t_on"] >= SPOT_SETTLE

    def _update_spots(self):
        """Give every card that holds still its light (one light per card, never moved afterwards)."""
        if (not self.spots_on or self.phase not in ("learn", "clear", "test") or self.reference is None
                or self._ref_pending or self._ref_countdown > 0):
            self._spots = []
            return
        if not self.tracker.stable:
            return
        for c in self.cards:
            if getattr(c, "spot", None) is not None or self._flags_of(c) or not has_art(self.board, c.box, min_std=6.0):
                continue
            if any(math.hypot(sp["center"][0] - c.center[0], sp["center"][1] - c.center[1]) < 0.5 * c.size[1] for sp in self._spots):
                continue
            if any(self._boxes_overlap(sp["box"], c.box) for sp in self._spots):
                continue                                          # on top of another light: no new light there
            sp = {"box": np.asarray(c.box, float).copy(), "center": tuple(c.center), "size": tuple(c.size), "angle": c.angle,
                  "area": c.area, "t_on": time.time(), "miss": 0, "snap": None, "why": "",
                  "face": self._face_quad(c.box, c.size)}
            sp["ref"] = self._spot_ref(sp)                        # the card's surroundings as they look WITHOUT our light (to see what the light adds)
            self._spots.append(sp)
            c.spot = sp

    # --- drawing -------------------------------------------------------------------
    def _projection_mask(self, surf_size, items, pills, rings, ring_w, affine=None):
        """Board-size picture, 255 where WE project the rings and labels of step 2 (the camera sees them and would take them
        for part of a card). The inside of every card stays free."""
        if cv2 is None or not items:
            return None
        bw, bh = self._board_wh()
        kx, ky = bw / surf_size[0], bh / surf_size[1]            # screen pixels -> board pixels

        def to_board(poly):
            return np.array([(x * kx, y * ky) for x, y in poly], np.int32)
        m = np.zeros((bh, bw), np.uint8)
        pad = 8
        for quad, pill in zip(rings, pills):
            cv2.fillPoly(m, [to_board(screens._expanded_quad(quad, ring_w + 6))], 255)      # ring and its glow
            cv2.rectangle(m, (int((pill.left - pad) * kx), int((pill.top - pad) * ky)),
                          (int((pill.right + pad) * kx), int((pill.bottom + pad) * ky)), 255, -1)   # label
        if affine is not None:                                   # what we draw is moved: the camera sees it where the CARD is
            m = cv2.warpAffine(m, affine, (bw, bh))
        for box, _c, _s, _p in items:                            # the card itself is never ignored
            inner = screens._expanded_quad([(float(x), float(y)) for x, y in box], 2)
            cv2.fillPoly(m, [np.array(inner, np.int32)], 0)
        return m

    def _face_quad(self, box, size):
        """The card's TOP face as the camera sees it (the bright paper), found in the picture BEFORE the light goes on.
        The detected box also holds the side of the card and shadow; the face is where the light has to go. None = not sure (use the box)."""
        try:
            box = np.asarray(box, np.float32)
            ctr = box.mean(axis=0)
            m = np.zeros(self.board.shape[:2], np.uint8)
            cv2.fillPoly(m, [(ctr + (box - ctr) * 1.25).astype(np.int32)], 255)
            g = cv2.GaussianBlur(cv2.cvtColor(self.board, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            thr, _ = cv2.threshold(g[m > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            bw = ((g > thr) & (m > 0)).astype(np.uint8)
            bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts = [c for c in cnts if cv2.pointPolygonTest(c, (float(ctr[0]), float(ctr[1])), False) >= 0]
            if not cnts:
                return None
            c = max(cnts, key=cv2.contourArea)
            (cx, cy), (w, h), ang = cv2.minAreaRect(c)
            a, b = max(w, h), min(w, h)
            if not (0.7 <= a / size[0] <= 1.08 and 0.7 <= b / size[1] <= 1.08) or math.hypot(cx - ctr[0], cy - ctr[1]) > 0.25 * size[1]:
                return None
            return order_box(cv2.boxPoints(((cx, cy), (w, h), ang)))
        except (cv2.error, ValueError, IndexError):
            return None

    def _spot_near(self, center):
        best, bd = None, 1e9
        for sp in self._spots:
            d = math.hypot(sp["center"][0] - center[0], sp["center"][1] - center[1])
            if d < bd and d < 0.5 * sp["size"][1]:
                best, bd = sp, d
        return best

    def _light_pos(self, box, center=None):
        """Where to DRAW something that belongs to a card (its white light, its ring) so that it lies on the card's TOP, as the camera sees it."""
        box = np.asarray(box, float)
        center = box.mean(axis=0) if center is None else center
        sp = self._spot_near(center)
        if sp is not None and sp.get("face") is not None:         # the card's top face, measured: no model needed
            return self._to_draw(np.asarray(sp["face"], float)) - self._spot_off
        short = min(math.hypot(*(box[1] - box[0])), math.hypot(*(box[2] - box[1])))
        return self._to_draw(box + self._lift(center, short)) - self._spot_off

    def draw(self, surf, app):
        spots = [self._light_pos(sp["box"], sp["center"]) for sp in self._spots] if self.spots_on else []     # (each light: its card's top face)
        levels = [sp.get("level") for sp in self._spots] if self.spots_on else []
        if self._align is not None:
            screens.draw_align(surf, self._align["dots"], self._board_wh(), ALIGN_DOT)
        elif self.phase == "learning":
            screens.draw_learning(surf, app, self._phase_t, *self.n_train)
        elif self.phase == "test":
            items = [(box, center, side, conf) for box, center, side, conf in self._results]
            lit = [self._light_pos(box, center) for box, center, _s, _p in items]
            drawn = [(q, tuple(q.mean(axis=0)), side, conf) for q, (_b, _c, side, conf) in zip(lit, items)]         # (the ring lies around the WHITE light, not around the card box)
            pills, rings, ring_w = screens.draw_result(surf, app, drawn, self._board_wh())
            screens.draw_spots(surf, spots, self._board_wh(), levels)
            self._ignore = self._projection_mask(surf.get_size(), items, pills, rings, ring_w, self._affine())
        else:                                              # step 1 - and also while the teaching cards are taken away
            screens.draw_teach(surf, app, self.counts())
            screens.draw_spots(surf, spots, self._board_wh(), levels)

    # --- preview on the laptop screen -------------------------------------------------
    def overlay_image(self):
        img = self.board.copy()
        bh, bw = img.shape[:2]
        test = self.phase == "test"
        if not test:                                      # no center line in step 2
            cv2.line(img, (bw // 2, 0), (bw // 2, bh), (90, 90, 90), 1)
        cv2.line(img, (0, int(opt("HUD_FRAC") * bh)), (bw, int(opt("HUD_FRAC") * bh)), (90, 90, 90), 1)
        for i, c in enumerate(sorted(self.cards, key=lambda c: (c.side, c.center[1], c.center[0])), 1):
            flags = self._flags_of(c)
            col = BAD if flags else (COLORS["+"] if test else COLORS[c.side])
            cv2.polylines(img, [c.box.astype(np.int32)], True, col, 3)
            cv2.putText(img, f"{i}" if test else f"{c.side}{i}", (int(c.center[0]) - 20, int(c.center[1]) + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
            if flags:                                     # say WHY a card is red
                cv2.putText(img, ",".join(flags), (int(c.center[0]) - 70, int(c.center[1]) + 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        return img

    def _show_preview(self, app):
        if self.board is None:
            return
        try:
            img = self.overlay_image()
            if self.show_mask and self.mask is not None:          # D: what the detector sees
                img = cv2.addWeighted(img, 0.35, cv2.cvtColor(self.mask, cv2.COLOR_GRAY2BGR), 0.65, 0)
            n = self.counts()
            text, ok = self.status_text(app)
            cv2.putText(img, f"-: {n['-']}   +: {n['+']}   {text}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255) if ok else BAD, 2)
            cv2.imshow(PREVIEW_WINDOW, img)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("b"), ord("B")):
                self.key("b", app)
            elif k in (ord("s"), ord("S")):
                self.key("s", app)
            elif k in (ord("d"), ord("D")):
                self.key("d", app)
            elif k in (ord("l"), ord("L")):
                self.key("l", app)
            elif k in (ord("a"), ord("A")):
                self.key("a", app)
            elif k in (ord("w"), ord("W")):
                self.key("w", app)
            elif k in (ord("m"), ord("M")):
                self.key("m", app)
            elif k in (ord("g"), ord("G")):
                self.key("g", app)
            elif k in (ord("4"), ord("6"), ord("8"), ord("2"), ord("5")):
                self.key(chr(k), app)
        except cv2.error:
            self._preview_on = False
            print("[capture] preview window not available (install opencv-contrib-python)")
