"""Has the camera (or the projector) been moved since the last calibration?

The projector always draws the same yellow frame line around the content area. With a correct calibration the camera sees
that line exactly where the calibration says: just outside the 0..1 border of the rectified view. If the camera has been
moved, the line shows up somewhere else (inside the picture, or further out) - on several sides at once.

CameraWatch looks at the four sides about twice a second (only while a module is on screen and the table view is calm).
After several checks in a row that all say "moved" it reports it - then the program calibrates again by itself, and only then.
A hand or a card covering one side can not trigger it (two sides must be off), and neither can a dark/off picture.
"""
import time

import numpy as np

from core import config

try:
    import cv2
except ImportError:
    cv2 = None

EXT = 0.25                 # look this far (fraction of the frame size) beyond each edge of the calibrated area
OUT_W, OUT_H = 1280, 720   # size of the extended view
CHECK_EVERY = 0.5          # seconds between two looks
CONFIRM = 3                # this many "moved" looks in a row = moved (about 2 s)
LOST_CONFIRM = 6           # this many looks in a row (about 3 s) without seeing the projector's frame = the camera does not see the screen
SETTLE = 1.0               # seconds after a module started / the picture changed before the first look


def _extended(frame, H):
    s = 1.0 / (1 + 2 * EXT)
    A = np.array([[OUT_W * s, 0, EXT * OUT_W * s], [0, OUT_H * s, EXT * OUT_H * s], [0, 0, 1.0]])
    return cv2.warpPerspective(frame, A @ np.asarray(H, float), (OUT_W, OUT_H)), s


def _outer_peak(profile):
    """Position (index, float) of the first strong bright line seen from index 0 (the outside), or None."""
    p = np.asarray(profile, float)
    n = len(p)
    base = float(np.median(p[: max(5, n // 4)]))
    thr = base + max(40.0, 0.25 * (255.0 - base))
    above = np.nonzero(p > thr)[0]
    if above.size == 0:
        return None
    i = int(above[0])
    j = min(n, i + 12)
    k = i + int(np.argmax(p[i:j]))
    tail = p[k:min(n, k + 30)]
    if tail.size > 8 and float(tail.min()) > base + 0.5 * (p[k] - base):
        return None                                              # a step (edge of the picture, a bright area), not a thin line that falls off again
    lo, hi = max(0, k - 5), min(n, k + 6)
    w = np.clip(p[lo:hi] - (base + thr) / 2, 0, None)
    if w.sum() <= 0:
        return float(k)
    return float((np.arange(lo, hi) * w).sum() / w.sum())


def frame_deviation(frame, H, inner_size, line_width):
    """Where does the camera see the four sides of the frame line, compared with where the calibration says they are?

    Returns {"left": (err, tilt), "right": ..., "top": ..., "bottom": ...}: err = position error, tilt = how much the line
    leans (both as a fraction of the frame width/height; a side whose line was not found is missing), or None if there is no
    usable picture."""
    if cv2 is None or frame is None or H is None:
        return None
    ext, s = _extended(frame, H)
    gray = cv2.GaussianBlur(cv2.cvtColor(ext, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    if float(gray.mean()) < 15:
        return None                                              # dark picture (projector off, camera covered)
    iw, ih = inner_size
    ex_l, ex_r = -(line_width / 2) / iw, 1 + (line_width / 2) / iw          # where the middle of the line should lie (u, v)
    ex_t, ex_b = -(line_width / 2) / ih, 1 + (line_width / 2) / ih
    sx, sy = OUT_W * s, OUT_H * s
    x_in, y_in = int((0.12 + EXT) * sx), int((0.12 + EXT) * sy)           # search up to 12 % inside the frame
    to_u = lambda x: x / sx - EXT
    to_v = lambda y: y / sy - EXT
    to_u_r = lambda k: (OUT_W - x_in + k) / sx - EXT          # (k = index inside the cut-out strip at the right side)
    to_v_b = lambda k: (OUT_H - y_in + k) / sy - EXT
    def span(a, b, size):                                        # a slice covering the part a..b of the frame side, in extended-view pixels
        return slice(int((a + EXT) * size), int((b + EXT) * size))

    def side(profiles, to_unit, expect, flip, n):
        """Line position of one side, found in two separate parts of it (so a tilted camera shows too).
        Returns (mean position error, tilt between the two parts) as fractions of the frame size."""
        pos = []
        for pr in profiles:
            pr = pr[::-1] if flip else pr
            pk = _outer_peak(pr)
            pos.append(None if pk is None else to_unit(n - 1 - pk if flip else pk))
        got = [q for q in pos if q is not None]
        if not got:
            return None
        err = float(np.mean(got)) - expect
        tilt = (pos[1] - pos[0]) if (pos[0] is not None and pos[1] is not None) else 0.0
        return err, float(tilt)

    parts = ((0.25, 0.45), (0.55, 0.75))
    out = {}
    v = side([np.median(gray[span(a, b, sy), :x_in], axis=0) for a, b in parts], to_u, ex_l, False, x_in)
    if v is not None:
        out["left"] = v
    v = side([np.median(gray[span(a, b, sy), OUT_W - x_in:], axis=0) for a, b in parts], to_u_r, ex_r, True, x_in)
    if v is not None:
        out["right"] = v
    v = side([np.median(gray[:y_in, span(a, b, sx)], axis=1) for a, b in parts], to_v, ex_t, False, y_in)
    if v is not None:
        out["top"] = v
    v = side([np.median(gray[OUT_H - y_in:, span(a, b, sx)], axis=1) for a, b in parts], to_v_b, ex_b, True, y_in)
    if v is not None:
        out["bottom"] = v
    return out


def relative(dev, ref):
    """dev minus the reference measured right after the calibration (lens distortion etc. is in both)."""
    out = {}
    for k, (e, t) in (dev or {}).items():
        re_, rt = (ref or {}).get(k, (0.0, 0.0))
        out[k] = (e - re_, t - rt)
    return out


def verdict(rel, tol):
    """'ok' | 'moved' | None (cannot tell). Two sides clearly off = moved; most sides found and all near the right place = ok."""
    if not rel:
        return None
    bad = [k for k, (e, t) in rel.items() if abs(e) > tol or abs(t) > tol]
    if len(bad) >= 2:
        return "moved"
    if len(rel) >= 3 and not bad:
        return "ok"
    return None


class CameraWatch:
    def __init__(self):
        self.tol = float(getattr(config, "CAMERA_WATCH_TOL", 0.030))
        self.enabled = bool(getattr(config, "CAMERA_WATCH", True))
        self.reset()

    def reset(self):
        self._t = 0.0
        self._next = SETTLE
        self._moved = 0
        self._reported = False
        self.last = None
        self.verdict = getattr(self, "verdict", None)          # 'ok' | 'moved' | None - the latest look
        self.lost = getattr(self, "lost", False)               # the camera does not see the projector screen (fallen, covered, turned away)
        self._blind = getattr(self, "_blind", 0)

    def update(self, dt, frame, H, inner_size, ref=None):
        """Call every frame. Returns "moved" once per reset() (confirmed by several looks in a row), else None.
        Also keeps .lost (no frame in sight) and .verdict ('ok' / 'moved' / None) up to date."""
        if not self.enabled or cv2 is None:
            return None
        self._t += dt
        if self._t < self._next:
            return None
        self._next = self._t + CHECK_EVERY
        dev = frame_deviation(frame, H, inner_size, config.LINE_WIDTH)
        self._blind = self._blind + 1 if (dev is None or len(dev) < 3) else 0       # fewer than 3 sides of the frame in sight: the whole screen is not in the picture
        self.lost = self._blind >= LOST_CONFIRM
        rel = relative(dev, ref)
        v = verdict(rel, self.tol)
        self.verdict, self.last = v, rel
        if v == "moved":
            self._moved += 1
            if self._moved >= CONFIRM and not self._reported:
                txt = ", ".join(f"{k} {e * 100:+.1f}% (tilt {t * 100:+.1f}%)" for k, (e, t) in sorted(rel.items()))
                print(f"[calibration] the frame is not where the calibration says it is ({txt}): the camera was moved")
                self._reported = True
                return "moved"
        else:
            self._moved = 0
        return None
