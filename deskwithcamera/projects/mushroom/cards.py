"""Card detection in the top-down view (pure functions, no pygame - easy to test).

Pipeline
    camera frame --(calibration H)--> top-down view of the projected area ("board")
    board - empty-table reference   --> difference mask --> blobs --> rotated rectangles = cards
    each card: side (+ / -) from its center, perspective-corrected crop for the dataset
Cards may be squares or rectangles, at any angle.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from core.opts import opt
from projects.mushroom import settings as cfg


@dataclass
class Card:
    box: np.ndarray                  # 4x2 corners in board pixels, clockwise from top-left
    center: tuple
    size: tuple                      # (long side, short side) in board pixels
    angle: float                     # minAreaRect angle (degrees)
    area: float
    side: str                        # "+" or "-"
    flags: list = field(default_factory=list)   # problems: crosses_center, too_big, irregular, touches_hud

    @property
    def ok(self):
        return not self.flags


def rectify(frame, H, size=None):
    """Camera frame -> top-down view of the projected content area (H = camera px -> 0..1)."""
    size = size or cfg.BOARD_SIZE
    S = np.diag([size[0], size[1], 1.0]) @ H
    return cv2.warpPerspective(frame, S, tuple(size), flags=cv2.INTER_LINEAR)


def order_box(pts):
    """Corners clockwise, starting with the one closest to the top-left."""
    pts = np.asarray(pts, dtype=np.float32)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def detect_cards(board, reference, board_size=None, return_mask=False, ignore_mask=None, exposure="blocks", legacy=False, refine="skirt", min_diff=None, otsu_scale=None):
    """Find all cards on the board. Returns a list of Card (flagged ones included).
    With return_mask=True returns (cards, mask) - the mask is what the detector 'sees' (for debugging).
    ignore_mask = picture of the board's size, > 0 where WE project something (the rings and result labels of step 2):
    the camera would otherwise take it for part of a card (and join neighbouring cards into one huge blob)."""
    bw, bh = board_size or (board.shape[1], board.shape[0])
    hud_px = int(opt("HUD_FRAC") * bh)                        # top part = buttons + counters

    # The camera adjusts its exposure / white balance by itself. If the WHOLE table became brighter or darker (or got a
    # color cast) compared with the empty-table picture, every pixel would count as 'changed' and the table would look like
    # one huge card. The typical (median) color of the table decides: cards cover only a small part of it.
    if exposure == "blocks":
        board = _match_exposure(board, reference, hud_px)
    elif exposure == "global":                                # one factor for the whole table (the caller already evened out the light)
        mb = np.median(board[hud_px::4, ::4].reshape(-1, 3), axis=0)
        mr = np.median(reference[hud_px::4, ::4].reshape(-1, 3), axis=0)
        gain = np.clip(mr / np.maximum(mb, 1.0), 0.6, 1.6)
        if np.abs(gain - 1.0).max() > 0.03:
            board = np.clip(board.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    diff = cv2.absdiff(board, reference).max(axis=2)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    otsu, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu alone sits between "black table" and "bright paper" and would throw away dark artwork
    # (e.g. a dark red hairy cap on a card), so only use a fraction of it
    thr = max(cfg.MIN_DIFF if min_diff is None else min_diff, int(otsu * (cfg.OTSU_SCALE if otsu_scale is None else otsu_scale)))
    mask = (diff > thr).astype(np.uint8) * 255
    mask[:hud_px, :] = 0                                      # HUD zone is ignored
    if ignore_mask is not None and ignore_mask.shape == mask.shape:   # our own projected rings / labels are not cards
        mask[ignore_mask > 0] = 0
    if refine == "skirt" and not legacy:
        # The lower border of the projected HUD lies just under hud_px. When the camera or its exposure moves a tiny bit, this
        # bright line differs from the empty-table picture: a thin band as wide as the table. A card is never that wide
        # AND that flat, so such horizontal runs (only in the strip under the HUD) are erased; a card that lies there
        # (110 px wide) is much shorter than the runs and stays.
        pad = int(0.05 * bh)
        L = int(0.3 * bw) | 1
        zone = mask[hud_px:hud_px + pad]
        closed = cv2.morphologyEx(zone, cv2.MORPH_CLOSE, np.ones((1, 31), np.uint8))
        runs = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((1, L), np.uint8))
        runs = cv2.dilate(runs, np.ones((5, 9), np.uint8))
        below = mask[hud_px + pad:hud_px + pad + 8].max(axis=0) > 0        # something continues downwards here: a card, keep it
        below = cv2.dilate(below.astype(np.uint8).reshape(1, -1), np.ones((1, 9), np.uint8)).reshape(-1) > 0
        runs[:, below] = 0
        mask[hud_px:hud_px + pad] = cv2.bitwise_and(zone, cv2.bitwise_not(runs))
    em = int(cfg.EDGE_MARGIN_FRAC * bw)                       # strip along the edges: projected frame line
    if em > 0:
        mask[:, :em] = 0
        mask[:, bw - em:] = 0
        mask[bh - em:, :] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # fill holes: dark artwork surrounded by the bright paper margin must count as part of the card
    outer, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(mask)
    cv2.drawContours(mask, outer, -1, 255, thickness=cv2.FILLED)
    # erase everything thinner than a card: the white frame / center line show up in the difference
    # as thin lines as soon as the camera or the exposure moves a tiny bit
    k = max(5, int(cfg.OPEN_FRAC * bw)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))

    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY) if refine == "texture" else None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cards = []
    kept = np.zeros_like(mask)                                # what is left after the clean-up: the mask we report
    work = []
    for cnt in contours:
        if refine == "skirt" and not legacy:
            (_, _), (w0, h0), _ = cv2.minAreaRect(cnt)
            if max(w0, h0) > cfg.MAX_LONG_FRAC * bw or cv2.contourArea(cnt) / max(w0 * h0, 1.0) < cfg.MIN_FILL:
                # odd blob (a band along the HUD, a stale-reference patch that hangs on a card): keep only what is really
                # bright inside it. Used ONLY here: on a bright / overexposed table the paper hardly differs in brightness.
                bm = np.zeros_like(mask)
                cv2.drawContours(bm, [cnt], -1, 255, thickness=cv2.FILLED)
                sub = cv2.morphologyEx(_keep_lit(bm, board, hud_px), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
                subs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                subs = [c for c in subs if min(cv2.minAreaRect(c)[1]) >= cfg.MIN_SHORT_FRAC * bw]
                if subs:
                    work.extend(subs)
                    continue
        work.append(cnt)
    for cnt in work:
        if refine == "texture":
            cnt = _refine_texture(cnt, diff, gray, thr, k)
        elif refine == "skirt" and not legacy:
            cnt = _refine(cnt, diff, thr, k)
        (cx, cy), (w, h), angle = cv2.minAreaRect(cnt)
        short, long = min(w, h), max(w, h)
        box = order_box(cv2.boxPoints(((cx, cy), (w, h), angle)))
        at_hud = box[:, 1].min() <= hud_px + 3                # (a card lying mostly in the button zone: only a strip of it is seen)
        if short < (0.035 if at_hud and not legacy else cfg.MIN_SHORT_FRAC) * bw:
            continue                                          # noise / thin lines
        area = cv2.contourArea(cnt)
        flags = []
        if long > cfg.MAX_LONG_FRAC * bw:
            flags.append("too_big")
        if area / max(w * h, 1.0) < cfg.MIN_FILL:
            flags.append("irregular")
        if box[:, 0].min() < bw / 2 < box[:, 0].max():
            flags.append("crosses_center")
        if box[:, 1].min() <= hud_px + 3:
            flags.append("touches_hud")
        # a crooked sliver along the left / right / bottom edge (the rounded corner of the projected frame, a shadow on the rim)
        # is not a card: cards are rectangles. Dropped silently, so it does not block 'Ready'.
        ez = 0.03 * bw
        if (not legacy and "irregular" in flags and "too_big" not in flags and
                (box[:, 0].min() < ez or box[:, 0].max() > bw - ez or box[:, 1].max() > bh - ez)):
            continue
        cv2.drawContours(kept, [cnt], -1, 255, thickness=cv2.FILLED)
        cards.append(Card(box, (cx, cy), (long, short), angle, area, "-" if cx < bw / 2 else "+", flags))
    return (cards, kept) if return_mask else cards


def has_art(board, box, min_std=10.0, shrink=0.6):
    """A real card shows a mushroom picture in its middle (dark cap, outlines): the brightness varies a lot there. An empty
    spot that only LOOKS changed (the light of our own projected ring / label, which stays on after the card was taken away)
    is flat. Used in step 2, where our own projection can keep a card 'alive' that is no longer there."""
    box = np.asarray(box, np.float32)
    ctr = box.mean(axis=0)
    q = (ctr + (box - ctr) * shrink).astype(np.int32)
    m = np.zeros(board.shape[:2], np.uint8)
    cv2.fillPoly(m, [q], 255)
    vals = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)[m > 0]
    return vals.size < 50 or float(vals.std()) >= min_std


def _keep_lit(mask, board, hud_px):
    """Only what is really BRIGHT (card paper) can be a card. Parts of the table that merely differ from the empty-table
    picture (a stale reference, the glow of the buttons below the HUD line, a soft shadow when the reference was taken) are
    dark like the rest of the table: they are cut away, even when they hang together with a card. The dark frame / dark
    artwork of a card stays, because it lies right next to the paper (the core is grown back inside the old mask)."""
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    tb = float(np.median(gray[hud_px::4, ::4]))               # typical table brightness (cards cover only a small part)
    bt = tb + max(25.0, 0.18 * (255.0 - tb))
    lit = ((gray > bt) & (mask > 0)).astype(np.uint8) * 255
    lit = cv2.morphologyEx(lit, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    outer, _ = cv2.findContours(lit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    core = np.zeros_like(lit)
    cv2.drawContours(core, outer, -1, 255, thickness=cv2.FILLED)   # dark artwork inside the paper margin
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    core = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))   # the card's dark frame
    return cv2.bitwise_and(core, mask)


def _match_exposure(board, reference, hud_px):
    """Brings the picture to the brightness of the empty-table picture, SEPARATELY for every part of the table: with a white
    card in view the camera lowers its exposure, and the corners (vignetting) and dark tones do not follow one single factor.
    A grid of blocks; in every block the 'table' ratio is taken (the 75th percentile: cards are brighter, so they only
    lower it), blocks mostly covered by a card are corrected by their neighbours, and the grid is smoothed up to full size."""
    bh, bw = board.shape[:2]
    gy, gx = 6, 8
    ys = np.linspace(hud_px, bh, gy + 1).astype(int)
    xs = np.linspace(0, bw, gx + 1).astype(int)
    ratio = reference.astype(np.float32) / np.maximum(board.astype(np.float32), 1.0)
    g = np.ones((gy, gx, 3), np.float32)
    for i in range(gy):
        for j in range(gx):
            blk = ratio[ys[i]:ys[i + 1]:3, xs[j]:xs[j + 1]:3].reshape(-1, 3)
            g[i, j] = np.percentile(blk, 75, axis=0)
    pad = np.pad(g, ((1, 1), (1, 1), (0, 0)), mode="edge")
    med = np.empty_like(g)
    for i in range(gy):
        for j in range(gx):
            med[i, j] = np.median(pad[i:i + 3, j:j + 3].reshape(-1, 3), axis=0)
    g = np.clip(med, 0.5, 3.0)
    if np.abs(g - 1.0).max() <= 0.03:
        return board
    gain = cv2.resize(g, (bw, bh - hud_px), interpolation=cv2.INTER_LINEAR)
    out = board.astype(np.float32)
    out[hud_px:] *= gain
    return np.clip(out, 0, 255).astype(np.uint8)


def _refine(cnt, diff, thr, k):
    """A card is much brighter than the empty table; the light it throws on the table around it (glare, a soft shadow, the
    camera's exposure) changes the picture only a little. If a blob has such a weak 'skirt', cut it away: keep only the
    strongly changed core (card paper and its black frame), fill it and clean it up like the first time."""
    x, y, w, h = cv2.boundingRect(cnt)
    m = np.zeros((h, w), np.uint8)
    cv2.drawContours(m, [cnt - np.array([[x, y]])], -1, 255, thickness=cv2.FILLED)
    d = diff[y:y + h, x:x + w]
    vals = d[m > 0]
    if vals.size < 50:
        return cnt
    t2 = max(thr, 0.6 * float(np.percentile(vals, 90)))
    if t2 <= thr * 1.15:
        return cnt
    core = (((d > t2) & (m > 0)).astype(np.uint8)) * 255
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    outer, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    core = np.zeros_like(core)
    cv2.drawContours(core, outer, -1, 255, thickness=cv2.FILLED)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    outer, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not outer:
        return cnt
    best = max(outer, key=cv2.contourArea)
    if cv2.contourArea(best) < 0.4 * cv2.contourArea(cnt):
        return cnt                                            # (this was no skirt: leave the blob as it is)
    return best + np.array([[x, y]])


def _refine_texture(cnt, diff, gray, thr, k):
    """For a PHOTO (it can have large smooth or table-like areas, so the 'strongly changed' rule of _refine would eat it):
    a photo is textured (fields, houses, edges) or very different from the table (dark parts); the soft light around it
    (halo of the brightness evening-out, glare) is smooth AND only weakly different. Keep the textured / strongly changed
    part, close and fill it, and take that outline."""
    x, y, w, h = cv2.boundingRect(cnt)
    m = np.zeros((h, w), np.uint8)
    cv2.drawContours(m, [cnt - np.array([[x, y]])], -1, 255, thickness=cv2.FILLED)
    g = gray[y:y + h, x:x + w].astype(np.float32)
    mean = cv2.blur(g, (9, 9))
    std = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - mean * mean, 0))
    d = diff[y:y + h, x:x + w]
    core = (((std > 3.0) | (d > max(2.0 * thr, 70))) & (m > 0)).astype(np.uint8) * 255
    kk = max(k, 21) | 1
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((kk, kk), np.uint8))
    outer, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    core = np.zeros_like(core)
    cv2.drawContours(core, outer, -1, 255, thickness=cv2.FILLED)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    outer, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not outer:
        return cnt
    best = max(outer, key=cv2.contourArea)
    if cv2.contourArea(best) < 0.4 * cv2.contourArea(cnt):
        return cnt
    best = cv2.convexHull(best)                               # a photo is a convex rectangle: fills small bites
    return best + np.array([[x, y]])


class StabilityTracker:
    """Counts how many frames in a row the detected cards stayed (almost) where they were."""

    def __init__(self):
        self.prev = None
        self.count = 0

    def update(self, cards):
        """Every card is compared with the NEAREST card of the last frame (not with the one at the same place in a sorted
        list: two cards at the same height swap places with the slightest jitter). With many cards one of them always
        flickers a little (a ghost frame, a shadow), so a card or two may be off by a few pixels without ruining the count."""
        cur = [tuple(c.center) for c in cards]
        if not cur:
            self.count = 0
        elif self.prev is None or len(cur) != len(self.prev):
            self.count = 1                                       # a card was added or taken away
        else:
            prev = np.asarray(self.prev, dtype=float)
            d = np.array([np.hypot(prev[:, 0] - x, prev[:, 1] - y).min() for x, y in cur])
            tol = cfg.STABLE_TOL_PX
            n_bad = int((d > tol).sum())
            if n_bad == 0 or (n_bad <= max(1, len(cur) // 10) and float(d.max()) <= 3 * tol):
                self.count += 1                                  # (all still, or one flickering card of ten)
            else:
                self.count = 1                                   # something really moved: start over
        self.prev = cur
        return self.count

    @property
    def stable(self):
        return self.count >= cfg.STABLE_FRAMES

    def reset(self):
        self.prev, self.count = None, 0


def clean_reference(img):
    """Empty-table picture for the case that cards ALREADY lie on the table when it is taken.

    The surroundings of every card-sized blob are estimated with a large median filter (it removes objects
    smaller than half its window and keeps edges) and pasted over the cards. So the cards are found as
    cards afterwards. An empty table comes back unchanged. Returns (reference, number_of_cards_removed)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    k = int(cfg.REF_CLEAN_KERNEL_FRAC * small.shape[1]) | 1
    bg = cv2.resize(cv2.medianBlur(small, k), (w, h), interpolation=cv2.INTER_LINEAR)
    cards, mask = detect_cards(img, bg, return_mask=True)
    if not cards:
        return img, 0
    grow = max(9, int(0.02 * w)) | 1                          # also cover the soft card shadow
    mask = cv2.dilate(mask, np.ones((grow, grow), np.uint8))
    out = img.copy()
    out[mask > 0] = bg[mask > 0]
    return out, len(cards)


# --- cutting out single cards ----------------------------------------------------------
def crop_raw(board, card):
    """Perspective-corrected crop of the whole card.

    The card keeps the orientation it has on the table (its top edge = the edge that is closest to
    horizontal), so an upright mushroom stays upright. Only if cfg.LONG_SIDE_HORIZONTAL is True the
    crop is turned so that the long side is horizontal (old behaviour; for a square card this was a
    coin flip, which is why square cards came out turned by 90 degrees at random).
    """
    tl, tr, br, bl = card.box
    wd, hd = float(np.linalg.norm(tr - tl)), float(np.linalg.norm(bl - tl))
    dst = np.array([[0, 0], [wd, 0], [wd, hd], [0, hd]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(card.box.astype(np.float32), dst)
    raw = cv2.warpPerspective(board, M, (max(int(round(wd)), 1), max(int(round(hd)), 1)))
    if cfg.LONG_SIDE_HORIZONTAL and hd > wd:
        raw = cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE)
    return raw


def crop_inner(raw, inner=None):
    inner = inner or cfg.CROP_INNER
    h, w = raw.shape[:2]
    my, mx = int(h * (1 - inner) / 2), int(w * (1 - inner) / 2)
    return raw[my:h - my, mx:w - mx]


def letterbox(img, size=None):
    """Scale to fit into size x size, keep the aspect ratio, pad with white."""
    size = size or cfg.CARD_SIZE
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = max(int(round(w * s)), 1), max(int(round(h * s)), 1)
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 255, np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = small
    return canvas


def white_reference(raw):
    """Mean RGB of the whitish margin of the card (to correct the lighting later). None if not found."""
    h, w = raw.shape[:2]
    m = max(int(0.06 * min(h, w)), 2)
    ring = np.ones((h, w), bool)
    ring[m:h - m, m:w - m] = False
    hsv = cv2.cvtColor(raw, cv2.COLOR_BGR2HSV)
    whitish = ring & (hsv[..., 1] < 70) & (hsv[..., 2] > 120)
    if whitish.sum() < 20:
        return None
    b, g, r = raw[whitish].mean(axis=0)
    return int(round(r)), int(round(g)), int(round(b))
