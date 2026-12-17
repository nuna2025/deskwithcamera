"""Drawing of the Classification screens (pure drawing, no logic).

    step 1  "teach me":    Negative / Positive labels + counters, center line, light area for the cards
                           (also shown while the cards are taken away: the counters go down to 0)
    learning:              "Learning ..." with a moving bar
    step 2  "test":        a colored ring + label around every card that was classified
"""
import math

import pygame

from core import config
from projects.mushroom import settings as cfg
from core.buttons import row_center
from core.shapes import draw_lower_bg, draw_minus, draw_plus, draw_split_line

NEG_COLOR = config.CAM_LABEL_COLOR        # red   = the red of the title
POS_COLOR = config.FRAME_OUTER_COLOR      # blue  = the blue line around the frame
NAMES = {"-": "negative", "+": "positive"}
# The table below the buttons is dark navy (the camera sees white cards on it very clearly). Own color: LOWER_BG_NAVY in settings.py
LOWER_COLOR = getattr(cfg, "LOWER_BG_NAVY", config.BG_COLOR)
# thin line between the button area and the card table (a soft version of the line color: it only has to be seen, not to shout)
DIVIDER_COLOR = tuple(round((a + b) / 2) for a, b in zip(config.LINE_COLOR, LOWER_COLOR))
# Light that is projected onto every recognized card, so that the camera sees the card in its own colors (not tinted by the navy)
SPOT_COLOR = getattr(cfg, "SPOT_COLOR", (215, 215, 215))
SPOT_INSET = getattr(cfg, "SPOT_INSET", 0.03)          # the lit area is this fraction (of the short card side) smaller on every side
COLORS = {"-": NEG_COLOR, "+": POS_COLOR}


LABEL_OUTLINE_COLOR = config.CAM_ON_COLOR   # the light green of "ON" and the card counts
LABEL_OUTLINE_PX = 1                        # width of the thin outline around the words Negative / Positive (0 = none; 1 is the thinnest line a screen can draw)
LABEL_OUTLINE_STRENGTH = 0.45               # 1 = full colour, lower = fainter: the outline looks thinner (0.3 ... 1.0)


def _outlined(font, text, color, outline, px, strength=None):
    """The text with a thin outline of `px` pixels around every letter (strength < 1: fainter, so it looks even thinner)."""
    base = font.render(text, True, color)
    if px <= 0:
        return base
    edge = font.render(text, True, outline)
    edge.set_alpha(round(255 * (LABEL_OUTLINE_STRENGTH if strength is None else strength)))
    out = pygame.Surface((base.get_width() + 2 * px, base.get_height() + 2 * px), pygame.SRCALPHA)
    for dx in range(-px, px + 1):
        for dy in range(-px, px + 1):
            if dx or dy:
                out.blit(edge, (px + dx, px + dy))
    out.blit(base, (px, px))
    return out


def draw_teach(surf, app, counts):
    """Step 1: light card area with the center line, Negative / Positive labels above the counters."""
    w, h = surf.get_size()
    draw_lower_bg(surf, LOWER_COLOR, divider=DIVIDER_COLOR)
    draw_split_line(surf, w // 2, lower_color=config.LINE_COLOR)
    cy = row_center(h) + round(0.022 * h)                       # counters a bit below the middle of the button row
    size = round(h * 0.055)
    font = app.board.font(h * 0.07, "Black")
    g = round(0.08 * w - size / 2)                              # distance center line -> symbol (same on both sides)
    for side in ("-", "+"):
        n = counts[side]
        img = font.render(str(n), True, config.CAM_ON_COLOR if n else config.TEXT_COLOR)
        if side == "-":                                         # number next to the center line, symbol to its left
            rect = img.get_rect(midright=(w // 2 - g, cy))
            draw_minus(surf, (rect.left - round(size * 0.45) - size // 2, cy), size)
        else:                                                   # symbol next to the center line, number to its right
            sx = w // 2 + g + size // 2
            draw_plus(surf, (sx, cy), size)
            rect = img.get_rect(midleft=(sx + round(size * 0.95), cy))
        surf.blit(img, rect)
    lab = app.board.font(h * 0.041, "Black")
    d = round(0.072 * w)                                        # same distance from the center line on both sides
    ly = row_center(h) - round(0.056 * h)
    for side, x in (("-", w // 2 - d), ("+", w // 2 + d)):
        t = _outlined(lab, NAMES[side].capitalize(), COLORS[side], LABEL_OUTLINE_COLOR, LABEL_OUTLINE_PX)
        surf.blit(t, t.get_rect(center=(x, ly)))


def draw_learning(surf, app, seconds, n_neg, n_pos):
    """While the model learns: text + a bar that moves back and forth (the real progress is not known)."""
    w, h = surf.get_size()
    draw_lower_bg(surf, LOWER_COLOR, divider=DIVIDER_COLOR)
    bg = config.TEXT_COLOR                                      # light text on the dark table
    t = app.board.font(h * 0.07, "ExtraBold").render("Learning ...", True, bg)
    surf.blit(t, t.get_rect(center=(w // 2, round(h * 0.50))))
    bar = pygame.Rect(0, 0, round(w * 0.45), round(h * 0.035))
    bar.center = (w // 2, round(h * 0.62))
    pygame.draw.rect(surf, bg, bar, 4, border_radius=bar.h // 2)
    inner = bar.inflate(-12, -12)
    seg = round(inner.w * 0.30)
    pos = (math.sin(seconds * 2.2) + 1) / 2                     # 0 .. 1 .. 0
    seg_rect = pygame.Rect(inner.left + round((inner.w - seg) * pos), inner.top, seg, inner.h)
    pygame.draw.rect(surf, bg, seg_rect, border_radius=inner.h // 2)
    info = app.board.font(h * 0.032).render(f"{n_neg} negative  +  {n_pos} positive cards", True, bg)
    surf.blit(info, info.get_rect(center=(w // 2, round(h * 0.70))))


def _expanded_quad(box, margin):
    box = [(float(x), float(y)) for x, y in box]              # numpy float32 -> python float (pygame needs it)
    cx = sum(p[0] for p in box) / 4
    cy = sum(p[1] for p in box) / 4
    out = []
    for x, y in box:
        d = math.hypot(x - cx, y - cy) or 1.0
        k = (d + margin) / d
        out.append((cx + (x - cx) * k, cy + (y - cy) * k))
    return out


def draw_result(surf, app, items, board_size):
    """Step 2: items = [(box, center, side, confidence)] in board pixels. Ring around the card + label below it.
    Returns (label rectangles, ring quads, ring width) in screen pixels: the camera must not take them for part of a card."""
    w, h = surf.get_size()
    draw_lower_bg(surf, LOWER_COLOR, divider=DIVIDER_COLOR)
    bw, bh = board_size
    sx, sy = w / bw, h / bh
    ring_w = max(6, round(h * 0.011))
    font = app.board.font(h * 0.036, "Black")
    pills, rings = [], []
    for box, center, side, conf in items:
        col = COLORS[side]
        quad = _expanded_quad([(float(x) * sx, float(y) * sy) for x, y in box], round(h * 0.010))   # ring sits close around the card
        rings.append(quad)
        pygame.draw.polygon(surf, col, quad, ring_w)
        for p in quad:                                          # round the corners
            pygame.draw.circle(surf, col, (round(p[0]), round(p[1])), ring_w // 2)
        txt = font.render(f"{NAMES[side]}  {round(conf * 100)}%", True, (255, 255, 255))
        ph = round(h * 0.075)
        sym = round(ph * 0.45)
        pw = round(ph * 0.55) + sym + round(ph * 0.25) + txt.get_width() + round(ph * 0.45)
        pill = pygame.Rect(0, 0, pw, ph)
        # (gap to the ring: wide enough that the camera never joins ring and label into one big blob)
        pill.midtop = (round(float(center[0]) * sx), round(max(p[1] for p in quad)) + round(h * 0.020))
        pill.clamp_ip(pygame.Rect(0, round(h * 0.2), w, h - round(h * 0.2)))
        pygame.draw.rect(surf, col, pill, border_radius=ph // 2)
        pills.append(pill.copy())
        sym_x = pill.left + round(ph * 0.55)
        (draw_plus if side == "+" else draw_minus)(surf, (sym_x, pill.centery), sym, (255, 255, 255))
        surf.blit(txt, txt.get_rect(midleft=(sym_x + sym // 2 + round(ph * 0.25), pill.centery)))
    return pills, rings, ring_w


def draw_spots(surf, boxes, board_size, levels=None):
    """White light on the recognized cards. boxes = card corners in board pixels (already shifted like the rings).
    Slightly smaller than the card: light that falls next to the card would be seen as part of it."""
    w, h = surf.get_size()
    bw, bh = board_size
    sx, sy = w / bw, h / bh
    for i, box in enumerate(boxes):
        quad = [(float(x) * sx, float(y) * sy) for x, y in box]
        short = min(math.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]),
                    math.hypot(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1]))
        col = SPOT_COLOR if not levels or i >= len(levels) or levels[i] is None else (int(levels[i]),) * 3
        pygame.draw.polygon(surf, col, _expanded_quad(quad, -max(3.0, SPOT_INSET * short)))


def draw_align(surf, dots, board_size, side_frac):
    """Alignment measurement: a few white squares on the empty navy table (the camera finds them and compares)."""
    w, h = surf.get_size()
    draw_lower_bg(surf, LOWER_COLOR, divider=DIVIDER_COLOR)
    bw, bh = board_size
    sx, sy = w / bw, h / bh
    half = side_frac * bw / 2
    for x, y in dots:
        pygame.draw.rect(surf, (255, 255, 255), (round((x - half) * sx), round((y - half) * sy), round(2 * half * sx), round(2 * half * sy)))
