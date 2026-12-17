"""Optional settings with defaults.

Every value can be overridden in core/config.py (just add a line with the same name).
If config.py does not have the line, the default below is used, so an older config.py keeps working.
"""
from core import config

DEFAULTS = {
    # --- header -----------------------------------------------------------------
    "HINT_SCALE": 0.80,             # size of the centered hint relative to the normal header text (1.0 = same size)
    "TITLE_SCALE": 1.0,             # size of the red title on the left relative to the header text (1.33 = the first size)
    "RIGHT_SCALE": 0.9,             # size of the screen name on the right (1.0 = the earlier size); its end position stays the same
    "RIGHT_SIZE_MINUS": 2,          # the screen name on the right is this many points smaller (on top of RIGHT_SCALE); 0 = as before
    "BLINK_PERIOD": 1.0,            # seconds for one blink cycle (attention messages)
    "BLINK_ON": 0.65,               # fraction of the cycle the text is visible

    # --- layout -------------------------------------------------------------------
    "SAFE_INSET": 0.03,             # header texts keep at least this distance from the screen edge (fraction of the
                                    # screen width). The frame leaves room for the letter that sticks out at the side,
                                    # so a projector that cuts off the edges does not cut letters. 0 = switched off
    "HUD_FRAC": 0.205,             # top part of the content area = button area (dark). Below it: the light yellow area where
                                   # the cards / photos go (the color change is the dividing line)
    "LOWER_BG": (0xFF, 0xF5, 0xA0),  # background color of that lower area (light yellow)

    # --- button shapes (fractions of the content area) ---------------------------------
    "BUTTON_W": 0.11,               # width of a rectangular button (fraction of the content width)
    "BUTTON_H": 0.065,              # height of a rectangular button (fraction of the content height)
    "BUTTON_GAP": 0.02,             # gap between two buttons on the right (fraction of the content width)
    "CIRCLE_D": 0.14,               # diameter of the round HOME / EXIT button (fraction of the content height)
    "CIRCLE_RING": 6,               # line thickness of a round button (pixels)
    "BUTTON_WEIGHT": "Black",       # font weight of the button texts and their captions
    "TILE_W": 0.22,                 # Home tile: width (fraction of the content width)
    "TILE_H": 0.15,                 # Home tile: height (fraction of the content height)

    # --- hand-on-button (dwell) buttons -----------------------------------------------
    "BUTTON_HOLD": 4.0,             # seconds the hand must keep the button covered (ALL buttons, RESET / AGAIN / LEARN / HOME ...)
    "BUTTON_HOLD_DANGER": 4.5,      # ... on a dangerous one (EXIT)
    "BUTTON_SETTLE": 1.5,           # after a screen change: wait this long (hands away!) ...
    "BUTTON_BASELINE_SECONDS": 0.5, # ... then take the picture of the empty buttons for this long
    "BUTTON_RELEASE": 0.6,          # the hand must be away this long before a button works again
    "BUTTON_GAP_TOLERANCE": 0.2,    # the hand may flicker away this long without restarting the hold
    "BUTTON_FIRE_DELAY": 0.3,       # the ring is full, but the button fires only this much later: the camera sees a hand that is already gone for a moment, so you can still pull it away
    "BUTTON_DIFF_THR": 28,          # gray-value difference (0..255) that counts as "changed" (was 40: a hand on a bright tile hardly differs from it)
    "BUTTON_TEXT_MODE": True,       # True = a hand is "on the button" when the button's TEXT / picture is covered (brightness changes, shadows, jitter do not count)
    "BUTTON_COVER_FRAC": 0.5,       # ... when this fraction of the text is hidden (0.5 = half of the letters covered); higher = the hand must cover more
    "BUTTON_CAPTURE_MODE": True,    # True = when a module starts (and after AGAIN) one quick picture of all buttons is taken on the EMPTY table; a hand is "brighter than that picture"
    "BUTTON_CAPTURE_SETTLE": 0.5,   # seconds the screen may settle (projector, camera exposure) before the pictures are taken
    "BUTTON_CAPTURE_FRAMES": 10,    # this many pictures (about half a second): their median is the empty-button picture
    "BUTTON_CAPTURE_MAX": 12.0,     # the table is not clear after this many seconds: the old way is used (and the module says so)
    "BUTTON_CAPTURE_TEXT": "Quick adjustment: please clear the table",
    "BUTTON_NAVY_MODE": False,      # False (for now) = the picture of the empty button is compared (worked well). True = "the navy of the button turns bright" - needs a real hand brightness first (see the log line navy of the empty table)
    "BUTTON_NAVY_MULT": 1.6,        # a button pixel counts as 'bright' when it is brighter than  navy * MULT + ADD  (navy = measured at every module start, top of the table)
    "BUTTON_NAVY_ADD": 12,          # (navy about 30 -> bright from about 60; the real brightness of a hand is still to be measured: see the log line 'something on the button')
    "BUTTON_NAVY_LOW": 0.5,         # the navy in use may drift (exposure) within  LOW * start value ... HIGH * start value
    "BUTTON_NAVY_HIGH": 2.0,
    "BUTTON_SETTLE_NAVY": 0.5,      # after a screen change (navy mode): wait this long, then the buttons work (the old picture-taking needed 2 s)
    "BUTTON_HAND_STEP": 30,         # a dark part of the empty button must get this much brighter (gray levels) to count as covered by a hand
    "BUTTON_TEXT_MIN_STD": 5.0,     # the button's picture must have at least this much contrast (gray levels) to be recognised by its text; else brightness is used
    "BUTTON_PRESENT_FRAC": 0.28,    # this fraction of the button zone must be changed = hand on the button (was 0.35)
    "BUTTON_ZONE_SHRINK": 0.2,      # detection zone = button shrunk by this fraction on every side
    "BUTTON_ADAPT_FRAC": 0.08,      # the empty-button picture follows lighting drift only while less than this fraction of the zone differs (a hand covering 20-30 % must not be learned as 'empty')
    "BUTTON_BASELINE_ALPHA": 0.05,  # how fast the empty-button picture follows slow lighting changes
    "BUTTON_STUCK_SECONDS": 6.0,    # a fired button still sees a "hand" after this long: the empty-button picture is stale -> retake it
    "BUTTON_RESETTLE": 0.8,         # a button changed its look (SAVE dim <-> bright): wait this long, then learn the new look
    "BUTTON_ONLY_BRIGHTER": False,  # True = only a BRIGHTER zone counts as a hand. Default False: a hand on the dark button is lit
                                    # by the dark projected color and often looks DARKER than the table
    "BUTTON_MOTION_THR": 5.0,       # gray levels per frame: a zone that changes faster than this is an arm passing by, not a press
    "BUTTON_GLOBAL_SECONDS": 2.5,   # whole picture different (body in the beam): no presses; after this long it becomes the new normal
    "BUTTON_RESTORE_SECONDS": 20.0, # after such a 'new normal': if the old picture of the empty buttons comes back within this
                                    # long (it was only an arm / shadow), the old one is used again at once
    "BUTTON_MOUSE": True,           # the mouse pointer also counts as a hand (testing on the laptop)
}


def opt(name):
    return getattr(config, name, DEFAULTS[name])
