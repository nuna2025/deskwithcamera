"""Settings of the mushroom project (project-local; the shared settings are in core/config.py)."""
from pathlib import Path

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"             # sessions are saved to data/sessions/<timestamp>/

# --- Top-down view of the projected area --------------------------------------
BOARD_SIZE = (1280, 720)             # working resolution (w, h) of the rectified view
HUD_FRAC = 0.15                      # (no longer used: the button row + counters need more room, see HUD_FRAC in core/opts.py)

# --- Card detection -----------------------------------------------------------
MIN_SHORT_FRAC = 0.05                # card short side >= 5% of the board width, otherwise it is noise
MAX_LONG_FRAC = 0.30                 # card long side  <= 30% of the board width, bigger = cards touching
MIN_FILL = 0.75                      # blob area / bounding-rectangle area (low = not a rectangle)
OPEN_FRAC = 0.015                    # thin structures narrower than 1.5% of the board width are erased (frame / center line)
EDGE_MARGIN_FRAC = 0.012             # ignore a strip along the board edge (where the projected frame line is)
OTSU_SCALE = 0.4                     # threshold = this fraction of Otsu (lower = dark artwork is kept, more noise)
MIN_DIFF = 24                        # smallest brightness difference to the empty table that counts (was 35: dark navy cards were missed; tested 24 ok, 28 misses them, 20 starts to find the frame lines)
REF_CLEAN_KERNEL_FRAC = 0.25         # cards already on the table when the reference is taken: median window = this fraction of the width
REFERENCE_FRAMES = 10                # frames averaged for the empty-table picture
MIN_TEACH_CARDS = 3                  # LEARN is possible when at least this many cards lie on EACH side (negative and positive)
STABLE_FRAMES = 8                    # cards must stay still this many frames in a row
STABLE_TOL_PX = 6                    # ... moving less than this (in board pixels)

# --- Saved card images ----------------------------------------------------------
CROP_INNER = 0.92                    # keep the inner 92% of a card (no card edge / table)
LONG_SIDE_HORIZONTAL = False         # False = saved card keeps the orientation it has on the table; True = long side always horizontal
CARD_SIZE = 256                      # saved card images are CARD_SIZE x CARD_SIZE (aspect ratio kept, white padding)

# --- Classification model -------------------------------------------------------
MODEL_ID = 1                         # 1 = HSV + Linear SVM, 2 = MobileNetV2 + LogReg, 3 = HOG + Linear SVM, 4 = MobileNetV2 + Linear SVM
AUGMENT_COPIES = 0                   # extra changed copies per teaching card (turned, brighter, shifted ...): 0 = none, 8 = steadier with few cards

# --- Learn & test flow ----------------------------------------------------------
LEARN_USE_SAVED = False              # True = learn from the cards on the table AND all saved sessions; False = only the cards on the table
RING_SHIFT_PX = (19, -20)              # the projected ring/label sit this many BOARD pixels (right, down) off the detected card, to make up for a
                                     # projector/camera misalignment (ring too far left/down -> positive x, negative y). Nudge it in the app with keys 4 6 8 2.
PREDICT_MOVE_TOL_FRAC = 0.025        # a card that moved less than this keeps its result (no new prediction)
