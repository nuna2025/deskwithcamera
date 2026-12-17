"""Tests whether the brightness of the camera picture flickers (projector + short exposure = dark bands / dark moments).

Close the app first. Then, in the project folder:
    python scripts/flicker_test.py              (uses the projector screen of the profile "projector")
    python scripts/flicker_test.py window       (shows the test picture on the normal screen instead)

What it does (about 70 s): the projector shows the app's dark blue background, then the background with a big white
patch (like lit cards). For each exposure (-9, -8, -7, -6) the camera is set to manual and about 6 s of pictures are
measured, frame by frame. Nothing may move in front of the camera during the test.

For each line you see:
  flicker  = how much the brightness of the whole picture varies from frame to frame (std in % of the median)
  worst    = the darkest single frame, in % of the median
  bands    = how different the top and the bottom third of the picture are from frame to frame (dark bands)
  Hz       = the strongest repeating rhythm in the brightness (0 = none)
Small numbers are good. If the dark moments of the app are a projector flicker, the numbers are big at -9 and shrink
with longer exposure (-7, -6).

Press ESC to stop. Send the console text to Claude.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config   # noqa: E402

EXPOSURES = (-9, -8, -7, -6)
SECONDS = 6.0


def open_cam():
    flag = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(config.CAMERA_INDEX, flag)
    if not cap.isOpened():
        sys.exit("camera not opened")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_RESOLUTION[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_RESOLUTION[1])
    return cap


def open_screen(profile):
    try:
        import pygame
    except ImportError:
        return None, None
    pygame.init()
    prof = config.PROFILES.get(profile, config.PROFILES["projector"])
    try:
        if prof["fullscreen"]:
            screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN, display=prof["monitor"])
        else:
            screen = pygame.display.set_mode((1000, 600), display=prof["monitor"])
    except Exception as exc:
        print(f"(no test picture: {exc})")
        return None, None
    return pygame, screen


def show(pygame, screen, patch):
    if screen is None:
        return
    screen.fill(config.BG_COLOR)
    if patch:
        w, h = screen.get_size()
        pygame.draw.rect(screen, (215, 215, 215), (w // 4, h // 3, w // 2, h // 3))
    pygame.display.flip()
    for e in pygame.event.get():
        if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
            sys.exit("stopped")


def measure(cap, pygame, screen, patch):
    ts, means, tops, bots = [], [], [], []
    t_end = time.time() + SECONDS
    while time.time() < t_end:
        show(pygame, screen, patch)
        ok, f = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(f[::6, ::6], cv2.COLOR_BGR2GRAY).astype(np.float32)
        h = g.shape[0]
        ts.append(time.time())
        means.append(float(g.mean()))
        tops.append(float(g[: h // 3].mean()))
        bots.append(float(g[2 * h // 3:].mean()))
    return np.array(ts), np.array(means), np.array(tops), np.array(bots)


def summary(ts, m, top, bot):
    if len(m) < 30:
        return "too few pictures"
    med = float(np.median(m))
    flicker = 100.0 * float(m.std()) / max(med, 1.0)
    worst = 100.0 * float(m.min()) / max(med, 1.0)
    bands = 100.0 * float(np.abs((top - bot) - np.median(top - bot)).max()) / max(med, 1.0)
    fps = (len(m) - 1) / max(ts[-1] - ts[0], 1e-6)
    x = m - m.mean()
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), 1.0 / fps)
    spec[:2] = 0                                   # ignore the very slowest drift
    k = int(spec.argmax())
    hz = freqs[k] if spec[k] > 3 * np.median(spec) + 1e-6 and flicker > 1.5 else 0.0
    return (f"mean {med:5.0f}   flicker {flicker:5.1f} %   worst frame {worst:5.0f} %   bands {bands:5.1f} %   "
            f"rhythm {hz:4.1f} Hz   ({fps:.0f} pictures/s)")


def main():
    profile = sys.argv[1] if len(sys.argv) > 1 else "projector"
    pygame, screen = open_screen(profile)
    cap = open_cam()
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    cap.set(cv2.CAP_PROP_GAIN, 0)
    try:
        for patch, name in ((False, "dark blue background"), (True, "background + white patch")):
            print(f"\n--- {name} ---")
            for e in EXPOSURES:
                cap.set(cv2.CAP_PROP_EXPOSURE, e)
                t0 = time.time()
                while time.time() - t0 < 1.0:          # let the new exposure take over
                    show(pygame, screen, patch)
                    cap.read()
                print(f"exposure {e:>3}: " + summary(*measure(cap, pygame, screen, patch)))
    finally:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)      # give the camera back in automatic mode
        cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        cap.release()
        if pygame:
            pygame.quit()
    print("\nDone (the camera is automatic again). Send this text to Claude.")


if __name__ == "__main__":
    main()
