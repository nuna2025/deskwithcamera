"""Tests whether your camera really obeys a fixed exposure.

Close the app first (the camera can only be used by one program). Then, in the project folder:
    python scripts/camera_probe.py

Part 1 (about 40 s): for each Windows backend (DSHOW, MSMF) and each "manual" mode value, the exposure is set to
several numbers and the picture brightness is measured. If the camera obeys, the brightness changes clearly
(about twice as bright per step of +1) and the line says RESPONDS.
Part 2 (20 s): with the best setting found, the brightness of the whole picture and of one corner is printed
every second. Slowly cover the middle of the table with a white sheet, and take it away again.
If the camera is really locked, the corner value stays almost the same.

Send the console text (or copy it) to Claude.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config   # noqa: E402

SIZE = config.CAMERA_RESOLUTION
EXPOSURES = (-3, -5, -7, -9, -11)


def backends():
    if sys.platform != "win32":
        return [("any", cv2.CAP_ANY)]
    return [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]


def grab_mean(cap, seconds=0.9):
    """Keep reading for a while (so old buffered pictures are gone), return the mean gray of the last pictures."""
    t_end, vals = time.time() + seconds, []
    while time.time() < t_end:
        ok, f = cap.read()
        if ok:
            vals.append(float(cv2.cvtColor(f[::6, ::6], cv2.COLOR_BGR2GRAY).mean()))
    return float(np.mean(vals[-4:])) if vals else -1.0


def corner_and_all(cap):
    ok, f = cap.read()
    if not ok:
        return -1.0, -1.0
    g = cv2.cvtColor(f[::4, ::4], cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    return float(g.mean()), float(g[: h // 8, : w // 8].mean())          # whole picture, top-left corner


def open_cam(flag):
    cap = cv2.VideoCapture(config.CAMERA_INDEX, flag)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
    return cap


def main():
    best = None            # (backend flag, name, auto value, exposure value)
    for name, flag in backends():
        cap = open_cam(flag)
        print(f"\n=== {name} ===")
        if cap is None:
            print("  camera not opened with this backend")
            continue
        grab_mean(cap, 1.5)
        print(f"  start: auto exposure {cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)}, exposure {cap.get(cv2.CAP_PROP_EXPOSURE)}, "
              f"gain {cap.get(cv2.CAP_PROP_GAIN)}, brightness {cap.get(cv2.CAP_PROP_BRIGHTNESS)}")
        print(f"  automatic mode: picture mean {grab_mean(cap):.0f}")
        for auto in (0.25, 1.0):
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, auto)
            means = []
            for e in EXPOSURES:
                cap.set(cv2.CAP_PROP_EXPOSURE, e)
                means.append(grab_mean(cap))
            ok = means[0] > 3 * max(means[-1], 1.0) or (max(means) - min(means)) > 25 and means[0] > means[-1] * 1.5
            print(f"  manual value {auto}: " + "  ".join(f"exp {e}: {m:.0f}" for e, m in zip(EXPOSURES, means)) +
                  ("   -> RESPONDS" if ok else "   -> does NOT respond"))
            if ok and best is None:
                mid = min(range(len(means)), key=lambda i: abs(means[i] - 60))     # exposure that gives a picture mean near 60
                best = (flag, name, auto, EXPOSURES[mid])
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        cap.release()

    if best is None:
        print("\nRESULT: no backend/mode made the brightness follow the exposure value. The camera ignores the manual exposure "
              "-> it must stay automatic (the app protects itself with pauses).")
        return
    flag, name, auto, exp = best
    print(f"\nRESULT: {name} with manual value {auto} obeys. Part 2 uses exposure {exp}.")
    cap = open_cam(flag)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, auto)
    cap.set(cv2.CAP_PROP_EXPOSURE, exp)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    grab_mean(cap, 1.0)
    print("Part 2: cover the middle of the table slowly with a white sheet, then take it away. 20 s ...")
    print("  second   whole picture   corner")
    for s in range(20):
        a, c = corner_and_all(cap)
        for _ in range(8):
            cap.read()
        print(f"  {s:>5}   {a:>12.0f}   {c:>6.0f}")
        time.sleep(0.8)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)       # give the camera back in automatic mode (it keeps the setting after the script ends)
    cap.set(cv2.CAP_PROP_AUTO_WB, 1)
    cap.release()
    print("\nDone (the camera is automatic again). Send this text to Claude.")


if __name__ == "__main__":
    main()
