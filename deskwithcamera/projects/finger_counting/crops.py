"""Hand pictures for the CNN:  cut a small square picture around the hand out of every CONFIRMED frame.

    python -m projects.finger_counting.crops             all confirmed sessions that have no crops yet
    python -m projects.finger_counting.crops [session]   only this session (it is made again)
    python -m projects.finger_counting.crops --size 128  picture size in pixels (default 96)

Result:  data/dataset/crops/<session>.npz   (pictures + label + id, same ids as dataset.npz)
         data/dataset/crops/<session>_check.jpg   a sheet of random crops with their labels: LOOK at it once.

The square is placed with the hand points (the points are only used to find WHERE the hand is, the CNN
never sees them). It is the whole hand with a margin, so a finger pointing at the camera is inside the picture.
Frames you excluded (exclude.txt) are removed later when the CNN is trained, like for the point model.
"""
import json
import sys
from pathlib import Path

import numpy as np

from projects.finger_counting.model import DATA_DIR

VIDEOS = DATA_DIR / "videos"
REVIEW = DATA_DIR / "review"
FINAL = DATA_DIR / "dataset"
CROPS = FINAL / "crops"
SIZE = 96
MARGIN = 1.6                  # square side = hand size * MARGIN
BAND_MAX = 0.02               # share of a picture inside the band above which the CNN leaves it out
MIN_SIDE = 140                # px in the video: never cut smaller than this (a fist is small)


def crop_one(frame, pts, size, band=None):
    """Square picture around the hand, shape (size, size, 3). Outside the video the border is repeated.
    band: optional mask (video size, 255 = projected button band). Returns (picture, share of the picture inside the band)."""
    import cv2
    xy = pts[:, :2]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    side = max(float(max(hi - lo)) * MARGIN, MIN_SIDE)
    cx, cy = (lo + hi) / 2
    s = size / side                                                       # scale: video pixels -> crop pixels
    M = np.array([[s, 0, size / 2 - s * cx], [0, s, size / 2 - s * cy]], np.float32)
    img = cv2.warpAffine(frame, M, (size, size), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    share = 0.0
    if band is not None:
        share = float(cv2.warpAffine(band, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=0).mean() / 255.0)
    return img, share


def _band_mask(session, shape):
    """The projected button band (top of the table, where the label boxes and the text are shown), as a mask in video pixels."""
    import cv2
    from core.opts import opt
    try:
        info = json.loads((VIDEOS / session / "session.json").read_text(encoding="utf-8"))
        Hm = np.array(info["calibration"]["H"], float)
        Hi = np.linalg.inv(Hm)
        top = opt("HUD_FRAC")
    except Exception:
        return None
    def to_cam(p):
        v = Hi @ np.array([p[0], p[1], 1.0])
        return [v[0] / v[2], v[1] / v[2]]
    poly = np.array([to_cam(c) for c in ((0, 0), (1, 0), (1, top), (0, top))], np.int32)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [poly], 255)
    return m


def _sheet(imgs, labels, name, size):
    import cv2
    cols = 8
    n = min(len(imgs), 48)
    tiles = []
    for im, lab in zip(imgs[:n], labels[:n]):
        t = np.ascontiguousarray(im.copy())
        cv2.putText(t, lab, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2)
        cv2.putText(t, lab, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]
    out = CROPS / f"{name}_check.jpg"
    cv2.imwrite(str(out), np.vstack(rows))
    return out


def make(session, size=SIZE, ids_wanted=None):
    import cv2
    rv = REVIEW / session
    cand = rv / "candidates.npz"
    vid = VIDEOS / session / "session.mp4"
    if not cand.exists() or not vid.exists():
        print(f"[crops] {session}: no review data or video - skipped")
        return
    with np.load(cand) as z:
        c = {k: z[k] for k in z.files}
    by_id = {str(i): k for k, i in enumerate(c["id"])}
    ids = [i for i in ids_wanted if i in by_id]
    if not ids:
        print(f"[crops] {session}: no frames of the data set found in candidates.npz")
        return
    order = sorted(ids, key=lambda i: int(c["frame"][by_id[i]]))
    wanted = {int(c["frame"][by_id[i]]): [] for i in order}
    for i in order:
        wanted[int(c["frame"][by_id[i]])].append(i)
    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        sys.exit(f"[crops] could not open {vid}")
    out_ids, imgs, bits, takes, shares = [], [], [], [], []
    band = None
    last, f = max(wanted), -1
    print(f"[crops] {session}: {len(order)} frames ...")
    while f < last:
        if not cap.grab():
            print(f"[crops] the video ends at frame {f}")
            break
        f += 1
        if f not in wanted:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        if band is None:
            band = _band_mask(session, frame.shape)
            if band is None:
                print("[crops] no calibration in session.json: the band share is not computed")
        for i in wanted[f]:
            k = by_id[i]
            im, sh = crop_one(frame, c["P"][k], size, band)
            imgs.append(im)
            shares.append(sh)
            out_ids.append(i)
            bits.append(str(c["bits"][k]))
            takes.append(int(c["take"][k]))
        if len(imgs) % 1000 < len(wanted[f]):
            print(f"[crops]   {len(imgs)} / {len(order)}")
    cap.release()
    CROPS.mkdir(parents=True, exist_ok=True)
    arr = np.array(imgs, np.uint8)
    np.savez_compressed(CROPS / f"{session}.npz", img=arr, id=np.array(out_ids), bits=np.array(bits), take=np.array(takes),
                        size=np.array(size), band=np.array(shares, np.float32))
    pick = np.random.default_rng(0).permutation(len(arr))[:48]
    sheet = _sheet(arr[pick], [bits[k] for k in pick], session, size)
    nb = int((np.array(shares) > BAND_MAX).sum())
    print(f"[crops] {session}: {nb} pictures show part of the projected button band (more than {BAND_MAX:.0%}); "
          f"the CNN training leaves them out, so it cannot read the label text.")
    print(f"[crops] {session}: {len(arr)} pictures ({size}x{size}) -> {CROPS / (session + '.npz')}\n"
          f"        look at this sheet once:  {sheet}")


def main(argv):
    size = int(argv[argv.index("--size") + 1]) if "--size" in argv else SIZE
    args = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--size")]
    f = FINAL / "dataset.npz"
    if not f.exists():
        sys.exit("No final data set yet (dataset build / confirm first).")
    with np.load(f) as z:
        sess, ids = z["session"], z["id"]
    names = sorted(set(str(s) for s in sess))
    if args:
        names = [n for n in names if args[0] in n]
        if not names:
            sys.exit(f"Session {args[0]} is not in the final data set.")
    else:
        names = [n for n in names if not (CROPS / f"{n}.npz").exists()]
        if not names:
            print("[crops] every confirmed session already has crops (give a session name to make it again).")
            return
    for n in names:
        make(n, size, [str(i) for i in ids[sess == n]])


if __name__ == "__main__":
    main(sys.argv[1:])
