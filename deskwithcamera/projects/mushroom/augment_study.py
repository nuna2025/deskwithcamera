r"""Which augmentation helps? Every augmentation alone, in groups, and all together - each case gets its own table + pictures.

Run from the project root (the folder with main.py), same data as learning_curve.py:

    python -m projects.mushroom.augment_study --data-dir simcards\data --groups simcards\groups.csv --out simcards\aug_study

    --features hsv mobilenet hog     which feature types (default all 3)
    --copies 8                       augmented copies added per TRAINING photo (the same number in every case = fair)
    --max-combos 100                 draws per cell (fewer = faster; 300 = as in the main experiment)
    --cases none rotate all          only these cases (names below); default = all
    --force                          redo cases that are already finished (default: they are skipped, so you can stop and continue)
    --balanced                       class_weight=balanced in both classifiers

What a case is: which kinds of augmented copies are added to the training set (the test cards are NEVER changed).
The training photo itself is always used. Every augmentation makes its own copies; a case with several augmentations
mixes them evenly, so that every case adds exactly --copies copies per photo.
The hue is never changed (colour is the signal of the mushrooms).

Output (folder --out): one sub-folder per case with results.csv, heatmaps.png (3 x 2) and curves.png - the title of every
picture names the case - and at the end summary.csv + summary.png (all cases in one table, change against 'none').
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from projects.mushroom import settings as cfg
from projects.mushroom.dataset import load_cards
from projects.mushroom.learning_curve import (CLASSIFIER_TITLES, CLASSIFIERS, FEATURE_TITLES, FEATURES, build_units,
                                              extract_all, plots, read_groups, run_cell, write_results)
from projects.mushroom.models import get_model


# ------------------------------------------------------------------ the augmentations (one random copy each)
def _affine(img, ang=0.0, sc=1.0, dx=0.0, dy=0.0):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += (dx * w, dy * h)
    return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255), flags=cv2.INTER_LINEAR)


def _gain(img, g):
    return np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)


AUG_OPS = {
    "rotate":     lambda im, r: _affine(im, ang=r.uniform(-10, 10)),
    "shift":      lambda im, r: _affine(im, dx=r.uniform(-0.05, 0.05), dy=r.uniform(-0.05, 0.05)),
    "zoom":       lambda im, r: _affine(im, sc=r.uniform(0.92, 1.08)),
    "flip":       lambda im, r: im[:, ::-1].copy(),                                   # mirrored (always the same copy)
    "brightness": lambda im, r: _gain(im, r.uniform(0.7, 1.3)),
    "gamma":      lambda im, r: (255.0 * np.power(im.astype(np.float32) / 255.0, r.uniform(0.7, 1.4))).astype(np.uint8),
    "cast":       lambda im, r: _gain(im, r.uniform(0.92, 1.08, 3)),                  # slight colour cast (per channel gain)
    "blur":       lambda im, r: cv2.GaussianBlur(im, (0, 0), r.uniform(0.5, 1.5)),
    "noise":      lambda im, r: np.clip(im.astype(np.float32) + r.normal(0, r.uniform(3, 9), im.shape), 0, 255).astype(np.uint8),
    "rot90":      lambda im, r: np.rot90(im, int(r.integers(1, 4))).copy(),           # 90 / 180 / 270 degrees
}
DESCRIPTION = {
    "rotate": "small rotation +-10 deg", "shift": "shift +-5 %", "zoom": "zoom 0.92-1.08", "flip": "mirror left/right",
    "brightness": "brightness x0.7-1.3", "gamma": "gamma 0.7-1.4", "cast": "colour cast +-8 %",
    "blur": "blur", "noise": "noise", "rot90": "rotation 90/180/270 deg",
}
GEOMETRIC = ["rotate", "shift", "zoom", "flip"]
PHOTO = ["brightness", "gamma", "cast"]
DEGRADE = ["blur", "noise"]
ALL9 = GEOMETRIC + PHOTO + DEGRADE

CASES = [("none", [], "no augmentation (baseline)")]
CASES += [(op, [op], DESCRIPTION[op]) for op in AUG_OPS]
CASES += [
    ("geometric", GEOMETRIC, "geometric: rotate + shift + zoom + flip"),
    ("photometric", PHOTO, "light: brightness + gamma + colour cast"),
    ("degradation", DEGRADE, "image quality: blur + noise"),
    ("geometric+photometric", GEOMETRIC + PHOTO, "geometric + light"),
    ("photometric+degradation", PHOTO + DEGRADE, "light + image quality"),
    ("geometric+degradation", GEOMETRIC + DEGRADE, "geometric + image quality"),
    ("all", ALL9 + ["rot90"], "ALL augmentations together"),
]


# ------------------------------------------------------------------ banks of augmented features
def build_banks(images, kinds, copies, seed, cache):
    """{kind: {op: array (n_images, copies, dim)}}; stored in the cache folder, so a second run does not compute them again."""
    banks = {}
    for kind in kinds:
        f = cache / f"bank_{kind}_{len(images)}x{copies}_s{seed}.npz"
        if f.exists():
            z = np.load(f)
            banks[kind] = {op: z[op] for op in AUG_OPS}
            print(f"  loaded augmented features {FEATURE_TITLES[kind]} ({f.name})")
            continue
        model = get_model(FEATURES[kind])
        banks[kind] = {}
        for oi, (op, fn) in enumerate(AUG_OPS.items()):
            t0 = time.time()
            rng = np.random.default_rng([seed, FEATURES[kind], oi])
            banks[kind][op] = np.array([[model.features(fn(im, rng)) for _ in range(copies)] for im in images], np.float32)
            print(f"  augmented features {FEATURE_TITLES[kind]} / {op}: {time.time() - t0:.0f} s", flush=True)
        np.savez(f, **banks[kind])
    return banks


def case_features(bank, ops, copies):
    """(n_images, copies, dim): the augmented copies a case adds to every training photo (evenly mixed)."""
    if not ops:
        return None
    cols = [bank[ops[j % len(ops)]][:, j // len(ops)] for j in range(copies)]
    return np.stack(cols, axis=1)


# ------------------------------------------------------------------ summary over all cases
def equal_k_mean(rows, f, c, ks):
    v = [r["mean"] for r in rows if r["feature"] == f and r["classifier"] == c and r["kp"] == r["kn"] and r["kp"] in ks]
    return float(np.mean(v)) if v else float("nan")


def summary(results, feats, out, ks):
    combos = [(f, c) for f in feats for c in CLASSIFIERS]
    names = [n for n, _, _ in CASES if n in results]
    table = {n: [equal_k_mean(results[n], f, c, ks) for f, c in combos] for n in names}
    base = table.get("none")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case"] + [f"{FEATURE_TITLES[f]} + {CLASSIFIER_TITLES[c]}" for f, c in combos])
        for n in names:
            w.writerow([n] + [f"{v:.4f}" for v in table[n]])
    print(f"\n=== Summary: mean balanced accuracy (%) over k = {ks[0]}..{ks[-1]} cards per side (change against 'none') ===")
    head = "%-26s" % "case" + "".join("%17s" % f"{FEATURE_TITLES[f][:9]}+{c[:3]}" for f, c in combos)
    print(head)
    for n in names:
        line = "%-26s" % n
        for i, v in enumerate(table[n]):
            d = f" ({100 * (v - base[i]):+.0f})" if base is not None and n != "none" else ""
            line += "%17s" % f"{100 * v:.1f}{d}"
        print(line)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    M = np.array([table[n] for n in names])
    fig, ax = plt.subplots(figsize=(2.3 * len(combos) + 4, 0.55 * len(names) + 2.5), constrained_layout=True)
    lo = np.nanmin(M)
    im = ax.imshow(M, cmap="viridis", vmin=max(0.5, lo - 0.02), vmax=min(1.0, np.nanmax(M) + 0.01), aspect="auto")
    for i, n in enumerate(names):
        for j in range(len(combos)):
            d = f"\n({100 * (M[i, j] - M[names.index('none'), j]):+.0f})" if "none" in names and n != "none" else ""
            ax.text(j, i, f"{100 * M[i, j]:.0f}{d}".replace("\n", " "), ha="center", va="center", fontsize=11,
                    fontweight="bold", color="white" if M[i, j] < (np.nanmin(M) + np.nanmax(M)) / 2 else "black")
    ax.set_xticks(range(len(combos)), [f"{FEATURE_TITLES[f]}\n{CLASSIFIER_TITLES[c]}" for f, c in combos], fontsize=11)
    ax.set_yticks(range(len(names)), names, fontsize=11)
    ax.xaxis.tick_top()
    ax.set_title(f"mean balanced accuracy (%), k = {ks[0]}..{ks[-1]} cards per side, in brackets: change against 'none'",
                 fontsize=13, fontweight="bold", pad=40)
    fig.savefig(out / "summary.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPicture: {out / 'summary.png'}   Table: {out / 'summary.csv'}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Augmentation study (every augmentation alone and combined).")
    ap.add_argument("--data-dir")
    ap.add_argument("--sessions", nargs="+")
    ap.add_argument("--groups")
    ap.add_argument("--features", nargs="+", default=list(FEATURES), choices=list(FEATURES))
    ap.add_argument("--copies", type=int, default=8, help="augmented copies per training photo (same in every case)")
    ap.add_argument("--max-combos", type=int, default=100)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--thr", type=float, default=0.8)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cases", nargs="+", help="only these cases: " + ", ".join(n for n, _, _ in CASES))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--out", required=False)
    args = ap.parse_args()

    images, labels, names = load_cards(args.data_dir, args.sessions)
    if not images:
        raise SystemExit("No saved cards found (check --data-dir / --sessions).")
    group_of = read_groups(args.groups) if args.groups else {}
    units = build_units(names, labels, group_of)
    n_p, n_s = len(units["poisonous"]), len(units["safe"])
    print(f"{len(images)} images = {n_p} poisonous + {n_s} safe cards")
    if n_p < 2 or n_s < 2:
        raise SystemExit("Need at least 2 cards of each kind.")
    out = Path(args.out) if args.out else Path(cfg.DATA_DIR) / "aug_study"
    out.mkdir(parents=True, exist_ok=True)
    wanted = [c for c in CASES if not args.cases or c[0] in args.cases]
    unknown = set(args.cases or []) - {c[0] for c in CASES}
    if unknown:
        raise SystemExit(f"Unknown case(s): {', '.join(sorted(unknown))}")

    feats = extract_all(images, args.features)
    needs_aug = any(ops for _, ops, _ in wanted)
    banks = build_banks(images, args.features, args.copies, args.seed, out) if needs_aug else {}
    from joblib import Parallel, delayed
    y = np.array([1 if l == "poisonous" else 0 for l in labels])
    results = {}
    for ci, (name, ops, text) in enumerate(wanted, 1):
        folder = out / f"{CASES.index((name, ops, text)):02d}_{name}"
        title = f"Augmentation: {text}" + (f"  ({args.copies} copies per training card)" if ops else "")
        if (folder / "results.csv").exists() and not args.force:
            print(f"\n[{ci}/{len(wanted)}] {name}: already done (use --force to redo)")
            from projects.mushroom.learning_curve import _read_results
            results[name] = _read_results(folder)
            continue
        t0 = time.time()
        print(f"\n[{ci}/{len(wanted)}] {name}: {text}", flush=True)
        cells = [(k, c, kp, kn) for k in args.features for c in CLASSIFIERS for kp in range(1, n_p) for kn in range(1, n_s)]
        XA = {k: case_features(banks[k], ops, args.copies) for k in args.features} if ops else {}
        rows = Parallel(n_jobs=args.jobs)(
            delayed(run_cell)(k, c, feats[k], y, units["poisonous"], units["safe"], kp, kn, args.max_combos, args.seed,
                              args.C, XA.get(k), args.balanced) for k, c, kp, kn in cells)
        folder.mkdir(parents=True, exist_ok=True)
        write_results(rows, folder)
        plots(rows, folder, args.thr, n_p, n_s, title=title)
        results[name] = rows
        print(f"  done in {(time.time() - t0) / 60:.1f} min -> {folder}")
    ks = list(range(3, min(n_p, n_s)))
    summary(results, [f for f in FEATURES if f in args.features], out, ks)


if __name__ == "__main__":
    main()
