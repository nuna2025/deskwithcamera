"""Learning curve: how many cards must be shown before the model is right?

Run from the project root (the folder with main.py):

    python -m projects.mushroom.learning_curve --inspect                 # what is in the saved sessions (no experiment)
    python -m projects.mushroom.learning_curve                           # the experiment on ALL saved cards
    python -m projects.mushroom.learning_curve --sessions 2026-11-11 2026-11-12   # only these sessions (prefix is enough)
    python -m projects.mushroom.learning_curve --features hsv hog        # without MobileNet (no PyTorch needed)
    python -m projects.mushroom.learning_curve --max-combos 1000         # more draws per cell (slower, smoother)

The experiment (one-shot learning, nothing is carried over between runs):
  * kp poisonous cards and kn safe cards are drawn as the TRAINING cards (one photo of each, like in the live demo;
    if a card has several photos, a random one is taken) (kp = 1..P-1, kn = 1..S-1: every cell of the table).
  * a model is trained on only these cards; every card that was NOT drawn (poisonous and safe mixed) is the test
    (a card with several photos counts once: the share of its photos that is right).
  * all draws of a cell are used (or MAX random draws when there are too many), the result is the mean / spread of the
    balanced accuracy (mean of the two class recalls, so that 8 vs 13 test cards do not distort it). Chance level = 0.5.
  * 3 feature types (HSV histogram, HOG, MobileNetV2) x 2 classifiers (linear SVM, logistic regression) = 6 combinations.
    All 6 see exactly the same draws, the same scaler and the same C, so the comparison is fair.

Same physical card photographed in several sessions? Then crops of a training card would also be in the test set and the
accuracy is too high. Use --sessions to pick ONE session per set of cards, or give --groups a CSV (columns: name,group;
name as printed by --inspect) - cards with the same group count as ONE card and are always on the same side of the split.

Output (folder --out, default data/learning_curve/): results.csv, heatmaps.png, curves.png and a summary on the screen.
"""
import argparse
import csv
import itertools
import math
import warnings
from pathlib import Path

import numpy as np

from projects.mushroom import settings as cfg
from projects.mushroom.dataset import list_sessions, load_cards
from projects.mushroom.models import get_model

FEATURES = {"hsv": 1, "mobilenet": 2, "hog": 3}                     # name -> model id (only its feature extractor is used)
FEATURE_TITLES = {"hsv": "HSV histogram", "mobilenet": "MobileNetV2", "hog": "HOG"}
CLASSIFIERS = ("svm", "logreg")
CLASSIFIER_TITLES = {"svm": "Linear SVM", "logreg": "Logistic regression"}


# ------------------------------------------------------------------ data
def read_groups(groups_file):
    group_of = {}
    with open(groups_file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            group_of[row["name"].strip()] = row["group"].strip()
    return group_of


def card_signatures(images):
    """A tiny colour picture of the middle of every card (the paper margin is cut away), normalised, in the 4 rotations."""
    import cv2
    vs = []
    for im in images:
        h, w = im.shape[:2]
        c = im[int(0.15 * h):int(0.85 * h), int(0.15 * w):int(0.85 * w)]
        t = cv2.GaussianBlur(cv2.resize(c, (32, 32), interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.float32)
        rots = []
        for r in range(4):
            v = np.rot90(t, r).reshape(-1)
            v = v - v.mean()
            rots.append(v / (np.linalg.norm(v) + 1e-6))
        vs.append(rots)
    return np.array(vs)                                             # (N, 4, 3072)


def auto_groups(images, labels, names, thr):
    """Finds the images that show the SAME physical card (any session, any of the 4 rotations): the similarity of the little
    colour pictures is >= thr and the label is the same. Returns {name: group}."""
    V = card_signatures(images)
    n = len(images)
    S = np.max([V[:, 0] @ V[:, r].T for r in range(4)], axis=0)    # best rotation
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] == labels[j] and S[i, j] >= thr:
                parent[find(i)] = find(j)
    roots = {}
    group_of = {}
    for i in range(n):
        r = find(i)
        roots.setdefault(r, f"{'p' if labels[i] == 'poisonous' else 's'}{len(roots) + 1:03d}")
        group_of[names[i]] = roots[r]
    return group_of


def write_groups(group_of, out):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "group"])
        for n, g in group_of.items():
            w.writerow([n, g])


def contact_sheet(images, labels, names, group_of, out):
    """One picture with one card per group (the first image) and how many images it has: look at it with your own eyes."""
    import cv2
    out.mkdir(parents=True, exist_ok=True)
    members = {}
    for i, n in enumerate(names):
        members.setdefault(group_of[n], []).append(i)
    order = sorted(members, key=lambda g: (g[0], g))
    tile, cols = 150, 8
    rows = math.ceil(len(order) / cols)
    sheet = np.full((rows * (tile + 28), cols * tile, 3), 255, np.uint8)
    for k, g in enumerate(order):
        i = members[g][0]
        im = cv2.resize(images[i], (tile - 6, tile - 6), interpolation=cv2.INTER_AREA)
        y, x = (k // cols) * (tile + 28), (k % cols) * tile
        sheet[y:y + tile - 6, x + 3:x + tile - 3] = im
        col = (0, 0, 200) if g[0] == "p" else (0, 120, 0)
        cv2.putText(sheet, f"{g} x{len(members[g])}", (x + 6, y + tile + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    cv2.imwrite(str(out / "cards_overview.png"), sheet)
    return out / "cards_overview.png"


def build_units(names, labels, group_of):
    """Units = physical cards. Without groups every image is its own card."""
    units = {"poisonous": {}, "safe": {}}
    for i, (n, lab) in enumerate(zip(names, labels)):
        units[lab].setdefault(group_of.get(n, n), []).append(i)
    return {lab: list(u.values()) for lab, u in units.items()}


def extract_all(images, kinds):
    feats = {}
    for k in kinds:
        model = get_model(FEATURES[k])
        print(f"  features: {FEATURE_TITLES[k]} ...", flush=True)
        feats[k] = np.array([model.features(im) for im in images], np.float32)
        print(f"    {feats[k].shape[1]} numbers per card")
    return feats


def make_classifier(kind, C, balanced=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    cw = "balanced" if balanced else None
    clf = (LinearSVC(C=C, max_iter=20000, class_weight=cw) if kind == "svm"
           else LogisticRegression(C=C, max_iter=5000, class_weight=cw))
    return make_pipeline(StandardScaler(), clf)


def augment_card(img, rng):
    """One random 'other photo' of the same card (for training only). The HUE is never touched: colour is the signal.
    Small rotation / shift / zoom / mirror, brightness / contrast / gamma, light colour cast, blur, noise."""
    import cv2
    h, w = img.shape[:2]
    ang = rng.uniform(-10, 10)
    sc = rng.uniform(0.92, 1.08)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += rng.uniform(-0.05, 0.05, 2) * (w, h)
    out = cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255), flags=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        out = out[:, ::-1]                                   # a mirrored mushroom is still the same mushroom
    x = out.astype(np.float32) / 255.0
    x = np.power(np.clip(x * rng.uniform(0.75, 1.25) * rng.uniform(0.96, 1.04, 3), 0, 1), rng.uniform(0.8, 1.25))
    x = 255.0 * x
    sig = rng.uniform(0, 1.2)
    if sig > 0.3:
        x = cv2.GaussianBlur(x, (0, 0), sig)
    x = x + rng.normal(0, rng.uniform(0, 6), x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def augmented_features(images, kinds, n, seed=0):
    """{kind: array (n_images, n, dim)}: features of n augmented copies of every image."""
    out = {}
    for k in kinds:
        model = get_model(FEATURES[k])
        print(f"  augmented copies for {FEATURE_TITLES[k]} ({n} per card) ...", flush=True)
        rng = np.random.default_rng([seed, FEATURES[k]])
        out[k] = np.array([[model.features(augment_card(im, rng)) for _ in range(n)] for im in images], np.float32)
    return out


# ------------------------------------------------------------------ draws
def draws(n_p, n_s, kp, kn, max_combos, seed):
    """All (poisonous units, safe units) draws of a cell - or max_combos random ones. The same for every combination."""
    total = math.comb(n_p, kp) * math.comb(n_s, kn)
    if total <= max_combos:
        return list(itertools.product(itertools.combinations(range(n_p), kp), itertools.combinations(range(n_s), kn))), total
    rng = np.random.default_rng([seed, kp, kn])
    seen = set()
    while len(seen) < max_combos:
        seen.add((tuple(sorted(rng.choice(n_p, kp, replace=False).tolist())),
                  tuple(sorted(rng.choice(n_s, kn, replace=False).tolist()))))
    return sorted(seen), total


def run_cell(feature, clf_kind, X, y, units_p, units_s, kp, kn, max_combos, seed, C, XA=None, balanced=False):
    warnings.filterwarnings("ignore")
    combos, total = draws(len(units_p), len(units_s), kp, kn, max_combos, seed)
    accs = []
    for d_idx, (dp, ds) in enumerate(combos):
        rng = np.random.default_rng([seed, kp, kn, d_idx])           # same photo choice for every combination
        train = [units_p[u][rng.integers(len(units_p[u]))] for u in dp] + \
                [units_s[u][rng.integers(len(units_s[u]))] for u in ds]   # ONE photo per card, like in the live demo
        rest = [(1, units_p[u]) for u in range(len(units_p)) if u not in dp] + \
               [(0, units_s[u]) for u in range(len(units_s)) if u not in ds]
        Xtr, ytr = X[train], y[train]
        if XA is not None:                                           # + the augmented copies of the training photos only
            Xtr = np.vstack([Xtr, XA[train].reshape(-1, XA.shape[-1])])
            ytr = np.concatenate([ytr, np.repeat(ytr, XA.shape[1])])
        clf = make_classifier(clf_kind, C, balanced).fit(Xtr, ytr)
        score = {0: [], 1: []}                                        # per test card: share of its photos that is right
        for cls, imgs in rest:
            score[cls].append(float((clf.predict(X[imgs]) == cls).mean()))
        accs.append(0.5 * (np.mean(score[1]) + np.mean(score[0])))
    a = np.array(accs)
    return {"feature": feature, "classifier": clf_kind, "kp": kp, "kn": kn, "draws": len(a), "total": total,
            "mean": float(a.mean()), "std": float(a.std()), "min": float(a.min()),
            "p05": float(np.percentile(a, 5)), "median": float(np.median(a))}


# ------------------------------------------------------------------ reports
def inspect(images, labels, names, thr, out):
    sessions = list_sessions(args_data_dir)
    print("\nSaved sessions (name, safe, poisonous):")
    for n, s_, p in sessions:
        print(f"  {n:22s} safe {s_:3d}   poisonous {p:3d}")
    print(f"\nTotal: {labels.count('safe')} safe + {labels.count('poisonous')} poisonous IMAGES")
    print("\nHow many different cards are there? (depends on how alike two photos must be to count as the same card)")
    for t in (0.75, 0.80, 0.85, 0.90, 0.95):
        u = build_units(names, labels, auto_groups(images, labels, names, t))
        print(f"  similarity >= {t:.2f}:  {len(u['poisonous']):3d} poisonous + {len(u['safe']):3d} safe cards" + ("   <- used" if abs(t - thr) < 1e-9 else ""))
    print("  (the true number is where the count stays about the same over a wide range; check with the picture below)")
    group_of = auto_groups(images, labels, names, thr)
    units = build_units(names, labels, group_of)
    n_p, n_s = len(units["poisonous"]), len(units["safe"])
    print(f"Images that show the same card (similarity >= {thr}) are put together: {n_p} different poisonous + {n_s} different safe cards.")
    sizes = sorted((len(u) for lab in units.values() for u in lab), reverse=True)
    print(f"  images per card: largest {sizes[:8]} ... smallest {sizes[-5:]}")
    write_groups(group_of, out)
    pic = contact_sheet(images, labels, names, group_of, out)
    print(f"\nLook at {pic}: one picture per card (p = poisonous, s = safe, xN = number of images).")
    print("  * Two tiles that show the same card -> the cards were not put together: use a LOWER value, e.g. --inspect --auto-groups 0.80")
    print("  * One tile that mixes different cards -> too much was put together: use a HIGHER value, e.g. --inspect --auto-groups 0.90")
    print(f"List of the groups: {out / 'groups.csv'}  (use it with --groups, edit it by hand if a card is wrong)")


def write_results(rows, out):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarize(rows, thr, n_p, n_s):
    print("\n=== Result: balanced accuracy of the unseen cards (mean +- spread over all draws) ===")
    combos = [(f, c) for f in dict.fromkeys(r["feature"] for r in rows) for c in CLASSIFIERS]
    print(f"\nSame number of cards on both sides (k poisonous + k safe), chance = 0.50, goal = {thr:.2f}")
    print("%-34s" % "k" + "".join("%8d" % k for k in range(1, min(n_p, n_s))))
    for f, c in combos:
        line = "%-34s" % f"{FEATURE_TITLES[f]} + {CLASSIFIER_TITLES[c]}"
        for k in range(1, min(n_p, n_s)):
            r = next((r for r in rows if r["feature"] == f and r["classifier"] == c and r["kp"] == k and r["kn"] == k), None)
            line += "%8s" % (f"{r['mean']:.2f}" if r else "-")
        print(line)
    print(f"\nFewest cards that reach a mean of {thr:.2f}  (worst 5 % of the draws in brackets):")
    for f, c in combos:
        mine = [r for r in rows if r["feature"] == f and r["classifier"] == c]
        eq = [r for r in mine if r["kp"] == r["kn"] and r["mean"] >= thr]
        anyc = [r for r in mine if r["mean"] >= thr]
        name = f"{FEATURE_TITLES[f]} + {CLASSIFIER_TITLES[c]}"
        a = (f"k = {min(eq, key=lambda r: r['kp'])['kp']} per side (p05 {min(eq, key=lambda r: r['kp'])['p05']:.2f})"
             if eq else "never")
        b = (lambda r: f"{r['kp']}+{r['kn']} = {r['kp'] + r['kn']} cards (p05 {r['p05']:.2f})")(
            min(anyc, key=lambda r: (r["kp"] + r["kn"], -r["mean"]))) if anyc else "never"
        print(f"  {name:34s} equal sides: {a:34s} any sides: {b}")


FEATURE_COLORS = {"hsv": "#d62728", "mobilenet": "#1f77b4", "hog": "#2ca02c"}


def plots(rows, out, thr, n_p, n_s, title=""):
    """heatmaps.png: 3 columns (one feature type each) x 2 rows (top SVM, bottom logistic regression), wide, for slides.
    curves.png: the learning curves of all combinations in one picture."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib is not installed: no pictures. pip install matplotlib)")
        return
    present = {r["feature"] for r in rows}
    feats = [f for f in FEATURES if f in present]
    nr, nc = len(CLASSIFIERS), len(feats)
    fig, axes = plt.subplots(nr, nc, figsize=(6.6 * nc, 5.0 * nr), squeeze=False, constrained_layout=True)
    for ci, c in enumerate(CLASSIFIERS):
        for fi, f in enumerate(feats):
            ax = axes[ci][fi]
            M = np.full((n_p - 1, n_s - 1), np.nan)
            for r in rows:
                if r["feature"] == f and r["classifier"] == c:
                    M[r["kp"] - 1, r["kn"] - 1] = r["mean"]
            im = ax.imshow(M, vmin=0.5, vmax=1.0, cmap="viridis", origin="lower", aspect="auto")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if not np.isnan(M[i, j]):
                        ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", fontsize=12, fontweight="bold",
                                color="white" if M[i, j] < 0.72 else "black")
            ax.set_xticks(range(n_s - 1), range(1, n_s), fontsize=11)
            ax.set_yticks(range(n_p - 1), range(1, n_p), fontsize=11)
            ax.set_xlabel("training cards safe (-)", fontsize=12)
            ax.set_ylabel("training cards poisonous (+)", fontsize=12)
            ax.set_title(f"{FEATURE_TITLES[f]} + {CLASSIFIER_TITLES[c]}", fontsize=14, fontweight="bold")
    if title:
        fig.suptitle(title, fontsize=18, fontweight="bold")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label("balanced accuracy on unseen cards (%)", fontsize=12)
    cb.set_ticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], labels=["50", "60", "70", "80", "90", "100"])
    fig.savefig(out / "heatmaps.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6.2))
    styles = {"svm": "--", "logreg": "-"}
    for f in feats:
        for c in CLASSIFIERS:
            pts = sorted((r for r in rows if r["feature"] == f and r["classifier"] == c and r["kp"] == r["kn"]),
                         key=lambda r: r["kp"])
            if not pts:
                continue
            k = [r["kp"] for r in pts]
            m = np.array([r["mean"] for r in pts])
            ax.plot(k, m, styles[c], color=FEATURE_COLORS[f], marker="o", lw=2.4, ms=7,
                    label=f"{FEATURE_TITLES[f]} + {CLASSIFIER_TITLES[c]}")
            if c == "logreg":                            # the numbers at the right end of the lines
                ax.annotate(f"{100 * m[-1]:.0f}", (k[-1], m[-1]), xytext=(8, 0), textcoords="offset points",
                            va="center", fontsize=12, fontweight="bold", color=FEATURE_COLORS[f])
    ax.axhline(0.5, color="gray", lw=1.2, ls=":")
    ax.axhline(thr, color="black", lw=1.2, ls=":")
    xr = min(n_p, n_s) - 0.25
    ax.text(xr, 0.505, "chance (50)", fontsize=11, color="gray", ha="right")
    ax.text(xr, thr + 0.006, f"goal ({100 * thr:.0f})", fontsize=11, ha="right")
    ax.set_xlabel("training cards per side (k poisonous + k safe)", fontsize=13)
    ax.set_ylabel("balanced accuracy on unseen cards", fontsize=13)
    ax.set_yticks(np.arange(0.5, 1.01, 0.1), [f"{v:.0f}" for v in np.arange(50, 101, 10)], fontsize=12)
    ax.set_xticks(range(1, min(n_p, n_s)))
    ax.tick_params(labelsize=12)
    ax.set_ylim(0.45, 0.95)
    ax.set_xlim(0.8, min(n_p, n_s) - 0.2)
    ax.legend(fontsize=12, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    ax.grid(alpha=0.3)
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold")
    fig.savefig(out / "curves.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPictures: {out / 'heatmaps.png'}  and  {out / 'curves.png'}")


def replot(folder, thr):
    """Draw the pictures again from an existing results.csv (no experiment)."""
    folder = Path(folder)
    rows = []
    with open(folder / "results.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("kp", "kn", "draws", "total"):
                r[k] = int(r[k])
            for k in ("mean", "std", "min", "p05", "median"):
                r[k] = float(r[k])
            rows.append(r)
    n_p, n_s = max(r["kp"] for r in rows) + 1, max(r["kn"] for r in rows) + 1
    plots(rows, folder, thr, n_p, n_s)


def _read_results(folder):
    rows = []
    with open(Path(folder) / "results.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["kp"], r["kn"], r["mean"] = int(r["kp"]), int(r["kn"]), float(r["mean"])
            rows.append(r)
    return rows


def compare_runs(folder_a, folder_b):
    """Two finished runs side by side (A = before, B = after). Prints the change at some k and draws compare.png into B."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A, B = _read_results(folder_a), _read_results(folder_b)

    def eq(rows, f, c):
        return {r["kp"]: r["mean"] for r in rows if r["feature"] == f and r["classifier"] == c and r["kp"] == r["kn"]}
    feats = [f for f in FEATURES if any(r["feature"] == f for r in B)]
    print(f"\nA = {folder_a}\nB = {folder_b}\nbalanced accuracy (%) with k poisonous + k safe training cards, A -> B")
    print("%-34s" % "" + "".join("%14s" % f"k={k}" for k in (1, 2, 3, 5, 7)))
    for f in feats:
        for c in CLASSIFIERS:
            a, b = eq(A, f, c), eq(B, f, c)
            line = "%-34s" % f"{FEATURE_TITLES[f]} + {CLASSIFIER_TITLES[c]}"
            for k in (1, 2, 3, 5, 7):
                line += "%14s" % (f"{100 * a[k]:.0f} -> {100 * b[k]:.0f} ({100 * (b[k] - a[k]):+.0f})" if k in a and k in b else "-")
            print(line)
    fig, axes = plt.subplots(1, len(feats), figsize=(6.4 * len(feats), 5.2), squeeze=False, constrained_layout=True)
    for ax, f in zip(axes[0], feats):
        for c, col in (("svm", "#1f77b4"), ("logreg", "#ff7f0e")):
            a, b = eq(A, f, c), eq(B, f, c)
            ks = sorted(set(a) & set(b))
            ax.plot(ks, [a[k] for k in ks], ":", color=col, marker="o", lw=2, label=f"{CLASSIFIER_TITLES[c]} - A")
            ax.plot(ks, [b[k] for k in ks], "-", color=col, marker="o", lw=2.6, label=f"{CLASSIFIER_TITLES[c]} - B")
            ax.annotate(f"{100 * b[ks[-1]]:.0f}", (ks[-1], b[ks[-1]]), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=12, fontweight="bold", color=col)
        ax.axhline(0.5, color="gray", lw=1, ls=":")
        ax.set_title(FEATURE_TITLES[f], fontsize=14, fontweight="bold")
        ax.set_xlabel("training cards per side", fontsize=12)
        ax.set_ylim(0.45, 0.95)
        ax.set_yticks(np.arange(0.5, 0.96, 0.1), [f"{v:.0f}" for v in np.arange(50, 96, 10)])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=10, loc="upper left")
    axes[0][0].set_ylabel("balanced accuracy (%)", fontsize=12)
    out = Path(folder_b) / "compare.png"
    fig.suptitle(f"dotted = A ({Path(folder_a).name})     solid = B ({Path(folder_b).name})", fontsize=12)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPicture: {out}")


# ------------------------------------------------------------------ main
def main():
    global args_data_dir
    ap = argparse.ArgumentParser(description="Learning curve of the card models (one-shot training on k cards).")
    ap.add_argument("--data-dir", help="folder with sessions (default: the project's data folder)")
    ap.add_argument("--sessions", nargs="+", help="only these sessions (a name prefix is enough)")
    ap.add_argument("--groups", help="CSV (name,group): cards with the same group are the same physical card")
    ap.add_argument("--auto-groups", nargs="?", type=float, const=0.85, default=None, metavar="THR",
                    help="find the images of the same physical card by themselves (similarity threshold, default 0.85)")
    ap.add_argument("--features", nargs="+", default=list(FEATURES), choices=list(FEATURES))
    ap.add_argument("--max-combos", type=int, default=300, help="draws per cell (all of them when there are fewer)")
    ap.add_argument("--C", type=float, default=1.0, help="regularization of both classifiers (same for a fair comparison)")
    ap.add_argument("--thr", type=float, default=0.8, help="goal accuracy for the summary")
    ap.add_argument("--jobs", type=int, default=-1, help="parallel processes (-1 = all cores)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="output folder (default: <data>/learning_curve)")
    ap.add_argument("--inspect", action="store_true", help="only list the sessions and possible repeats of cards")
    ap.add_argument("--augment", type=int, default=0, metavar="N",
                    help="train also on N augmented copies (rotation, shift, zoom, mirror, brightness, blur, noise) of every training photo")
    ap.add_argument("--balanced", action="store_true", help="class_weight=balanced in both classifiers")
    ap.add_argument("--compare", nargs=2, metavar=("FOLDER_A", "FOLDER_B"),
                    help="compare two finished runs (e.g. without and with --augment): table + picture, no experiment")
    ap.add_argument("--replot", metavar="FOLDER", help="draw the pictures again from FOLDER/results.csv (no experiment)")
    args = ap.parse_args()
    args_data_dir = args.data_dir
    if args.replot:
        replot(args.replot, args.thr)
        return
    if args.compare:
        compare_runs(args.compare[0], args.compare[1])
        return

    images, labels, names = load_cards(args.data_dir, args.sessions)
    if not images:
        raise SystemExit("No saved cards found (run the capture first or check --data-dir / --sessions).")
    out = Path(args.out) if args.out else Path(cfg.DATA_DIR) / "learning_curve"
    if args.inspect:
        inspect(images, labels, names, args.auto_groups or 0.85, out)
        return
    group_of = {}
    if args.groups:
        group_of = read_groups(args.groups)
    elif args.auto_groups is not None:
        group_of = auto_groups(images, labels, names, args.auto_groups)
        write_groups(group_of, out)
    units = build_units(names, labels, group_of)
    n_p, n_s = len(units["poisonous"]), len(units["safe"])
    print(f"{len(images)} images = {n_p} poisonous + {n_s} safe cards" + (" (same card in several images counted once)" if group_of else ""))
    if n_p < 2 or n_s < 2:
        raise SystemExit("Need at least 2 cards of each kind.")

    feats = extract_all(images, args.features)
    aug = augmented_features(images, args.features, args.augment, args.seed) if args.augment > 0 else {}
    from joblib import Parallel, delayed
    y = np.array([1 if l == "poisonous" else 0 for l in labels])
    cells = [(k, c, kp, kn) for k in args.features for c in CLASSIFIERS
             for kp in range(1, n_p) for kn in range(1, n_s)]
    print(f"\n{len(cells)} cells (up to {args.max_combos} draws each) ...", flush=True)
    rows = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_cell)(k, c, feats[k], y, units["poisonous"], units["safe"], kp, kn, args.max_combos, args.seed, args.C,
                          aug.get(k), args.balanced)
        for k, c, kp, kn in cells)
    write_results(rows, out)
    print(f"Table: {out / 'results.csv'}")
    summarize(rows, args.thr, n_p, n_s)
    plots(rows, out, args.thr, n_p, n_s)


if __name__ == "__main__":
    main()
