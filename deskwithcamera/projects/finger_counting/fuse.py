"""Third method: POINTS + PICTURES together (late fusion).

    python -m projects.finger_counting.fuse --only 2026-11-25                 uses the newest CNN answers (reports/probs_cnn_*.npz)
    python -m projects.finger_counting.fuse --only 2026-11-25 --cnn reports/probs_cnn_2026-11-30_12-00-00.npz
    python -m projects.finger_counting.fuse --only 2026-11-25 --note "v3 + extra"   (--model extra|forest|mlp, default extra)

Idea: for every finger the point model says "p % sure it is out", and the CNN says the same from the picture.
The fused answer is the weighted average  w * CNN + (1 - w) * points.  If the two methods make their mistakes
in DIFFERENT places, the average is better than both. (The CNN answers come from  cnn.py  - run it first, it saves them.)

Everything is tested on videos the models never saw (learn on one session, test on the other), and the three methods are
compared on exactly the same pictures. Report: data/dataset/reports/fuse_report_<time>.txt, one row in history.csv.
"""
import sys
from datetime import datetime

import numpy as np

from projects.finger_counting import train as T
from projects.finger_counting.recorder import name_of

FINAL = T.FINAL


def point_probs(d, kind):
    """For every frame of every test session: probability (5 fingers) of the point model that never saw that session."""
    Y = T.to_y(d["bits"])
    out = {}
    for name, tr, te in T.folds(d):
        if not tr.any() or not te.any():
            continue
        Xa, Ya = T.augment(d["X"][tr], Y[tr])
        clf = T.make(kind).fit(Xa, Ya)
        pr = clf.predict_proba(d["X"][te])
        if isinstance(pr, list):                                          # forest / extra: one array per finger
            cols = []
            for k, a in enumerate(pr):
                cls = list(clf.classes_[k])
                cols.append(a[:, cls.index(1)] if 1 in cls else np.zeros(len(a)))
            pr = np.stack(cols, 1)
        for s, i, row in zip(d["session"][te], d["id"][te], pr):
            out[(str(s), str(i))] = row
    return out


def metrics(t, p):
    ex = float((t == p).all(axis=1).mean())
    co = float((t.sum(axis=1) == p.sum(axis=1)).mean())
    return ex, co, (t == p).mean(axis=0)


def main(argv):
    def opt_list(name):
        return [x for x in argv[argv.index(name) + 1].split(",") if x] if name in argv else []
    only, skip = opt_list("--only"), opt_list("--skip")
    kind = argv[argv.index("--model") + 1] if "--model" in argv else "extra"
    note = argv[argv.index("--note") + 1] if "--note" in argv else ""
    if "--cnn" in argv:
        from pathlib import Path
        given = Path(argv[argv.index("--cnn") + 1])
        f = given if given.is_absolute() else (FINAL / given if (FINAL / given).exists() else FINAL / "reports" / given.name)
    else:
        files = sorted((FINAL / "reports").glob("probs_cnn_*.npz"))
        if not files:
            sys.exit("No CNN answers found. Run cnn.py first (it saves reports/probs_cnn_<time>.npz).")
        f = files[-1]
    print(f"[fuse] CNN answers: {f.name}")
    with np.load(f) as z:
        c = {k: z[k] for k in z.files}
    cnn_p = {(str(s), str(i)): row for s, i, row in zip(c["session"], c["id"], c["p"])}

    d = T.load((), only, skip)
    pt_p = point_probs(d, kind)
    bits = {(str(s), str(i)): str(b) for s, i, b in zip(d["session"], d["id"], d["bits"])}
    keys = [k for k in cnn_p if k in pt_p]
    if not keys:
        sys.exit("No picture is in both data sets (same sessions? same --only?).")
    print(f"[fuse] {len(keys)} pictures are in both methods (point model: {len(pt_p)}, CNN: {len(cnn_p)})")
    t = T.to_y([bits[k] for k in keys])
    P = np.array([pt_p[k] for k in keys])
    Cn = np.array([cnn_p[k] for k in keys])
    tb = T.to_bits(t)
    ev = np.array([b in T.EVERYDAY for b in tb])

    def run(prob):
        p = (prob > 0.5).astype(int)
        ex, co, fa = metrics(t, p)
        evn = float((p[ev].sum(axis=1) == t[ev].sum(axis=1)).mean()) if ev.any() else float("nan")
        return p, ex, co, fa, evn

    rows = {}
    for w in [round(x * 0.1, 1) for x in range(11)]:
        rows[w] = run(w * Cn + (1 - w) * P)
    out = [f"Points + pictures fused ({kind} + CNN {f.name}): {len(keys)} test pictures    {datetime.now():%Y-%m-%d %H:%M}",
           "All methods tested on exactly these pictures, on videos they never saw.", "",
           "weight of the CNN   exact pattern   number of fingers   everyday poses (number)   per finger (thumb index middle ring pinky)"]
    for w, (p, ex, co, fa, evn) in rows.items():
        tag = "  <- points only" if w == 0 else ("  <- CNN only" if w == 1 else ("  <- equal mix" if w == 0.5 else ""))
        out.append(f"  w = {w:.1f}           {ex:7.1%}        {co:7.1%}             {evn:7.1%}               "
                   + " ".join(f"{v:5.1%}" for v in fa) + tag)
    best_w = max((w for w in rows if 0 < w < 1), key=lambda w: rows[w][1])
    pb_, cb_, mb_ = rows[0.0][0], rows[1.0][0], rows[best_w][0]
    out.append(f"\nBest mix on this test: w = {best_w:.1f} (chosen on the test pictures themselves, so a little optimistic - the equal mix w = 0.5 is the fair number).")

    ok_p, ok_c = (pb_ == t).all(axis=1), (cb_ == t).all(axis=1)
    out.append("\nWho is right (exact pattern):")
    out.append(f"  both right        {float((ok_p & ok_c).mean()):6.1%}")
    out.append(f"  only points       {float((ok_p & ~ok_c).mean()):6.1%}")
    out.append(f"  only the CNN      {float((~ok_p & ok_c).mean()):6.1%}")
    out.append(f"  both wrong        {float((~ok_p & ~ok_c).mean()):6.1%}")
    out.append(f"  -> if one could always pick the right method: {float((ok_p | ok_c).mean()):.1%}  (upper limit of any fusion)")

    pm = rows[0.5][0]
    per = {}
    for a, p_, q_, m_ in zip(tb, T.to_bits(pb_), T.to_bits(cb_), T.to_bits(pm)):
        r = per.setdefault(a, [0, 0, 0, 0])
        r[0] += 1
        r[1] += a == p_
        r[2] += a == q_
        r[3] += a == m_
    out.append("\nShare correct per shape (exact pattern):      points   CNN   mix 0.5")
    for b, (n, a1, a2, a3) in sorted(per.items(), key=lambda kv: kv[1][3] / kv[1][0])[:12]:
        out.append(f"  {b}  {name_of(b):34s} {a1 / n:6.1%}  {a2 / n:6.1%}  {a3 / n:6.1%}")
    text = "\n".join(out)
    print("\n" + text)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (FINAL / "reports").mkdir(parents=True, exist_ok=True)
    (FINAL / "reports" / f"fuse_report_{stamp}.txt").write_text((f"Note: {note}\n\n" if note else "") + text, encoding="utf-8")
    p5, ex5, co5, _, ev5 = rows[0.5]
    hist = FINAL / "reports" / "history.csv"
    new = not hist.exists()
    with open(hist, "a", encoding="utf-8", newline="") as fh:
        if new:
            fh.write("time,frames,sessions,dropped,best_model,exact,number,everyday_number,rule_exact,rule_number,note\n")
        fh.write(f"{stamp},{len(keys)},{len(set(k[0] for k in keys))},,fuse-{kind}+cnn-w0.5,{ex5:.3f},{co5:.3f},{ev5:.3f},,,\"{note}\"\n")
    print(f"\nReport: {FINAL / 'reports' / f'fuse_report_{stamp}.txt'}")


if __name__ == "__main__":
    main(sys.argv[1:])
