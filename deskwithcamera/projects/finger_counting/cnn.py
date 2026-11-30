"""CNN on hand PICTURES (no hand points): the second method for the comparison  points  vs  CNN  vs  both.

    python -m projects.finger_counting.cnn --only 2026-11-25                 test (one video learns, the other one is tested) - dark sessions
    python -m projects.finger_counting.cnn --only 2026-11-25 --note "CNN v1"
    python -m projects.finger_counting.cnn --only 2026-11-25 --epochs 6       faster try
    python -m projects.finger_counting.cnn --only 2026-11-25 --pretrained     start from a network pre-trained on millions of pictures (needs internet once)
    python -m projects.finger_counting.cnn --only 2026-11-25 --pretrained --aug strong   stronger augmentation (against over-fitting to one video)
    python -m projects.finger_counting.cnn --only 2026-11-25 --band-max 0.2   keep pictures with up to 20 % button band (default 2 %)
    python -m projects.finger_counting.cnn --only 2026-11-25 --save           also train on ALL these sessions and keep data/cnn.pt
    python -m projects.finger_counting.cnn --only 2026-11-25 --keep-images    pictures of the wrong frames next to the report

Needs the crops:  python -m projects.finger_counting.crops      and PyTorch:  pip install torch torchvision

How it works
- Input: the 96x96 hand picture (data/dataset/crops). The CNN never sees hand points.
- Output: 5 times yes/no (thumb index middle ring pinky); the number of fingers is the sum - like the point model.
- Same honest test as the point model: learn on one video, test on ANOTHER video it has never seen.
- Pictures that show part of the projected button band are left out (the band shows the label text - the CNN could read it),
  and so are the frames of data/dataset/exclude.txt.
- While learning the pictures are mirrored, turned a little, shifted and made brighter / darker (so lighting changes matter less).
- Use only the dark sessions (--only): the old bright sessions have another background and hand shadows.
Results go to the same places as the point model: data/dataset/reports/ (timestamped report, disagreements_<time>.html, history.csv).
"""
import sys
import time
from collections import Counter
from datetime import datetime

import numpy as np

from projects.finger_counting import crops as C
from projects.finger_counting import train as T
from projects.finger_counting.model import DATA_DIR
from projects.finger_counting.recorder import name_of

FINAL = T.FINAL
EPOCHS = 10
BATCH = 64


def load(only=(), skip=(), drop=(), band_max=C.BAND_MAX):
    """All crops of the chosen sessions as one data set (same keys as the point data set, plus img)."""
    parts = []
    for f in sorted(C.CROPS.glob("*.npz")):
        name = f.stem
        if only and not any(o in name for o in only):
            continue
        if any(k in name for k in skip):
            continue
        with np.load(f) as z:
            d = {k: z[k] for k in z.files}
        if "band" not in d:
            print(f"[cnn] {name}: made with an older crops.py (no band marks) - skipped. "
                  f"Make it again:  python -m projects.finger_counting.crops {name}")
            continue
        d["session"] = np.array([name] * len(d["id"]))
        parts.append(d)
    if not parts:
        sys.exit("No crops found for these sessions. Run:  python -m projects.finger_counting.crops")
    d = {k: np.concatenate([p[k] for p in parts]) for k in ("img", "id", "bits", "take", "band", "session")}
    n0 = len(d["id"])
    keep = d["band"] <= band_max
    print("[cnn] share of the picture that is projected button band - pictures above:  "
          + "   ".join(f"{t:.0%}: {int((d['band'] > t).sum())}" for t in (0.0, 0.02, 0.05, 0.10, 0.20, 0.30)))
    print(f"[cnn] {int((~keep).sum())} pictures left out (more than {band_max:.0%} button band; --band-max changes this)")
    ex = FINAL / "exclude.txt"
    if ex.exists():
        gone = {ln.strip() for ln in ex.read_text(encoding="utf-8").splitlines() if ln.strip()}
        k2 = np.array([f"{s}/{i}" not in gone for s, i in zip(d["session"], d["id"])])
        print(f"[cnn] {int((keep & ~k2).sum())} more left out (exclude.txt)")
        keep &= k2
    if drop:
        k3 = np.array([str(b) not in drop for b in d["bits"]])
        print(f"[cnn] shapes left out ({', '.join(sorted(drop))}): {int((keep & ~k3).sum())} pictures")
        keep &= k3
    d = {k: v[keep] for k, v in d.items()}
    print(f"[cnn] sessions used: {', '.join(sorted(set(str(s) for s in d['session'])))}   {len(d['id'])} of {n0} pictures")
    return d


def _torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        return torch, nn, F
    except ImportError:
        sys.exit("PyTorch is missing:  pip install torch torchvision")


def make_net(backbone="scratch"):
    torch, nn, F = _torch()
    if backbone != "scratch":                                             # start from a network that already learned to see (ImageNet)
        import torchvision
        tv = torchvision.models
        if backbone == "resnet18":
            net = tv.resnet18(weights=tv.ResNet18_Weights.DEFAULT)
            net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, 5))
        else:
            net = tv.mobilenet_v3_large(weights=tv.MobileNet_V3_Large_Weights.DEFAULT)
            net.classifier = nn.Sequential(nn.Linear(960, 256), nn.Hardswish(), nn.Dropout(0.3), nn.Linear(256, 5))
        return net

    def blk(i, o, pool=True):
        layers = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
        return nn.Sequential(*(layers + ([nn.MaxPool2d(2)] if pool else [])))

    return nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), blk(128, 128), blk(128, 192, False),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(192, 5))


def _prep(xb):
    """uint8 pictures (B,H,W,3, BGR as OpenCV saved them) -> normalised float tensor (B,3,H,W), RGB, ImageNet mean / std."""
    torch, _, _ = _torch()
    x = torch.from_numpy(np.ascontiguousarray(xb[..., ::-1])).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


def _augment(x, strong=False):
    """x: (B,3,H,W) normalised. Basic: mirror, small turn / zoom / shift, brightness / contrast / colour.
    strong (--aug strong): bigger turn / zoom / shift, shear, stronger colour change, blur, noise and a random patch cut out
    (so the CNN cannot rely on one detail, one lighting or one hand position of a single video)."""
    torch, _, F = _torch()
    B = x.shape[0]
    flip = torch.rand(B) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(3), x)
    turn, zoom, move, shear_a, col = (35, 0.35, 0.4, 0.25, 0.3) if strong else (15, 0.2, 0.16, 0.0, 0.16)
    ang = (torch.rand(B) - 0.5) * 2 * np.radians(turn)
    sc = 1 - zoom / 2 + torch.rand(B) * zoom
    tx, ty = (torch.rand(B) - 0.5) * move, (torch.rand(B) - 0.5) * move
    sh = (torch.rand(B) - 0.5) * 2 * shear_a
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin + sh, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    gain = (0.7 + torch.rand(B, 1, 1, 1) * 0.6) * (1 - col / 2 + torch.rand(B, 3, 1, 1) * col)
    x = x * gain + (torch.rand(B, 1, 1, 1) - 0.5) * 0.6
    if strong:
        m = (torch.rand(B) < 0.3).view(B, 1, 1, 1)
        x = torch.where(m, F.avg_pool2d(x, 3, 1, 1), x)                                    # a little blur
        m = (torch.rand(B) < 0.3).view(B, 1, 1, 1)
        x = x + torch.randn_like(x) * 0.15 * m                                              # noise
        H, W = x.shape[2:]
        for b in range(B):                                                                  # cut out one random patch
            if np.random.rand() < 0.4:
                h, w = np.random.randint(H // 8, H // 3), np.random.randint(W // 8, W // 3)
                y0, x0 = np.random.randint(0, H - h), np.random.randint(0, W - w)
                x[b, :, y0:y0 + h, x0:x0 + w] = 0
    return x


def fit(imgs, Y, epochs=EPOCHS, seed=0, log="", backbone="scratch", strong=False):
    torch, nn, F = _torch()
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, __import__("os").cpu_count() or 1))
    net = make_net(backbone)
    top = 3e-3 if backbone == "scratch" else 1e-3
    opt = torch.optim.AdamW(net.parameters(), lr=top / 3, weight_decay=1e-4)
    steps = epochs * ((len(imgs) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=top, total_steps=steps)
    yt = torch.from_numpy(Y).float()
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        net.train()
        t0, tot = time.time(), 0.0
        order = rng.permutation(len(imgs))
        for k in range(0, len(order), BATCH):
            idx = np.sort(order[k:k + BATCH])
            x = _augment(_prep(imgs[idx]), strong)
            loss = F.binary_cross_entropy_with_logits(net(x), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
        print(f"[cnn] {log} epoch {ep + 1}/{epochs}   loss {tot / len(imgs):.4f}   ({time.time() - t0:.0f} s)", flush=True)
    return net


def predict(net, imgs, prob=False):
    """Hard answers (0 / 1 per finger), or with prob=True the probability of 'finger is out' (for fuse.py)."""
    torch, _, _ = _torch()
    net.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(imgs), 256):
            z = net(_prep(imgs[k:k + 256]))
            out.append(torch.sigmoid(z).numpy() if prob else (z > 0).int().numpy())
    return np.vstack(out)


def main(argv):
    def opt_list(name):
        return [x for x in argv[argv.index(name) + 1].split(",") if x] if name in argv else []
    only, skip, drop = opt_list("--only"), opt_list("--skip"), set(opt_list("--drop"))
    epochs = int(argv[argv.index("--epochs") + 1]) if "--epochs" in argv else EPOCHS
    note = argv[argv.index("--note") + 1] if "--note" in argv else ""
    backbone = "resnet18" if "--backbone" in argv and argv[argv.index("--backbone") + 1] == "resnet18" else \
               ("mobilenet" if "--pretrained" in argv or "--backbone" in argv else "scratch")
    band_max = float(argv[argv.index("--band-max") + 1]) if "--band-max" in argv else C.BAND_MAX
    strong = "--aug" in argv and argv[argv.index("--aug") + 1] == "strong"
    print(f"[cnn] network: {backbone}   augmentation: {'strong' if strong else 'basic'}")
    d = load(only, skip, drop, band_max)
    Y = T.to_y(d["bits"])
    fl = T.folds(d)
    n_sess = len(set(str(s) for s in d["session"]))
    t_all, p_all, pr_all, key_all = [], [], [], []
    t0 = time.time()
    for name, tr, te in fl:
        if not tr.any() or not te.any():
            continue
        print(f"[cnn] {name}: learn on {int(tr.sum())} pictures, test on {int(te.sum())}")
        net = fit(d["img"][tr], Y[tr], epochs, log=name, backbone=backbone, strong=strong)
        t_all.append(Y[te])
        pr = predict(net, d["img"][te], prob=True)
        pr_all.append(pr)
        p_all.append((pr > 0.5).astype(int))
        key_all.append(np.stack([d["session"][te], d["id"][te]], 1))
    t, p = np.vstack(t_all), np.vstack(p_all)
    ex, co, fa = T.scores(t, p)
    tb, pb = T.to_bits(t), T.to_bits(p)
    out = [f"CNN ({backbone}, {"strong" if strong else "basic"} augmentation) on hand pictures: {len(Y)} pictures, {n_sess} session(s), {epochs} epochs    {datetime.now():%Y-%m-%d %H:%M}",
           "Test: " + ", ".join(n for n, _, _ in fl) + "   (the CNN never sees the video it is tested on)", "",
           f"cnn     exact pattern {ex:6.1%}   number of fingers {co:6.1%}   per finger " + " ".join(f"{v:5.1%}" for v in fa)
           + f"    ({time.time() - t0:.0f} s)", "        (per finger order: thumb index middle ring pinky)"]
    out.append("\nScore per test video (each one tested by a CNN that never saw it):")
    pos = 0
    for name, tr, te in fl:
        if not tr.any() or not te.any():
            continue
        n = int(te.sum())
        tt, pp = t[pos:pos + n], p[pos:pos + n]
        pos += n
        out.append(f"  {name:18s} exact pattern {float((tt == pp).all(axis=1).mean()):6.1%}   number of fingers {float((tt.sum(axis=1) == pp.sum(axis=1)).mean()):6.1%}")
    per = {}
    for a, b in zip(tb, pb):
        per.setdefault(a, [0, 0])
        per[a][0] += 1
        per[a][1] += a == b
    out.append("\nShapes the CNN gets wrong most often (share correct):")
    for b, (n, ok) in sorted(per.items(), key=lambda kv: kv[1][1] / kv[1][0])[:10]:
        wrong = Counter(q for a, q in zip(tb, pb) if a == b and q != b).most_common(2)
        out.append(f"  {b}  {name_of(b):34s} {ok / n:6.1%}   mistaken for: {', '.join(f'{q} ({name_of(q)}) {c}x' for q, c in wrong) or '-'}")
    byc = []
    for n in range(6):
        m = t.sum(axis=1) == n
        if m.any():
            byc.append(f"{n}: {float((p[m].sum(axis=1) == n).mean()):.0%}")
    out.append("\nNumber of fingers right, by real number:  " + "   ".join(byc))
    ev = np.array([a in T.EVERYDAY for a in tb])
    ev_acc = float("nan")
    if ev.any():
        ev_acc = float((p[ev].sum(axis=1) == t[ev].sum(axis=1)).mean())
        out.append(f"Everyday counting poses only:  pattern {float((p[ev] == t[ev]).all(axis=1).mean()):.1%},  number {ev_acc:.1%}")
    mix = Counter((a, q) for a, q in zip(tb, pb) if a != q).most_common(8)
    out.append("\nMost frequent mix-ups (real -> predicted):")
    for (a, q), c in mix:
        out.append(f"  {a} -> {q}   {c}x   ({name_of(a)}  ->  {name_of(q)})")
    text = "\n".join(out)
    print("\n" + text)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (FINAL / "reports").mkdir(parents=True, exist_ok=True)
    keys = np.vstack(key_all)                                             # for fuse.py: the answer of the CNN for every test picture
    np.savez_compressed(FINAL / "reports" / f"probs_cnn_{stamp}.npz", session=keys[:, 0], id=keys[:, 1],
                        bits=np.array(tb), p=np.vstack(pr_all).astype(np.float32), note=np.array(note))
    print(f"[cnn] probabilities saved for fuse.py: reports/probs_cnn_{stamp}.npz")
    (FINAL / "reports" / f"cnn_report_{stamp}.txt").write_text((f"Note: {note}\n\n" if note else "") + text, encoding="utf-8")
    hist = FINAL / "reports" / "history.csv"
    new = not hist.exists()
    with open(hist, "a", encoding="utf-8", newline="") as fh:
        if new:
            fh.write("time,frames,sessions,dropped,best_model,exact,number,everyday_number,rule_exact,rule_number,note\n")
        fh.write(f"{stamp},{len(Y)},{n_sess},{'+'.join(sorted(drop))},cnn-{backbone}{'-strongaug' if strong else ''},{ex:.3f},{co:.3f},{ev_acc:.3f},,,\"{note}\"\n")
    gal = T.disagreements(d, t, p, fl, stamp, "--keep-images" in argv)
    print(f"\nWrong frames to look at: {gal}")

    if "--save" in argv:
        import torch
        print("[cnn] learning on ALL these pictures for the saved CNN ...")
        net = fit(d["img"], Y, epochs, log="all", backbone=backbone, strong=strong)
        torch.save(dict(state=net.state_dict(), size=int(d["img"].shape[1]), backbone=backbone,
                        info=f"cnn, {len(Y)} pictures, {n_sess} session(s); tested on unseen videos: pattern {ex:.0%}, number {co:.0%}"),
                   DATA_DIR / "cnn.pt")
        print(f"Saved: {DATA_DIR / 'cnn.pt'}")


if __name__ == "__main__":
    main(sys.argv[1:])
