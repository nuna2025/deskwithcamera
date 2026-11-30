"""Wrong answers while testing the app  ->  correct them  ->  learn from them.

    1. In the app, when the table shows a WRONG number: press  W  (projector window or camera preview window).
       The camera picture and the hand points of that moment are saved in data/corrections/<time>/ .
    2. python -m projects.finger_counting.corrections gallery      writes data/corrections/gallery.html
       Open it: every saved hand is shown with what the model said. Click the fingers that are REALLY stretched
       (the buttons start with the model's answer, so you only change the wrong ones), click "skip" for unusable
       pictures, then "Save labels.csv" and put the file into data/corrections/ .
    3. python -m projects.finger_counting.corrections confirm      adds the labelled hands to the final data set
       (data/dataset/dataset.npz, session "corrections"). Nothing is added before you ran confirm.
    4. python -m projects.finger_counting.train --only 2026-11-25 --save
       The corrected frames are used for LEARNING only (each counts 5x; --corr-weight N, --no-corr), never for the test,
       so the test numbers stay honest. Compare with the row before in data/dataset/reports/history.csv.

    python -m projects.finger_counting.corrections status          how many are saved / confirmed
"""
import csv
import json
import sys
import time
from datetime import datetime

import numpy as np

from projects.finger_counting import hands as H
from projects.finger_counting.model import DATA_DIR

CORR_DIR = DATA_DIR / "corrections"
FINAL = DATA_DIR / "dataset"
SESSION = "corrections"
NAMES = ("thumb", "index", "middle", "ring", "pinky")


def save_wrong(frame, hands, shown_bits, method, note=""):
    """Called by the app (key W): one folder with the camera picture and, per hand, the points and a crop. Returns the folder name."""
    import cv2
    from projects.finger_counting import dataset as D
    from projects.finger_counting.crops import crop_one
    base = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder, n = CORR_DIR / base, 1
    while folder.exists():                                              # W pressed twice in one second: never overwrite
        n += 1
        folder = CORR_DIR / f"{base}-{n}"
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "frame.png"), frame)
    skel = frame.copy()
    for hd in hands:
        for a, b in D.BONES:
            cv2.line(skel, (int(hd.pts[a, 0]), int(hd.pts[a, 1])), (int(hd.pts[b, 0]), int(hd.pts[b, 1])), (255, 255, 255), 2)
        for k, (x, y, _) in enumerate(hd.pts):
            cv2.circle(skel, (int(x), int(y)), 5, D.FINGER_COLORS[(k - 1) // 4 if k > 0 else 0], -1)
    P = np.array([hd.pts for hd in hands], np.float32)
    np.save(folder / "points.npy", P)
    for k, hd in enumerate(hands):
        cv2.imwrite(str(folder / f"hand{k}.jpg"), crop_one(frame, hd.pts, 192)[0])
        cv2.imwrite(str(folder / f"hand{k}_pts.jpg"), crop_one(skel, hd.pts, 192)[0])
    info = dict(time=datetime.now().isoformat(timespec="seconds"), method=method, hands=[dict(model_said=b) for b in shown_bits])
    (folder / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[corrections] saved {folder.name}  ({len(hands)} hand(s))")
    return folder.name


def _entries():
    """[(folder name, hand index, model said)] of everything saved."""
    out = []
    for f in sorted(CORR_DIR.glob("*/info.json")):
        try:
            info = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k, h in enumerate(info.get("hands", [])):
            if (f.parent / f"hand{k}.jpg").exists() and (f.parent / "points.npy").exists():
                out.append((f.parent.name, k, str(h.get("model_said", "00000"))))
    return out


def _confirmed():
    f = CORR_DIR / "confirmed.txt"
    return {ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()} if f.exists() else set()


def gallery():
    ent = [e for e in _entries() if f"{e[0]}/{e[1]}" not in _confirmed()]
    if not ent:
        print("[corrections] nothing new. In the app press W when the table shows a wrong number.")
        return
    h = ["""<!doctype html><meta charset="utf-8"><title>Corrections</title>
<style>body{font:14px sans-serif;margin:0;background:#f4f4f2}#bar{position:sticky;top:0;background:#222;color:#fff;padding:6px 12px;z-index:5;display:flex;gap:14px;align-items:center}
button{cursor:pointer}.g{display:flex;flex-wrap:wrap;gap:10px;padding:10px}.c{background:#fff;border:3px solid #ccc;padding:6px;width:420px}
.c.skip{opacity:.35;border-color:#d00}.c img{width:200px;height:200px;object-fit:contain;background:#000}.f{display:flex;gap:4px;margin:6px 0}
.f button{flex:1;padding:6px 0;border:2px solid #888;background:#eee}.f button.on{background:#2a7de1;color:#fff;border-color:#165}.said{font-size:12px;color:#555}</style>
<div id="bar"><b>Corrections</b><span>Click the fingers that are REALLY stretched (the start = what the model said). "skip" = unusable.</span>
<button onclick="save()">Save labels.csv</button><span id="n"></span></div><div class="g">"""]
    for folder, k, said in ent:
        h.append(f'<div class="c" data-id="{folder}/{k}" data-said="{said}"><div style="display:flex;gap:6px">'
                 f'<img src="{folder}/hand{k}.jpg"><img src="{folder}/hand{k}_pts.jpg"></div>'
                 f'<div class="said">{folder} - hand {k} - model said {said}</div><div class="f">'
                 + "".join(f'<button data-i="{i}" class="{"on" if said[i] == "1" else ""}" onclick="tg(this)">{NAMES[i]}</button>' for i in range(5))
                 + '</div><button onclick="sk(this)">skip (unusable)</button></div>')
    h.append("""</div><script>
function tg(b){b.classList.toggle('on');cnt()}
function sk(b){b.parentNode.classList.toggle('skip');cnt()}
function bits(c){return [...c.querySelectorAll('.f button')].map(b=>b.classList.contains('on')?'1':'0').join('')}
function cnt(){const cs=[...document.querySelectorAll('.c')];const ch=cs.filter(c=>!c.classList.contains('skip')&&bits(c)!==c.dataset.said).length;
document.getElementById('n').textContent=cs.length+' hands, '+ch+' changed, '+cs.filter(c=>c.classList.contains('skip')).length+' skipped'}
function save(){const rows=[...document.querySelectorAll('.c')].filter(c=>!c.classList.contains('skip')).map(c=>c.dataset.id+','+bits(c)).join('\\n');
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows+'\\n'],{type:'text/plain'}));a.download='labels.csv';a.click()}
cnt()</script>""")
    CORR_DIR.mkdir(parents=True, exist_ok=True)
    out = CORR_DIR / "gallery.html"
    out.write_text("\n".join(h), encoding="utf-8")
    print(f"[corrections] {len(ent)} hand(s) to look at:  {out}\nThen:  put labels.csv into {CORR_DIR}  and run:  python -m projects.finger_counting.corrections confirm")


def confirm():
    lab = CORR_DIR / "labels.csv"
    if not lab.exists():
        sys.exit(f"No labels.csv in {CORR_DIR}. Run 'gallery', click the right fingers, press 'Save labels.csv' and move the file there.")
    rows = []
    for ln in lab.read_text(encoding="utf-8").splitlines():
        if "," in ln:
            key, bits = [x.strip() for x in ln.split(",", 1)]
            if len(bits) == 5 and set(bits) <= {"0", "1"} and "/" in key:
                rows.append((key, bits))
    if not rows:
        sys.exit("labels.csv has no usable line.")
    new = dict(P=[], bits=[], take=[], step=[], id=[], palm=[], rule=[], session=[])
    for key, bits in rows:
        folder, k = key.rsplit("/", 1)
        pf = CORR_DIR / folder / "points.npy"
        if not pf.exists():
            print(f"[corrections] {key}: points.npy missing - skipped")
            continue
        P = np.load(pf)[int(k)]
        new["P"].append(P)
        new["bits"].append(bits)
        new["take"].append(1)
        new["step"].append(0)
        new["id"].append(f"{folder}_h{k}")
        new["palm"].append(H.palm_size(P))
        new["rule"].append("".join("1" if v else "0" for v in H.finger_states(P)))
        new["session"].append(SESSION)
    n = len(new["id"])
    new = dict(P=np.array(new["P"], np.float32).reshape(-1, 21, 3), bits=np.array(new["bits"]), take=np.array(new["take"], int),
               step=np.array(new["step"], int), id=np.array(new["id"]), palm=np.array(new["palm"], np.float32),
               rule=np.array(new["rule"]), session=np.array(new["session"]))
    FINAL.mkdir(parents=True, exist_ok=True)
    f = FINAL / "dataset.npz"
    if f.exists():
        with np.load(f) as z:                                           # read everything and CLOSE the file (Windows cannot replace an open file)
            old = {k: z[k] for k in z.files}
        drop = np.isin(old["id"], new["id"]) & (old["session"] == SESSION)    # a corrected frame that was confirmed before is replaced
        merged = {k: np.concatenate([old[k][~drop], new[k]]) for k in new}
    else:
        merged = new
    tmp = FINAL / "dataset_tmp.npz"
    np.savez_compressed(tmp, **merged)
    for attempt in range(10):
        try:
            tmp.replace(f)
            break
        except PermissionError:
            if attempt == 9:
                sys.exit("Could not replace dataset.npz (a program has it open - close the app and try again).")
            time.sleep(1)
    done = _confirmed() | {key for key, _ in rows}
    (CORR_DIR / "confirmed.txt").write_text("\n".join(sorted(done)) + "\n", encoding="utf-8")
    lab.replace(CORR_DIR / f"labels_{datetime.now():%Y-%m-%d_%H-%M-%S}.csv")          # keep the labels as a record
    ch = sum(1 for (key, bits), r in zip(rows, new["rule"]) if r != bits)
    print(f"[corrections] {n} corrected hand(s) added to the final data set (session '{SESSION}'). "
          f"Total corrections now: {int((merged['session'] == SESSION).sum())}.")
    print("Next:  python -m projects.finger_counting.train --only 2026-11-25 --save --note \"with corrections\"")


def status():
    ent = _entries()
    done = _confirmed()
    print(f"[corrections] saved hands: {len(ent)}, already confirmed: {sum(1 for e in ent if f'{e[0]}/{e[1]}' in done)}, "
          f"waiting: {sum(1 for e in ent if f'{e[0]}/{e[1]}' not in done)}")


def main(argv):
    cmd = argv[0] if argv else "status"
    {"gallery": gallery, "confirm": confirm, "status": status}.get(cmd, lambda: print(__doc__))()


if __name__ == "__main__":
    main(sys.argv[1:])
