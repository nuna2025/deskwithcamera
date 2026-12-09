"""Swap the labels of one saved session (poisonous <-> safe), for a session where the cards lay on the wrong sides.

Run from the project root (the folder with main.py):

    python -m projects.mushroom.fix_labels 2026-11-11_135828            # shows what it would do
    python -m projects.mushroom.fix_labels 2026-11-11_135828 --apply    # does it

What changes inside data/sessions/<session>/ :
    cards/safe  <-> cards/poisonous     (the label is the folder name)
    raw/safe    <-> raw/poisonous
    manifest.csv   columns label, file, raw_file are swapped (a copy is kept as manifest_before_swap.csv)
    session.json   the card counts per label are swapped
    labels_swapped.txt   is written with the date, so a second run does nothing (no swapping back by accident)
The picture files themselves (frame, board, overlay, cards) are NOT touched. The column "side" stays as it was
(it says where the card physically lay).
"""
import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

from projects.mushroom import settings as cfg

A, B = "safe", "poisonous"
MARK = "labels_swapped.txt"


def _swap_dirs(parent: Path):
    a, b, tmp = parent / A, parent / B, parent / "_swap_tmp"
    if tmp.exists():
        raise SystemExit(f"{tmp} exists from an earlier run: look into it first")
    if a.exists():
        a.rename(tmp)
    if b.exists():
        b.rename(parent / A)
    if tmp.exists():
        tmp.rename(parent / B)


def _other(label):
    return B if label == A else A if label == B else label


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session folder name (a prefix is enough)")
    ap.add_argument("--apply", action="store_true", help="really do it (without this only a preview)")
    ap.add_argument("--data", help="data folder (default: projects/mushroom/data)")
    args = ap.parse_args()

    root = Path(args.data) if args.data else Path(cfg.DATA_DIR)
    sdir = root / "sessions" if (root / "sessions").is_dir() else root
    found = [d for d in sorted(sdir.iterdir()) if d.is_dir() and d.name.startswith(args.session)] if sdir.is_dir() else []
    if len(found) != 1:
        raise SystemExit(f"{len(found)} sessions match '{args.session}' in {sdir} (need exactly 1)")
    folder = found[0]
    if (folder / MARK).exists():
        raise SystemExit(f"{folder.name}: already swapped ({(folder / MARK).read_text(encoding='utf-8').strip()})")

    n = {lab: len(list((folder / "cards" / lab).glob("*.png"))) for lab in (A, B)}
    print(f"session {folder.name}: {n[A]} safe, {n[B]} poisonous  ->  after: {n[B]} safe, {n[A]} poisonous")
    if not args.apply:
        print("preview only. Run again with --apply to do it.")
        return

    _swap_dirs(folder / "cards")
    if (folder / "raw").is_dir():
        _swap_dirs(folder / "raw")

    man = folder / "manifest.csv"
    if man.exists():
        shutil.copy2(man, folder / "manifest_before_swap.csv")
        with open(man, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        for r in rows:
            old = r["label"]
            new = _other(old)
            r["label"] = new
            for col in ("file", "raw_file"):
                if r.get(col):
                    r[col] = r[col].replace(f"/{old}/", f"/{new}/")
        with open(man, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    info_file = folder / "session.json"
    if info_file.exists():
        info = json.loads(info_file.read_text(encoding="utf-8"))
        cards = info.get("cards", {})
        info["cards"] = {_other(k): v for k, v in cards.items()}
        info_file.write_text(json.dumps(info, indent=2), encoding="utf-8")

    (folder / MARK).write_text(f"{datetime.now().isoformat(timespec='seconds')}  labels poisonous <-> safe swapped "
                               f"(cards lay on the wrong sides)\n", encoding="utf-8")
    print(f"done: {folder.name} is swapped. Old manifest kept as manifest_before_swap.csv")


if __name__ == "__main__":
    main()
