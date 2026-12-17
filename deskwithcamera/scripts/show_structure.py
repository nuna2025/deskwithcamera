"""Prints the whole project structure to the console AND saves it to structure_now.txt.

Run in the project folder:   python scripts/show_structure.py
Then send structure_now.txt (or the console text) to Claude.

For every code file it shows: lines, last change, and a short fingerprint (hash).
Claude can compare the fingerprints with its own files to see if you have the latest version.
It also warns about: same file name in two places (e.g. two config.py), and an old "import config".
"""
import hashlib
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".venv", "venv", "__pycache__", ".git", ".idea", ".vscode", "node_modules", ".mypy_cache"}
CODE_EXT = {".py", ".json", ".txt", ".md"}
DATA_DIRS = {"data", "assets", "simcards"}      # at any depth: shown as one line (count of files), not listed
OUT = ROOT / "structure_now.txt"


def fingerprint(path):
    # line endings (CRLF/LF) are ignored, so the same code gives the same fingerprint on Windows and Linux
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.md5(data).hexdigest()[:8], data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)


def walk(folder, prefix, lines, files):
    entries = sorted([p for p in folder.iterdir() if p.name not in SKIP_DIRS],
                     key=lambda p: (p.is_file(), p.name.lower()))
    for i, p in enumerate(entries):
        last = i == len(entries) - 1
        branch = "└─ " if last else "├─ "
        nxt = prefix + ("   " if last else "│  ")
        if p.is_dir():
            if p.name in DATA_DIRS:
                n = sum(1 for f in p.rglob("*") if f.is_file())
                lines.append(f"{prefix}{branch}{p.name}/   ({n} files, not listed)")
            else:
                lines.append(f"{prefix}{branch}{p.name}/")
                walk(p, nxt, lines, files)
        else:
            if p.suffix.lower() in CODE_EXT:
                fp, n = fingerprint(p)
                when = datetime.fromtimestamp(p.stat().st_mtime).strftime("%m-%d %H:%M")
                lines.append(f"{prefix}{branch}{p.name:<28} {fp}  {n:>5} lines  {when}")
                files.append(p)
            else:
                lines.append(f"{prefix}{branch}{p.name}")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows console: keep the tree characters
    except Exception:
        pass
    lines = [f"PROJECT {ROOT}", f"created {datetime.now():%Y-%m-%d %H:%M}   python {sys.version.split()[0]}", "",
             f"{ROOT.name}/"]
    files = []
    walk(ROOT, "", lines, files)

    warn = []
    names = {}
    for p in files:
        if p.suffix == ".py":
            names.setdefault(p.name, []).append(p.relative_to(ROOT).as_posix())
    for name, where in sorted(names.items()):
        if len(where) > 1 and name not in {"__init__.py", "project.py", "main_module.py", "dataset.py", "settings.py"}:
            warn.append(f"same name in several places: {name} -> {', '.join(where)}")
    for p in files:
        if p.suffix != ".py" or p.name == Path(__file__).name:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^\s*import config\b", text, re.M) or re.search(r"^\s*from config import", text, re.M):
            warn.append(f"old config import in {p.relative_to(ROOT).as_posix()}  (should be: from core import config)")
    if not (ROOT / "core" / "config.py").exists():
        warn.append("core/config.py is MISSING")
    if (ROOT / "config.py").exists():
        warn.append("config.py in the project root exists - the only config should be core/config.py")

    lines += ["", "WARNINGS:" if warn else "WARNINGS: none"]
    lines += [f"  ! {w}" for w in warn]

    try:
        g = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        if g.returncode == 0:
            lines += ["", "GIT STATUS (short):"] + [f"  {x}" for x in g.stdout.splitlines()[:60]]
    except Exception:
        pass

    text = "\n".join(lines)
    print(text)
    OUT.write_text(text + "\n", encoding="utf-8")
    print(f"\n-> saved: {OUT}")


if __name__ == "__main__":
    main()
