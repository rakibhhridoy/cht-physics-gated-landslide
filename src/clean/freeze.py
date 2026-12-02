"""S05: freeze the cleaning rules. config/FROZEN.txt holds the sha256 of config/cleaning.yaml and every src/clean/*.py,
so any later change to a rule or its code is visible before a held-out fold is scored.

  python -m src.clean.freeze            write config/FROZEN.txt
  python -m src.clean.freeze --check    exit 1 if the rules changed since the freeze
  python -m src.clean.freeze --smoke    print the hashes, write nothing
"""
import argparse
import hashlib
import sys
from datetime import datetime

from src.clean.common import ROOT

OUT = ROOT / "config/FROZEN.txt"


def files():
    return [ROOT / "config/cleaning.yaml"] + sorted(p for p in (ROOT / "src/clean").glob("*.py")
                                                     if not p.name.startswith("._"))


def digest():
    parts, total = [], hashlib.sha256()
    for p in files():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        parts.append(f"{h}  {p.relative_to(ROOT)}")
        total.update(h.encode())
    return total.hexdigest(), parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    total, parts = digest()
    if a.smoke:
        print(total, *parts, sep="\n")
        return
    if a.check:
        frozen = OUT.read_text().split("combined sha256: ")[1].split()[0] if OUT.exists() else None
        print("cleaning rules unchanged" if frozen == total else "CLEANING RULES CHANGED since the freeze")
        sys.exit(0 if frozen == total else 1)
    OUT.write_text(f"# Cleaning rules frozen {datetime.now():%Y-%m-%d %H:%M} (S05), before any held-out fold is scored.\n"
                   f"# Check with: python -m src.clean.freeze --check\ncombined sha256: {total}\n" + "\n".join(parts) + "\n")
    print(f"wrote {OUT}: {total}")


if __name__ == "__main__":
    main()
