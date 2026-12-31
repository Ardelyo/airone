"""
Check that AIR2 files from one computer open on another. Used by CI.

    python scripts/check_core.py pack FOLDER    write the samples to FOLDER as .air
    python scripts/check_core.py open FOLDER    open every .air file below FOLDER
"""

import io
import sys
from pathlib import Path

import airone_core

SAMPLES = Path(__file__).resolve().parent.parent / "core" / "tests" / "golden"
NAMES = ("mixed.zip", "document.pdf", "long.gz")
# The changes from the first to the second
BASE, NEW = "base.zip", "new.zip"


def main(action: str, folder: Path) -> None:
    originals = {name: (SAMPLES / name).read_bytes() for name in (*NAMES, NEW)}
    base = (SAMPLES / BASE).read_bytes()
    if action == "pack":
        folder.mkdir(parents=True)
        for name in NAMES:
            with open(folder / f"{name}.air", "wb") as out:
                airone_core.pack(io.BytesIO(originals[name]), len(originals[name]), out)
        with open(folder / f"{NEW}.air", "wb") as out:
            if airone_core.pack_patch(base, originals[NEW], out) is None:
                sys.exit("No patch was made")
        return

    files = sorted(folder.rglob("*.air"))
    if not files:
        sys.exit(f"No .air files below {folder}")
    for path in files:
        restored = io.BytesIO()
        with open(path, "rb") as src:
            is_patch = airone_core.base_id(src) is not None
            src.seek(0)
            airone_core.unpack(src, restored, base=io.BytesIO(base) if is_patch else None)
        if is_patch != (path.stem == NEW):
            sys.exit(f"{path} is of the wrong kind")
        if restored.getvalue() != originals[path.stem]:
            sys.exit(f"{path} differs from the original")
        print("ok", path)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
