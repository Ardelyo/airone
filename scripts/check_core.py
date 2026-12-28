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


def main(action: str, folder: Path) -> None:
    originals = {name: (SAMPLES / name).read_bytes() for name in NAMES}
    if action == "pack":
        folder.mkdir(parents=True)
        for name, data in originals.items():
            with open(folder / f"{name}.air", "wb") as out:
                airone_core.pack(io.BytesIO(data), len(data), out)
        return

    files = sorted(folder.rglob("*.air"))
    if not files:
        sys.exit(f"No .air files below {folder}")
    for path in files:
        restored = io.BytesIO()
        with open(path, "rb") as src:
            airone_core.unpack(src, restored)
        if restored.getvalue() != originals[path.stem]:
            sys.exit(f"{path} differs from the original")
        print("ok", path)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
