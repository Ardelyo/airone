"""Files for the web tests, made by the Python AirOne: originals, and .air files of
every kind the browser opens. Usage: fixtures.py OUTPUT_DIR
"""

import lzma
import random
import sys
import zipfile
from io import BytesIO
from pathlib import Path

from PIL import Image

from airone.api import AirOne
from airone.compressors.base import CompressionResult
from airone.compressors.traditional.brotli import BrotliCompressor
from airone.compressors.traditional.lzma import LZMACompressor
from airone.compressors.traditional.zstd import ZstdCompressor
from airone.core import air2
from airone.core.file_format import AirFileFormat
from airone.core.streaming import StreamingCompressor
from airone.core.verification import get_hash


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    words = ["laporan", "data", "file", "kirim", "versi", "revisi", "angka", "hasil"]
    paragraphs = [" ".join(rng.choice(words) for _ in range(12)) for _ in range(3000)]

    def docx(lines):
        """Like Word files: XML in several parts that resemble each other."""
        body = "".join(f'<w:p><w:pPr><w:jc w:val="left"/></w:pPr><w:r><w:t>{t}</w:t></w:r></w:p>'
                       for t in lines)
        parts = {"word/document.xml": body, "word/header1.xml": body[:30_000],
                 "word/footer1.xml": body[:30_000], "word/glossary.xml": body[:60_000]}
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            for name, data in parts.items():
                z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
        return buffer.getvalue()

    newer = list(paragraphs)
    newer[100] = "Kalimat yang baru ditambahkan di versi kedua."
    text = "\n".join(paragraphs).encode()
    originals = {
        "old.docx": docx(paragraphs),
        "new.docx": docx(newer),
        "notes.txt": text,
        "random.bin": rng.randbytes(200_000),
        "empty.txt": b"",
    }

    def jpeg(progressive):
        """Like a photo: smooth areas with some grain, which JPEG stores wastefully."""
        side = 600
        grain = rng.randbytes(side * side)
        pixels = bytes((x // 3 + y // 4 + grain[y * side + x] % 24) % 256
                       for y in range(side) for x in range(side))
        buffer = BytesIO()
        Image.frombytes("L", (side, side), pixels).convert("RGB").save(
            buffer, "JPEG", quality=92, progressive=progressive)
        return buffer.getvalue()

    originals["photo.jpg"] = jpeg(False)
    originals["progressive.jpg"] = jpeg(True)
    with_photo = BytesIO(originals["new.docx"])
    with zipfile.ZipFile(with_photo, "a") as z:
        z.writestr(zipfile.ZipInfo("word/media/image1.jpg"), originals["photo.jpg"])
    originals["photo.docx"] = with_photo.getvalue()

    def flat_picture(side):
        """One colour, so that the same bytes come up very many times. It is stored as
        D4 58 BB, which the search for copies samples."""
        picture = BytesIO()
        Image.new("RGB", (side, side), (187, 88, 212)).save(picture, "BMP")
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(zipfile.ZipInfo("word/media/image1.bmp"), picture.getvalue(),
                       compress_type=zipfile.ZIP_DEFLATED)
            z.writestr(zipfile.ZipInfo("word/document.xml"), f"<w:p>{side}</w:p>")
        return buffer.getvalue()

    originals["flat-old.docx"] = flat_picture(1000)
    originals["flat-new.docx"] = flat_picture(1100)
    # Lines that changed a little, a few megabytes of them
    lines = [f"baris {i} nilai {rng.randrange(10**9)} {rng.choice(words)}" for i in range(220_000)]
    originals["long-old.txt"] = "\n".join(lines).encode()
    originals["long-new.txt"] = "\n".join(line.replace("nilai", "angka", 1) for line in lines).encode()
    for name, data in originals.items():
        (out / name).write_bytes(data)

    engine = AirOne()
    air2.compress_file(str(out / "old.docx"), str(out / "old.docx.air"), "standard")
    engine.compress_file(str(out / "new.docx"), str(out / "patch.air"), base=str(out / "old.docx"))

    for label, compressor in [("zstd", ZstdCompressor()), ("brotli", BrotliCompressor()),
                              ("xz", LZMACompressor())]:
        result = compressor.compress(text)
        result.metadata.update(strategy_name=compressor.name if isinstance(compressor.name, str)
                               else "traditional_zstd", sha256=get_hash(text))
        AirFileFormat.write(str(out / f"air1-{label}.air"), result)
        if label == "zstd":
            del result.metadata["sha256"]
            AirFileFormat.write(str(out / "air1-old.air"), result)
            result.metadata.update(sha256="0" * 64)
            AirFileFormat.write(str(out / "air1-wrong-hash.air"), result)
            result.metadata.update(strategy_name="semantic_json", sha256=get_hash(text))
            AirFileFormat.write(str(out / "air1-semantic.air"), result)

    def air1(name, strategy, data, original_size, digest):
        AirFileFormat.write(str(out / name), CompressionResult(
            compressed_data=data, original_size=original_size, compressed_size=len(data),
            strategy_name=strategy, execution_time=0,
            metadata={"strategy_name": strategy, "sha256": digest}))

    # A small file with half a gigabyte inside that says it holds 100 bytes
    compressor = lzma.LZMACompressor()
    chunk = bytes(1 << 24)
    bomb = b"".join([compressor.compress(chunk) for _ in range(32)] + [compressor.flush()])
    air1("air1-xz-bomb.air", "traditional_lzma", bomb, 100, get_hash(bytes(100)))
    # A Brotli stream with a window of 1 GiB, which the Python reader refuses
    air1("air1-brotli-window.air", "traditional_brotli", bytes([0x11, 0xDE]), 0, get_hash(b""))

    StreamingCompressor(window_size=16_000).compress_file(
        str(out / "notes.txt"), str(out / "stream.air"))

    # The tests are about these formats, so they must really be these formats
    for name in ("photo.jpg", "photo.docx"):
        air2.compress_file(str(out / name), str(out / f"{name}.air"), "standard")
    for name in ("old.docx.air", "patch.air", "photo.jpg.air", "photo.docx.air"):
        assert (out / name).read_bytes()[:4] == b"AIR2", name


if __name__ == "__main__":
    main()
