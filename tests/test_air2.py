"""AIR2 files through the Python API and the command line."""

import gzip
import hashlib
import io
import os
import random
import signal
import threading
import warnings
import zipfile
import zlib
from collections import namedtuple
from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image

import airone.orchestrator.orchestrator as orchestrator_module
from airone.api import AirOne
from airone.cli.main import cli
from airone.core import air2
from airone.core.streaming import StreamingCompressor
from airone.exceptions import (
    CompressionError,
    CoreMissingWarning,
    DecompressionError,
    FormatError,
)
from airone.orchestrator.orchestrator import (
    AirOneConfig,
    CompressionOrchestrator,
    _build_default_registry,
)

GOLDEN = Path(__file__).resolve().parent.parent / "core" / "tests" / "golden"
TEXT = b"".join(b"%d. baris ke-%d dari dokumen ini\n" % (i, i * i) for i in range(4000))

# AIRONE_REQUIRE_CORE makes sure that CI does not skip these tests by accident
needs_core = pytest.mark.skipif(
    not air2.is_available() and "AIRONE_REQUIRE_CORE" not in os.environ,
    reason="the Rust core is not installed",
)


def jpeg():
    image = Image.linear_gradient("L").resize((400, 300)).convert("RGB")
    out = io.BytesIO()
    image.save(out, "JPEG", quality=90)
    return out.getvalue()


def make_zip(method=zipfile.ZIP_DEFLATED):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", method) as archive:
        archive.writestr("word/document.xml", b"<?xml version='1.0'?>" + TEXT)
        archive.writestr("word/media/image.jpg", jpeg())
    return out.getvalue()


def make_pdf():
    stream = zlib.compress(TEXT)
    return b"%%PDF-1.4\n1 0 obj\n<</Length %d>>\nstream\n%s\nendstream\nendobj\n%%%%EOF" % (
        len(stream),
        stream,
    )


FILES = {
    "document.pdf": make_pdf,
    "report.docx": make_zip,
    "stored.zip": lambda: make_zip(zipfile.ZIP_STORED),
    "log.gz": lambda: gzip.compress(TEXT, mtime=0),
    "photo.jpg": jpeg,
}


@pytest.fixture
def docx(tmp_path):
    path = tmp_path / "report.docx"
    path.write_bytes(make_zip())
    return path


@pytest.fixture
def without_core(monkeypatch):
    monkeypatch.setattr(air2, "airone_core", None)


@needs_core
@pytest.mark.parametrize("mode", air2.MODES)
@pytest.mark.parametrize("name", FILES)
def test_round_trip(tmp_path, name, mode, monkeypatch):
    # AIR2 also for samples that general compressors make smaller
    monkeypatch.setattr(orchestrator_module, "_WHOLE_MAX", 0)
    source, packed, restored = tmp_path / name, tmp_path / "packed.air", tmp_path / "restored"
    source.write_bytes(FILES[name]())
    app = AirOne(AirOneConfig(mode=mode))
    steps = []
    result = app.compress_file(str(source), str(packed), lambda *step: steps.append(step))
    size = source.stat().st_size

    assert packed.read_bytes()[:4] == b"AIR2"
    assert result.strategy_name == f"air2_{mode}"
    assert result.original_size == size
    assert result.compressed_size == packed.stat().st_size < size
    assert steps[-1] == (size, size)
    assert app.decompress_file(str(packed), str(restored)) == size
    assert restored.read_bytes() == source.read_bytes()


def round_trip(data):
    packed, restored = io.BytesIO(), io.BytesIO()
    air2.airone_core.pack(io.BytesIO(data), len(data), packed)
    packed.seek(0)
    air2.airone_core.unpack(packed, restored)
    assert restored.getvalue() == data
    packed.seek(0)
    return air2.airone_core.info(packed)


@needs_core
@pytest.mark.parametrize("level", range(10))
def test_every_way_to_compress_with_zlib(level):
    for strategy in range(5):  # default, filtered, Huffman only, RLE, fixed codes
        for window, memory in [(31, 8), (31, 9), (25, 1)]:
            encoder = zlib.compressobj(level, zlib.DEFLATED, window, memory, strategy)
            data = encoder.compress(TEXT[:50_000])
            data += encoder.flush(zlib.Z_SYNC_FLUSH) + encoder.compress(TEXT[50_000:])
            round_trip(data + encoder.flush())


class _Unseekable(io.RawIOBase):
    """Makes zipfile write the sizes after the data instead of before it."""

    def __init__(self):
        self.data = b""

    def writable(self):
        return True

    def write(self, data):
        self.data += bytes(data)
        return len(data)


@needs_core
def test_unusual_zip_files():
    streamed = _Unseekable()
    with zipfile.ZipFile(streamed, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("a.xml", TEXT)
        archive.writestr("b.xml", TEXT)
    assert round_trip(streamed.data)["lanes"][2][0] == 2 * len(TEXT)

    large = io.BytesIO()
    with zipfile.ZipFile(large, "w", zipfile.ZIP_DEFLATED) as archive:
        with archive.open("a.xml", "w", force_zip64=True) as member:
            member.write(TEXT)
    assert round_trip(large.getvalue())["lanes"][2][0] == len(TEXT)

    # Encrypted data is not DEFLATE data, whatever the method says
    encrypted = bytearray(make_zip())
    encrypted[6] |= 1
    encrypted[60:2000] = os.urandom(1940)
    round_trip(bytes(encrypted))

    for method in (zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
        round_trip(make_zip(method))


@needs_core
def test_gzip_with_several_members():
    member = gzip.compress(TEXT, mtime=0)
    assert round_trip(member * 3 + b"rest")["lanes"][1][0] == 3 * len(TEXT)


@needs_core
def test_file_type_comes_from_the_content(tmp_path):
    for name, data, expected in [
        ("really.txt", make_zip(), b"AIR2"),
        ("fake.pdf", b"only text " * 100, b"AIR1"),
        ("empty.pdf", b"", b"AIR1"),
    ]:
        (tmp_path / name).write_bytes(data)
        AirOne().compress_file(str(tmp_path / name), str(tmp_path / "out.air"))
        assert (tmp_path / "out.air").read_bytes()[:4] == expected
        AirOne().decompress_file(str(tmp_path / "out.air"), str(tmp_path / "back"))
        assert (tmp_path / "back").read_bytes() == data


def test_both_ways_to_recognise_a_file_agree(tmp_path, monkeypatch):
    if not air2.is_available():
        pytest.skip("the Rust core is not installed")
    samples = [make() for make in FILES.values()]
    samples += [b"", b"P", b"PK\5\6", b"\x1f\x8b", b"\x89PNG\r\n\x1a\n", b"text"]
    samples += [b" " * gap + b"%PDF-1.4" for gap in (1023, 1024, 1025)]
    path = tmp_path / "file"
    answers = []
    for sample in samples:
        path.write_bytes(sample)
        answers.append(air2.supports(str(path)))
    monkeypatch.setattr(air2, "airone_core", None)
    for sample, answer in zip(samples, answers):
        path.write_bytes(sample)
        assert air2.supports(str(path)) == answer


@needs_core
@pytest.mark.parametrize("name", ["mixed.zip", "document.pdf", "long.gz"])
def test_golden_files_open(tmp_path, name):
    AirOne().decompress_file(str(GOLDEN / f"{name}.air"), str(tmp_path / name))
    assert (tmp_path / name).read_bytes() == (GOLDEN / name).read_bytes()


@needs_core
def test_own_registry_is_respected(tmp_path, docx):
    orchestrator = CompressionOrchestrator(registry=_build_default_registry())
    orchestrator.compress_file(str(docx), str(tmp_path / "out.air"))
    assert (tmp_path / "out.air").read_bytes()[:4] == b"AIR1"


def similar_members():
    """Members that are not compressed, and similar to each other."""
    rng = random.Random(1)
    rows = [b"%d;%d\n" % (rng.randrange(10**6), i) for i in range(4000)]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("noise.bin", rng.randbytes(3000))
        for number in range(6):
            zf.writestr(f"{number}.csv", b"".join(rows))
    return buf.getvalue()


@needs_core
def test_never_larger_than_the_general_compressors(tmp_path, docx, monkeypatch):
    path, packed = tmp_path / "data.xlsx", tmp_path / "data.air"
    path.write_bytes(similar_members())
    whole, air2_only = tmp_path / "whole.air", tmp_path / "air2.air"
    general = CompressionOrchestrator(registry=_build_default_registry())
    general.compress_file(str(path), str(whole))
    air2.compress_file(str(path), str(air2_only))

    result = AirOne().compress_file(str(path), str(packed))
    sizes = [file.stat().st_size for file in (packed, whole, air2_only)]
    assert sizes[0] <= min(sizes[1:])
    assert sizes[1] < sizes[2] and result.strategy_name.startswith("traditional_")
    AirOne().decompress_file(str(packed), str(tmp_path / "back"))
    assert (tmp_path / "back").read_bytes() == path.read_bytes()

    # Large files, and those that zstd hardly makes smaller, are not tried twice
    def refuse(*args, **kwargs):
        raise AssertionError("tried twice")

    monkeypatch.setattr(CompressionOrchestrator, "_best_air1", refuse)
    AirOne().compress_file(str(docx), str(packed))
    assert packed.read_bytes()[:4] == air2.MAGIC
    monkeypatch.setattr(orchestrator_module, "_WHOLE_MAX", path.stat().st_size - 1)
    AirOne().compress_file(str(path), str(packed))
    assert packed.read_bytes()[:4] == air2.MAGIC


@needs_core
@pytest.mark.parametrize("output", ["same", "link", "hard link"])
def test_a_file_can_be_compressed_onto_itself(tmp_path, output):
    # Its AIR2 file can be compressed again
    data = (GOLDEN / "long.gz").read_bytes()
    path, back = tmp_path / "data.gz", tmp_path / "back"
    path.write_bytes(data)
    target = path if output == "same" else tmp_path / "other"
    if output == "link":
        target.symlink_to(path)
    elif output == "hard link":
        os.link(path, target)
    result = AirOne().compress_file(str(path), str(target))
    assert result.original_size == len(data)
    AirOne().decompress_file(str(target), str(back))
    assert back.read_bytes() == data


@needs_core
def test_large_videos_are_not_tried_twice(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("video.mp4", random.Random(1).randbytes(9_000_000))
    path = tmp_path / "video.zip"
    path.write_bytes(buf.getvalue())

    def refuse(*args, **kwargs):
        raise AssertionError("tried twice")

    monkeypatch.setattr(CompressionOrchestrator, "_best_air1", refuse, raising=False)
    monkeypatch.setattr(CompressionOrchestrator, "_compress_air1", refuse, raising=False)
    AirOne().compress_file(str(path), str(tmp_path / "video.air"))


def test_without_core_compress_works_and_says_so(tmp_path, docx, without_core):
    packed = tmp_path / "out.air"
    with pytest.warns(CoreMissingWarning, match="releases"):
        AirOne().compress_file(str(docx), str(packed))
    assert packed.read_bytes()[:4] == b"AIR1"
    AirOne().decompress_file(str(packed), str(tmp_path / "back"))
    assert (tmp_path / "back").read_bytes() == docx.read_bytes()

    result = CliRunner().invoke(cli, ["compress", str(docx)])
    assert result.exit_code == 0
    assert "core is not installed" in result.output


def test_without_core_other_files_give_no_warning(tmp_path, without_core):
    (tmp_path / "a.txt").write_bytes(TEXT)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        AirOne().compress_file(str(tmp_path / "a.txt"), str(tmp_path / "a.air"))


def test_without_core_air2_files_cannot_be_opened(tmp_path, without_core):
    with pytest.raises(DecompressionError, match="releases"):
        AirOne().decompress_file(str(GOLDEN / "mixed.zip.air"), str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


@needs_core
def test_core_errors_are_shown_and_not_worked_around(tmp_path, docx, monkeypatch):
    def fail(*args):
        raise air2.airone_core.CoreError("broken")

    monkeypatch.setattr(air2.airone_core, "pack", fail)
    with pytest.raises(CompressionError, match="broken"):
        AirOne().compress_file(str(docx), str(tmp_path / "out.air"))
    assert not (tmp_path / "out.air").exists()


@needs_core
def test_file_that_grows_while_it_is_read(tmp_path, docx, monkeypatch):
    real = os.fstat
    Stat = namedtuple("Stat", "st_size")
    monkeypatch.setattr(air2.os, "fstat", lambda fd: Stat(real(fd).st_size - 1))
    with pytest.raises(CompressionError, match="changed"):
        AirOne().compress_file(str(docx), str(tmp_path / "out.air"))
    assert not (tmp_path / "out.air").exists()


@needs_core
def test_damaged_file_keeps_existing_output(tmp_path):
    data = bytearray((GOLDEN / "mixed.zip.air").read_bytes())
    target = tmp_path / "out"
    target.write_bytes(b"precious")
    for at in range(0, len(data), 997):
        data[at] ^= 1
        (tmp_path / "bad.air").write_bytes(data)
        data[at] ^= 1
        with pytest.raises((DecompressionError, FormatError)):
            AirOne().decompress_file(str(tmp_path / "bad.air"), str(target))
    assert target.read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.air", "out"]


@needs_core
def test_ctrl_c_leaves_nothing_behind(tmp_path):
    source, target = tmp_path / "big.gz", tmp_path / "out.air"
    source.write_bytes(gzip.compress(os.urandom(40_000_000), 1))
    target.write_bytes(b"precious")

    def interrupt(done, total):
        signal.raise_signal(signal.SIGINT)

    with pytest.raises(KeyboardInterrupt):
        AirOne().compress_file(str(source), str(target), interrupt)
    assert target.read_bytes() == b"precious"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["big.gz", "out.air"]


@needs_core
def test_errors_of_the_output_come_through(tmp_path):
    class Full(io.RawIOBase):
        def write(self, data):
            raise OSError(28, "No space left on device")

    with open(GOLDEN / "mixed.zip.air", "rb") as src, pytest.raises(OSError) as error:
        air2.airone_core.unpack(src, Full())
    assert error.value.errno == 28


@needs_core
def test_missing_disk_space_is_noticed_first(tmp_path, monkeypatch):
    Usage = namedtuple("Usage", "free")
    monkeypatch.setattr(air2.shutil, "disk_usage", lambda path: Usage(1000))
    with pytest.raises(DecompressionError, match="Not enough disk space"):
        AirOne().decompress_file(str(GOLDEN / "mixed.zip.air"), str(tmp_path / "out"))
    assert list(tmp_path.iterdir()) == []


def _air_files(tmp_path):
    """One file of every format, with the same content."""
    data = make_zip()
    (tmp_path / "source").write_bytes(data)
    source = str(tmp_path / "source")
    CompressionOrchestrator(registry=_build_default_registry()).compress_file(
        source, str(tmp_path / "AIR1.air")
    )
    StreamingCompressor().compress_file(source, str(tmp_path / "AIRSTREAM1.air"))
    if air2.is_available():
        AirOne().compress_file(source, str(tmp_path / "AIR2.air"))
    return data, sorted(tmp_path.glob("*.air"))


def test_every_format_opens_and_respects_the_size_limit(tmp_path):
    data, paths = _air_files(tmp_path)
    for path in paths:
        assert path.read_bytes().startswith(path.stem.encode())
        out = tmp_path / f"{path.stem}.out"
        for limit in (0, len(data) - 1):
            with pytest.raises(DecompressionError, match="more than allowed"):
                AirOne(AirOneConfig(max_output=limit)).decompress_file(str(path), str(out))
            assert not out.exists()
        AirOne(AirOneConfig(max_output=len(data))).decompress_file(str(path), str(out))
        assert out.read_bytes() == data


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_every_format_can_be_read_from_a_pipe(tmp_path):
    data, paths = _air_files(tmp_path)
    for path in paths:
        pipe = tmp_path / f"{path.stem}.pipe"
        os.mkfifo(pipe)
        writer = threading.Thread(target=pipe.write_bytes, args=(path.read_bytes(),))
        writer.start()
        AirOne().decompress_file(str(pipe), str(tmp_path / "out"))
        writer.join()
        assert (tmp_path / "out").read_bytes() == data


@needs_core
def test_command_line(tmp_path, docx):
    original = hashlib.sha256(docx.read_bytes()).digest()
    sizes = {}
    for mode in air2.MODES:
        result = CliRunner().invoke(cli, ["compress", str(docx), "--mode", mode])
        assert result.exit_code == 0, result.output
        assert f"air2_{mode}" in result.output
        assert "Warning" not in result.output
        sizes[mode] = os.path.getsize(f"{docx}.air")
    assert sizes["small"] <= sizes["standard"]

    out = tmp_path / "out.docx"
    command = ["decompress", f"{docx}.air", "-o", str(out)]
    result = CliRunner().invoke(cli, [*command, "--max-output", "10"])
    assert result.exit_code != 0
    size = docx.stat().st_size
    assert f"Error: The original file has {size} bytes, more than allowed\n" in result.output
    assert not out.exists()
    for limit in ([], ["--max-output", str(10**30)]):
        result = CliRunner().invoke(cli, [*command, *limit])
        assert result.exit_code == 0, result.output
    assert hashlib.sha256(out.read_bytes()).digest() == original
