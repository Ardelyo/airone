"""A .air file must open again, give back the same bytes, or fail loudly."""

import io
import json
import os
import random
import stat
import struct
import warnings

import pytest
from PIL import Image

from airone.compressors.procedural.gradient import GradientCompressor
from airone.compressors.traditional.brotli import BrotliCompressor
from airone.compressors.traditional.lzma import LZMACompressor
from airone.compressors.traditional.zstd import ZstdCompressor
from airone.core.atomic import atomic_write
from airone.core.file_format import AirFileFormat
from airone.core.verification import verify_lossless
from airone.exceptions import AirOneError, IntegrityWarning
from airone.orchestrator.orchestrator import CompressionOrchestrator, _build_default_registry
from airone.strategy.selector import StrategyCandidate

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX file semantics")

TEXT = b"AirOne keeps every byte. " * 200


def png(red_shift=0, **save_options):
    image = Image.new("RGB", (64, 32))
    image.putdata([(x * 4 % 255 + (red_shift if x == 5 else 0), 0, 0)
                   for _ in range(32) for x in range(64)])
    out = io.BytesIO()
    image.save(out, format="PNG", **save_options)
    return out.getvalue()


def gradient_png():
    """A gradient that GradientCompressor redraws byte for byte."""
    drawn = Image.new("RGB", (400, 100))
    drawn.putdata([(round(255 * (x / 399)),) * 3 for _ in range(100) for x in range(400)])
    out = io.BytesIO()
    drawn.save(out, format="PNG")
    return out.getvalue()


def orchestrator_using(strategy):
    orchestrator = CompressionOrchestrator()
    orchestrator._selector.select = lambda report: [StrategyCandidate(strategy, 1.0, 1, "test")]
    return orchestrator


def write_legacy_air(path, result):
    """The AIR1 layout written before strategy names and hashes were stored."""
    metadata = json.dumps(result.metadata).encode()
    header = struct.pack("<4sHQQQ", b"AIR1", 1, result.original_size,
                         len(result.compressed_data), len(metadata))
    path.write_bytes(header.ljust(512, b"\0") + metadata + result.compressed_data)


# --- exact comparison ------------------------------------------------------

def test_verify_rejects_png_with_slightly_different_pixels():
    assert not verify_lossless(png(), png(red_shift=1))


def test_verify_rejects_png_with_same_pixels_but_other_bytes():
    assert not verify_lossless(png(compress_level=1), png(compress_level=9))


# --- atomic_write ----------------------------------------------------------

def test_atomic_write_creates_the_file(tmp_path):
    with atomic_write(tmp_path / "a") as fh:
        fh.write(b"new")
    assert (tmp_path / "a").read_bytes() == b"new"


def test_atomic_write_failure_keeps_old_file_and_leaves_nothing_behind(tmp_path):
    (tmp_path / "a").write_bytes(b"old")
    with pytest.raises(RuntimeError):
        with atomic_write(tmp_path / "a") as fh:
            fh.write(b"half")
            raise RuntimeError
    assert (tmp_path / "a").read_bytes() == b"old"
    assert os.listdir(tmp_path) == ["a"]


@posix_only
def test_atomic_write_follows_symlinks(tmp_path):
    (tmp_path / "real").write_bytes(b"old")
    (tmp_path / "link").symlink_to("real")
    with atomic_write(tmp_path / "link") as fh:
        fh.write(b"new")
    assert (tmp_path / "link").is_symlink()
    assert (tmp_path / "real").read_bytes() == b"new"


@posix_only
def test_atomic_write_permissions(tmp_path):
    old_umask = os.umask(0o027)
    try:
        with atomic_write(tmp_path / "new") as fh:
            fh.write(b"x")
        (tmp_path / "kept").write_bytes(b"")
        (tmp_path / "kept").chmod(0o604)
        with atomic_write(tmp_path / "kept") as fh:
            fh.write(b"x")
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE((tmp_path / "new").stat().st_mode) == 0o640
    assert stat.S_IMODE((tmp_path / "kept").stat().st_mode) == 0o604


@posix_only
def test_atomic_write_does_not_replace_devices():
    with atomic_write("/dev/null") as fh:
        fh.write(b"x")
    assert stat.S_ISCHR(os.stat("/dev/null").st_mode)


# --- new AIR1 files --------------------------------------------------------

@pytest.mark.parametrize("strategy, data", [
    ("traditional_zstd", TEXT),
    ("traditional_brotli", TEXT),
    ("traditional_lzma", TEXT),
    ("traditional_zstd", b""),
    # one column: with several, the compressor reorders them and verification refuses it
    ("semantic_json", json.dumps([{"id": i * 3} for i in range(900)]).encode()),
    ("procedural_gradient", gradient_png()),
], ids=["zstd", "brotli", "lzma", "empty", "json", "gradient"])
def test_every_strategy_opens_again(tmp_path, strategy, data):
    (tmp_path / "in").write_bytes(data)
    orchestrator = orchestrator_using(strategy)
    result = orchestrator.compress_file(str(tmp_path / "in"), str(tmp_path / "x.air"))
    assert result.strategy_name == strategy
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrityWarning)
        size = CompressionOrchestrator().decompress_file(
            str(tmp_path / "x.air"), str(tmp_path / "out"))
    assert (tmp_path / "out").read_bytes() == data
    assert size == len(data)


def restore_or_error(tmp_path, blob):
    """Restored bytes, or None when AirOne refused the file."""
    (tmp_path / "bad.air").write_bytes(blob)
    out = tmp_path / "bad.out"
    out.write_bytes(b"previous content")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrityWarning)
        try:
            CompressionOrchestrator().decompress_file(str(tmp_path / "bad.air"), str(out))
        except AirOneError:
            assert out.read_bytes() == b"previous content"
            return None
    return out.read_bytes()


def make_air(tmp_path, data, strategy="traditional_zstd"):
    (tmp_path / "in").write_bytes(data)
    orchestrator_using(strategy).compress_file(str(tmp_path / "in"), str(tmp_path / "x.air"))
    return (tmp_path / "x.air").read_bytes()


@pytest.mark.parametrize("strategy", ["traditional_zstd", "traditional_brotli", "traditional_lzma"])
def test_no_flipped_bit_gives_wrong_output(tmp_path, strategy):
    data = b"small file"
    blob = make_air(tmp_path, data, strategy)
    # the padding after the 30 header bytes carries nothing, so one bit is enough
    for bit in [*range(30 * 8), 300 * 8, *range(512 * 8, len(blob) * 8)]:
        damaged = bytearray(blob)
        damaged[bit // 8] ^= 1 << (bit % 8)
        assert restore_or_error(tmp_path, bytes(damaged)) in (None, data), f"bit {bit}"


def test_flipped_bits_in_incompressible_data_are_rejected(tmp_path):
    rng = random.Random(1)
    data = bytes(rng.getrandbits(8) for _ in range(40_000))
    blob = make_air(tmp_path, data)
    for _ in range(300):
        damaged = bytearray(blob)
        damaged[rng.randrange(1000, len(blob))] ^= 1 << rng.randrange(8)
        assert restore_or_error(tmp_path, bytes(damaged)) in (None, data)


def test_truncated_and_foreign_files_are_rejected(tmp_path):
    blob = make_air(tmp_path, TEXT)
    for length in [*range(0, 512, 37), *range(512, len(blob))]:
        assert restore_or_error(tmp_path, blob[:length]) is None, length
    assert restore_or_error(tmp_path, b"just some text " * 100) is None


# --- AIR1 files written by older versions -----------------------------------

@pytest.mark.parametrize("compressor", [ZstdCompressor(), BrotliCompressor(), LZMACompressor()],
                         ids=["zstd", "brotli", "lzma"])
def test_old_files_open_with_a_warning(tmp_path, compressor):
    write_legacy_air(tmp_path / "old.air", compressor.compress(TEXT))
    with pytest.warns(IntegrityWarning, match="cannot be verified"):
        CompressionOrchestrator().decompress_file(str(tmp_path / "old.air"), str(tmp_path / "out"))
    assert (tmp_path / "out").read_bytes() == TEXT


def test_old_gradient_files_open_with_a_stronger_warning(tmp_path):
    result = GradientCompressor().compress(gradient_png())
    assert "strategy_name" not in result.metadata
    write_legacy_air(tmp_path / "old.air", result)
    with pytest.warns(IntegrityWarning, match="may not be identical"):
        CompressionOrchestrator().decompress_file(str(tmp_path / "old.air"), str(tmp_path / "out"))
    assert Image.open(tmp_path / "out").size == (400, 100)


def test_registry_covers_every_strategy_old_files_can_name():
    assert {"traditional_zstd", "traditional_brotli", "traditional_lzma",
            "procedural_gradient"} <= set(_build_default_registry().list_names())
