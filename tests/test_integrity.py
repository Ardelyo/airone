"""A .air file must open again, give back the same bytes, or fail loudly."""

import errno
import hashlib
import io
import json
import os
import random
import shutil
import stat
import struct
import time
import tracemalloc
import warnings

import brotli
import pytest
from PIL import Image

from airone.compressors.procedural.gradient import GradientCompressor
from airone.compressors.traditional.brotli import BrotliCompressor
from airone.compressors.traditional.lzma import LZMACompressor
from airone.compressors.traditional.zstd import ZstdCompressor
from airone.core.atomic import atomic_write
from airone.core.file_format import AirFileFormat
from airone.core.streaming import StreamingCompressor
from airone.core.verification import verify_lossless
from airone.exceptions import (
    AirOneError,
    CompressionError,
    DecompressionError,
    IntegrityWarning,
)
from airone.orchestrator.orchestrator import (
    AirOneConfig,
    CompressionOrchestrator,
    _build_default_registry,
)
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
def test_atomic_write_keeps_private_content_private(tmp_path):
    (tmp_path / "secret").write_bytes(b"")
    (tmp_path / "secret").chmod(0o600)
    with atomic_write(tmp_path / "secret") as fh:
        fh.write(b"x")
        fh.flush()
        (temporary,) = tmp_path.glob(".airone-*")
        assert stat.S_IMODE(temporary.stat().st_mode) == 0o600


@posix_only
def test_atomic_write_does_not_replace_a_named_pipe(tmp_path):
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    reader = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with atomic_write(pipe) as fh:
            fh.write(b"new")
        assert os.read(reader, 10) == b"new"
    finally:
        os.close(reader)
    assert stat.S_ISFIFO(pipe.stat().st_mode)


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd")
def test_atomic_write_to_a_pipe_descriptor(tmp_path):
    reader, writer = os.pipe()
    try:
        with atomic_write(f"/dev/fd/{writer}") as fh:
            fh.write(b"new")
        assert os.read(reader, 10) == b"new"
    finally:
        os.close(reader)
        os.close(writer)


def test_atomic_write_respects_read_only_files(tmp_path, monkeypatch):
    (tmp_path / "out").write_bytes(b"old")
    monkeypatch.setattr(os, "access", lambda path, mode: False)  # root may write anything
    with pytest.raises(PermissionError, match="read-only"):
        with atomic_write(tmp_path / "out") as fh:
            fh.write(b"new")
    assert (tmp_path / "out").read_bytes() == b"old"


def test_atomic_write_names_the_output_when_the_folder_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        with atomic_write(tmp_path / "missing" / "out"):
            pass
    assert "airone-" not in str(error.value)


def _failing_open(error_number):
    """open() that cannot create the temporary file next to the output."""
    real_open = open

    def fake(path, mode="r", *args, **kwargs):
        if ".airone-" in str(path):
            raise OSError(error_number, os.strerror(error_number), str(path))
        return real_open(path, mode, *args, **kwargs)
    return fake


def test_atomic_write_works_in_a_folder_that_refuses_new_files(tmp_path, monkeypatch):
    (tmp_path / "out").write_bytes(b"old")
    monkeypatch.setattr("builtins.open", _failing_open(errno.EACCES))
    with atomic_write(tmp_path / "out") as fh:
        fh.write(b"new")
    monkeypatch.undo()
    assert (tmp_path / "out").read_bytes() == b"new"


def test_atomic_write_keeps_old_file_when_the_disk_is_full(tmp_path, monkeypatch):
    (tmp_path / "out").write_bytes(b"old")
    monkeypatch.setattr("builtins.open", _failing_open(errno.ENOSPC))
    with pytest.raises(OSError):
        with atomic_write(tmp_path / "out") as fh:
            fh.write(b"new")
    monkeypatch.undo()
    assert (tmp_path / "out").read_bytes() == b"old"


def test_atomic_write_to_a_file_that_cannot_be_swapped(tmp_path, monkeypatch):
    """A bind-mounted file (common in containers) refuses os.replace."""
    (tmp_path / "out").write_bytes(b"old")

    def busy(source, target):
        raise OSError(errno.EBUSY, "Device or resource busy", source)
    monkeypatch.setattr(os, "replace", busy)
    with atomic_write(tmp_path / "out") as fh:
        fh.write(b"new")
    assert (tmp_path / "out").read_bytes() == b"new"
    assert os.listdir(tmp_path) == ["out"]


@pytest.mark.parametrize("error_number", [errno.EBUSY, errno.EPERM])
@pytest.mark.parametrize("fails_on", ["backup", "copy"])
def test_failed_copy_into_place_keeps_the_old_file(tmp_path, monkeypatch, error_number, fails_on):
    (tmp_path / "out").write_bytes(b"old content")
    real_copy = shutil.copyfile

    def refuse(source, target):
        raise OSError(error_number, os.strerror(error_number), source)

    def full_disk(source, target):
        copying_result = os.path.basename(target) == "out" and not source.endswith(".old")
        if (fails_on == "copy") == copying_result:
            real_copy(source, target)
            with open(target, "r+b") as fh:
                fh.truncate(2)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_copy(source, target)

    monkeypatch.setattr(os, "replace", refuse)
    monkeypatch.setattr(shutil, "copyfile", full_disk)
    with pytest.raises(OSError):
        with atomic_write(tmp_path / "out") as fh:
            fh.write(b"new content")
    assert (tmp_path / "out").read_bytes() == b"old content"
    assert os.listdir(tmp_path) == ["out"]


def test_failure_in_a_folder_that_refuses_new_files_keeps_the_old_file(tmp_path, monkeypatch):
    (tmp_path / "out").write_bytes(b"old")
    monkeypatch.setattr("builtins.open", _failing_open(errno.EACCES))
    with pytest.raises(RuntimeError):
        with atomic_write(tmp_path / "out") as fh:
            fh.write(b"half")
            raise RuntimeError
    monkeypatch.undo()
    assert (tmp_path / "out").read_bytes() == b"old"


def test_disk_full_in_a_folder_that_refuses_new_files_keeps_the_old_file(tmp_path, monkeypatch):
    (tmp_path / "out").write_bytes(b"old content")
    real_copy = shutil.copyfile

    def full_disk(source, target):
        real_copy(source, target)
        if os.path.basename(target) == "out" and not source.endswith(".old"):
            with open(target, "r+b") as fh:
                fh.truncate(2)
            raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("builtins.open", _failing_open(errno.EACCES))
    monkeypatch.setattr(shutil, "copyfile", full_disk)
    with pytest.raises(OSError):
        with atomic_write(tmp_path / "out") as fh:
            fh.write(b"new content")
    monkeypatch.undo()
    assert (tmp_path / "out").read_bytes() == b"old content"


def test_atomic_write_survives_a_refused_chmod(tmp_path, monkeypatch):
    (tmp_path / "out").write_bytes(b"old")

    def refuse(path, mode):
        raise PermissionError(errno.EPERM, "Operation not permitted")
    monkeypatch.setattr(os, "chmod", refuse)
    with atomic_write(tmp_path / "out") as fh:
        fh.write(b"new")
    assert (tmp_path / "out").read_bytes() == b"new"
    assert os.listdir(tmp_path) == ["out"]


@pytest.mark.parametrize("action", ["compress", "decompress"])
def test_failed_write_keeps_existing_output(tmp_path, monkeypatch, action):
    (tmp_path / "in").write_bytes(TEXT)
    orchestrator = CompressionOrchestrator()
    orchestrator.compress_file(str(tmp_path / "in"), str(tmp_path / "x.air"))
    (tmp_path / "out").write_bytes(b"old")

    def full(source, target):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(os, "replace", full)
    source = "in" if action == "compress" else "x.air"
    with pytest.raises(OSError):
        getattr(orchestrator, action + "_file")(str(tmp_path / source), str(tmp_path / "out"))
    assert (tmp_path / "out").read_bytes() == b"old"


# --- new AIR1 files --------------------------------------------------------

@pytest.mark.parametrize("strategy, data", [
    ("traditional_zstd", TEXT),
    ("traditional_brotli", TEXT),
    ("traditional_lzma", TEXT),
    ("traditional_zstd", b""),
    # one column: with several, the compressor reorders them and verification refuses it
    ("semantic_json", json.dumps([{"id": i * 3} for i in range(900)]).encode()),
], ids=["zstd", "brotli", "lzma", "empty", "json"])
def test_every_strategy_opens_again(tmp_path, strategy, data):
    (tmp_path / "in").write_bytes(data)
    orchestrator = orchestrator_using(strategy)
    result = orchestrator.compress_file(str(tmp_path / "in"), str(tmp_path / "x.air"))
    assert result.strategy_name == strategy
    metadata = AirFileFormat.read(tmp_path / "x.air")["metadata"]
    assert metadata["strategy_name"] == strategy
    assert metadata["sha256"] == hashlib.sha256(data).hexdigest()
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrityWarning)
        size = CompressionOrchestrator().decompress_file(
            str(tmp_path / "x.air"), str(tmp_path / "out"))
    assert (tmp_path / "out").read_bytes() == data
    assert size == len(data)


def test_gradient_is_not_used_for_new_files(tmp_path):
    """Redrawn PNG bytes depend on the zlib build, so they may differ elsewhere."""
    (tmp_path / "in").write_bytes(gradient_png())
    with pytest.raises(CompressionError):
        orchestrator_using("procedural_gradient").compress_file(
            str(tmp_path / "in"), str(tmp_path / "x.air"))


def test_rebuilding_strategies_are_verified_even_when_verification_is_off(tmp_path):
    data = json.dumps([{"id": i, "name": f"n{i % 5}"} for i in range(900)], indent=2).encode()
    (tmp_path / "in").write_bytes(data)
    orchestrator = orchestrator_using("semantic_json")
    orchestrator._config = AirOneConfig(always_verify=False)
    with pytest.raises(CompressionError):  # it cannot reproduce the indentation
        orchestrator.compress_file(str(tmp_path / "in"), str(tmp_path / "x.air"))


@posix_only
def test_air_file_can_be_read_from_a_pipe(tmp_path):
    blob = make_air(tmp_path, TEXT)
    assert len(blob) < 4096  # fits in the pipe buffer
    reader, writer = os.pipe()
    os.write(writer, blob)
    os.close(writer)
    CompressionOrchestrator().decompress_file(reader, str(tmp_path / "out"))
    assert (tmp_path / "out").read_bytes() == TEXT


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


@pytest.mark.parametrize("metadata", [b"[1, 2]", b"null", b"[" * 100_000, b"\xff"],
                         ids=["list", "null", "deep", "not-utf8"])
def test_damaged_metadata_is_rejected(tmp_path, metadata):
    header = struct.pack("<4sHQQQ", b"AIR1", 1, 1, 0, len(metadata))
    assert restore_or_error(tmp_path, header.ljust(512, b"\0") + metadata) is None


@pytest.mark.parametrize("lengths", [(2 ** 60, 2), (0, 2 ** 60), (2 ** 63, 2 ** 63)])
def test_impossible_lengths_are_rejected_before_reading(tmp_path, lengths):
    header = struct.pack("<4sHQQQ", b"AIR1", 1, 1, *lengths)
    (tmp_path / "x.air").write_bytes(header.ljust(512, b"\0") + b"{}")
    with pytest.raises(AirOneError, match="truncated"):
        AirFileFormat.read(tmp_path / "x.air")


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


def test_every_old_file_in_a_batch_is_reported(tmp_path):
    for name in ("one", "two", "three"):
        write_legacy_air(tmp_path / f"{name}.air", ZstdCompressor().compress(TEXT))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for name in ("one", "two", "three"):
            CompressionOrchestrator().decompress_file(
                str(tmp_path / f"{name}.air"), str(tmp_path / name))
    messages = [str(w.message) for w in caught if w.category is IntegrityWarning]
    assert [name in m for name, m in zip(("one", "two", "three"), messages)] == [True] * 3


def test_old_file_with_wrong_length_is_rejected(tmp_path):
    result = ZstdCompressor().compress(TEXT)
    result.original_size += 1
    write_legacy_air(tmp_path / "old.air", result)
    with pytest.raises(AirOneError):
        CompressionOrchestrator().decompress_file(str(tmp_path / "old.air"), str(tmp_path / "out"))


def test_unverifiable_file_does_not_replace_a_different_file(tmp_path):
    original = png()
    write_legacy_air(tmp_path / "p.png.air", GradientCompressor().compress(gradient_png()))
    (tmp_path / "p.png").write_bytes(original)
    with pytest.raises(AirOneError, match="already exists"):
        CompressionOrchestrator().decompress_file(
            str(tmp_path / "p.png.air"), str(tmp_path / "p.png"))
    assert (tmp_path / "p.png").read_bytes() == original


@pytest.mark.parametrize("existing", [b"", TEXT], ids=["empty", "same"])
def test_unverifiable_file_may_replace_an_empty_or_equal_file(tmp_path, existing):
    write_legacy_air(tmp_path / "old.air", ZstdCompressor().compress(TEXT))
    (tmp_path / "old").write_bytes(existing)
    with pytest.warns(IntegrityWarning):
        CompressionOrchestrator().decompress_file(str(tmp_path / "old.air"), str(tmp_path / "old"))
    assert (tmp_path / "old").read_bytes() == TEXT


# --- streaming files --------------------------------------------------------

def test_damaged_stream_is_rejected_and_keeps_existing_output(tmp_path):
    rng = random.Random(2)
    (tmp_path / "in").write_bytes(bytes(rng.getrandbits(8) for _ in range(40_000)))
    stream = StreamingCompressor(window_size=16_384)
    stream.compress_file(str(tmp_path / "in"), str(tmp_path / "s.air"))
    blob = bytearray((tmp_path / "s.air").read_bytes())
    blob[-100] ^= 1
    (tmp_path / "s.air").write_bytes(blob)
    (tmp_path / "out").write_bytes(b"old")
    with pytest.raises(AirOneError):
        stream.decompress_file(str(tmp_path / "s.air"), str(tmp_path / "out"))
    assert (tmp_path / "out").read_bytes() == b"old"
    with pytest.raises(AirOneError):
        stream.decompress_window(str(tmp_path / "s.air"), 2)


def test_no_flipped_bit_in_a_stream_gives_wrong_output(tmp_path):
    data = bytes(range(256)) * 3
    (tmp_path / "in").write_bytes(data)
    stream = StreamingCompressor(window_size=512)
    stream.compress_file(str(tmp_path / "in"), str(tmp_path / "s.air"))
    blob = (tmp_path / "s.air").read_bytes()
    for bit in range(len(blob) * 8):
        damaged = bytearray(blob)
        damaged[bit // 8] ^= 1 << (bit % 8)
        (tmp_path / "bad.air").write_bytes(damaged)
        (tmp_path / "out").write_bytes(b"old")
        try:
            stream.decompress_file(str(tmp_path / "bad.air"), str(tmp_path / "out"))
        except AirOneError:
            assert (tmp_path / "out").read_bytes() == b"old"
        else:
            assert (tmp_path / "out").read_bytes() == data, f"bit {bit}"


def test_stream_with_a_missing_window_is_rejected(tmp_path):
    (tmp_path / "in").write_bytes(bytes(range(256)) * 4)
    stream = StreamingCompressor(window_size=512)
    stream.compress_file(str(tmp_path / "in"), str(tmp_path / "s.air"))
    manifest, data = stream._unpackage(str(tmp_path / "s.air"))
    del manifest.windows[-1]
    text = manifest.to_json().encode()
    (tmp_path / "s.air").write_bytes(b"AIRSTREAM1" + len(text).to_bytes(8, "big") + text + data)
    with pytest.raises(AirOneError, match="missing"):
        stream.decompress_file(str(tmp_path / "s.air"), str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def _memory_for(path, max_output):
    """Restores a hostile file. Returns the most memory that Python used for it."""
    orchestrator = CompressionOrchestrator(config=AirOneConfig(max_output=max_output))
    out = path.with_suffix(".out")
    tracemalloc.start()
    try:
        with pytest.raises(DecompressionError):
            orchestrator.decompress_file(str(path), str(out))
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
        assert not out.exists()


@pytest.mark.parametrize("compressor", [ZstdCompressor(), BrotliCompressor(), LZMACompressor()])
def test_size_limit_holds_for_files_that_lie_about_their_size(tmp_path, compressor):
    result = compressor.compress(bytes(50_000_000))
    result.original_size = 10
    result.metadata["strategy_name"] = compressor.name
    path = tmp_path / "bomb.air"
    AirFileFormat.write(str(path), result)
    assert _memory_for(path, max_output=1000) < 10_000_000  # LZMA needs 8 MB


def test_size_limit_holds_for_streams_that_lie_about_their_size(tmp_path):
    source = tmp_path / "zeros"
    source.write_bytes(bytes(50_000_000))
    path = tmp_path / "bomb.air"
    StreamingCompressor(window_size=1 << 26).compress_file(str(source), str(path))
    manifest, data = StreamingCompressor()._unpackage(str(path))
    for window_lies in (False, True):
        fields = json.loads(manifest.to_json())
        fields["total_original_size"] = 10
        if window_lies:
            fields["windows"][0]["original_size"] = 10
        text = json.dumps(fields).encode()
        path.write_bytes(StreamingCompressor.MAGIC + len(text).to_bytes(8, "big") + text + data)
        assert _memory_for(path, max_output=1000) < 10_000_000  # LZMA needs 8 MB


@pytest.mark.parametrize("compressor", [ZstdCompressor(), BrotliCompressor(), LZMACompressor()])
def test_limited_decompression_gives_the_same_bytes(compressor):
    for data in (b"", b"x", TEXT, random.Random(1).randbytes(3_000_000), bytes(3_000_000)):
        packed = compressor.compress(data).compressed_data
        assert compressor.decompress_limited(packed, {}, len(data)) == data
        assert compressor.decompress_limited(packed, {}, len(data) + 1) == data
        if data:
            with pytest.raises(DecompressionError, match="more than allowed"):
                compressor.decompress_limited(packed, {}, len(data) - 1)


def test_brotli_with_a_limit_refuses_incomplete_and_extra_data():
    packed = BrotliCompressor().compress(TEXT).compressed_data
    for damaged, message in [(packed[:-5], "ends too early"), (packed + bytes(100_000), "more data after|failed")]:
        with pytest.raises(DecompressionError, match=message):
            BrotliCompressor().decompress_limited(damaged, {}, len(TEXT))


def test_brotli_with_a_limit_reads_every_byte_once():
    """The decoder copies unread input on every call, 40 GB for this file."""
    data = random.Random(3).randbytes(1_000_000) * 200
    packed = brotli.compress(data, quality=0, lgwin=10)
    assert len(packed) > 150_000_000
    started = time.process_time()
    assert BrotliCompressor().decompress_limited(packed, {}, len(data)) == data
    with_limit = time.process_time() - started
    started = time.process_time()
    brotli.decompress(packed)
    assert with_limit < 1 + 4 * (time.process_time() - started)


def test_strategies_without_a_reliable_limit_are_refused(tmp_path):
    path = tmp_path / "old.air"
    write_legacy_air(path, GradientCompressor().compress(gradient_png()))
    orchestrator = CompressionOrchestrator(config=AirOneConfig(max_output=10**9))
    with pytest.raises(DecompressionError, match="cannot be restored with a size limit"):
        orchestrator.decompress_file(str(path), str(tmp_path / "out.png"))


@pytest.mark.parametrize("changes", [
    {"stream_offset": 0},
    {"compressed_size": 0},
    {"compressed_size": -1},
    {"compressed_size": "9"},
    {"stream_offset": "9"},
])
def test_stream_windows_must_follow_one_another(tmp_path, changes):
    """Many windows that share the same bytes would keep the reader busy for hours."""
    path = tmp_path / "s.air"
    (tmp_path / "in").write_bytes(TEXT)
    stream = StreamingCompressor(window_size=len(TEXT) // 2)
    stream.compress_file(str(tmp_path / "in"), str(path))
    manifest, data = stream._unpackage(str(path))
    fields = json.loads(manifest.to_json())
    fields["windows"][1].update(changes)
    text = json.dumps(fields).encode()
    path.write_bytes(StreamingCompressor.MAGIC + len(text).to_bytes(8, "big") + text + data)
    with pytest.raises(DecompressionError, match="windows are out of order"):
        stream.decompress_file(str(path), str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("size", ["10", None, 1.5])
def test_stream_with_a_strange_size_is_rejected(tmp_path, size):
    text = json.dumps({"total_original_size": size, "window_size": 1, "window_count": 0,
                       "windows": []}).encode()
    path = tmp_path / "s.air"
    path.write_bytes(StreamingCompressor.MAGIC + len(text).to_bytes(8, "big") + text)
    with pytest.raises(DecompressionError, match="manifest is damaged"):
        CompressionOrchestrator(
            config=AirOneConfig(max_output=5)
        ).decompress_file(str(path), str(tmp_path / "out"))
