"""`--base`: storing only the changes to an older version, from the API and the CLI."""

import hashlib
import io
import os
import random
import zipfile

import pytest
from click.testing import CliRunner

from airone.api import AirOne
from airone.cli.main import cli
from airone.core import air2
from airone.core.notices import call_with_notices
from airone.exceptions import (
    BaseFileError,
    CompressionError,
    DecompressionError,
    StoredWholeWarning,
)
from airone.orchestrator.orchestrator import AirOneConfig

core = pytest.importorskip("airone_core")


def text(seed, size):
    rng = random.Random(seed)
    words = ["".join(rng.choices("abcdefghijklmnop", k=rng.randint(2, 9))) for _ in range(5000)]
    return " ".join(rng.choices(words, k=size // 4))[:size].encode()


def make_docx(body):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(zipfile.ZipInfo("word/document.xml"), body, zipfile.ZIP_DEFLATED)
        archive.writestr(zipfile.ZipInfo("word/styles.xml"), text(2, 9000), zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


BODY = text(1, 60_000)
OLD = make_docx(BODY)
NEW = make_docx(BODY[:30_000] + b"One more sentence. " + BODY[30_000:])


@pytest.fixture
def old(tmp_path):
    path = tmp_path / "report-v1.docx"
    path.write_bytes(OLD)
    return path


@pytest.fixture
def new(tmp_path):
    path = tmp_path / "report-v2.docx"
    path.write_bytes(NEW)
    return path


@pytest.fixture
def patch(tmp_path, old, new):
    path = tmp_path / "patch.air"
    AirOne().compress_file(str(new), str(path), base=str(old))
    return path


def run(*args):
    result = CliRunner().invoke(cli, [str(arg) for arg in args])
    assert result.exception is None or isinstance(result.exception, SystemExit)
    return result


@pytest.mark.parametrize("mode", air2.MODES)
def test_round_trip(tmp_path, old, new, mode):
    out, back = str(tmp_path / "out.air"), tmp_path / "back.docx"
    seen = []
    airone = AirOne(AirOneConfig(mode=mode))
    result, notices = call_with_notices(
        airone.compress_file, str(new), out, lambda *step: seen.append(step), str(old)
    )
    assert notices == []
    assert result.strategy_name == f"air2_patch_{mode}"
    assert result.compressed_size == os.path.getsize(out) < len(NEW) * 0.05
    assert result.original_size == len(NEW)
    assert result.metadata == {"base_path": str(old), "base_size": len(OLD)}
    assert seen[-1] == (len(NEW), len(NEW))
    assert airone.decompress_file(out, str(back), base=str(old)) == len(NEW)
    assert back.read_bytes() == NEW


def test_command_line(tmp_path, old, new):
    result = run("compress", new, "--base", old)
    assert result.exit_code == 0, result.output
    assert f"  Needs           {old} ({len(OLD):,} bytes) to open\n" in result.output
    air = tmp_path / "report-v2.docx.air"
    new.unlink()

    result = run("decompress", air)
    assert result.exit_code != 0 and not new.exists()
    sha256 = hashlib.sha256(OLD).hexdigest()
    assert result.output.endswith(
        "Error: This file holds only the changes to an older version. Give that version "
        f"with --base. It has {len(OLD):,} bytes and the SHA-256 {sha256}\n"
    )
    assert run("decompress", air, "--base", old).exit_code == 0
    assert new.read_bytes() == NEW


def test_base_in_a_folder(tmp_path, old, patch):
    folder = tmp_path / "documents"
    folder.mkdir()
    back = tmp_path / "back.docx"
    for i in range(50):
        (folder / f"{i}.txt").write_bytes(OLD[:i])
    (folder / "same size.docx").write_bytes(bytes(len(OLD)))
    (folder / "broken link").symlink_to(folder / "missing")
    (folder / "sub").mkdir()
    (folder / "sub" / "old.docx").write_bytes(OLD)
    if hasattr(os, "mkfifo"):
        os.mkfifo(folder / "pipe")
    result = run("decompress", patch, "-o", back, "--base", folder)
    assert result.exit_code != 0 and not back.exists()
    assert f"is not in {folder}" in result.output

    (folder / "unknown name").write_bytes(OLD)
    result = run("decompress", patch, "-o", back, "--base", folder)
    assert result.exit_code == 0, result.output
    assert back.read_bytes() == NEW


def test_find_base_skips_what_it_cannot_read(tmp_path, old, monkeypatch):
    sha256 = hashlib.sha256(OLD).hexdigest()
    (tmp_path / "a.docx").write_bytes(OLD)
    real = air2._sha256
    hashed = []

    def sometimes(path):
        hashed.append(os.path.basename(path))
        if path.endswith("a.docx"):
            raise PermissionError(13, "Permission denied", path)
        return real(path)

    monkeypatch.setattr(air2, "_sha256", sometimes)
    (tmp_path / "other.txt").write_bytes(b"x")
    assert air2.find_base(str(tmp_path), len(OLD), sha256) == str(old)
    assert hashed == ["a.docx", old.name]
    assert air2.find_base(str(old), len(OLD), sha256) == str(old)
    assert air2.find_base(str(old), len(OLD), "0" * 64) is None
    assert air2.find_base(str(tmp_path / "missing"), 1, sha256) is None


def test_a_folder_cannot_be_the_base_of_a_new_patch(tmp_path, new):
    assert run("compress", new, "--base", tmp_path).exit_code != 0
    with pytest.raises(CompressionError, match="must be a file"):
        AirOne().compress_file(str(new), str(tmp_path / "x.air"), base=str(tmp_path))
    assert not (tmp_path / "x.air").exists()


def test_unrelated_files_are_stored_whole(tmp_path):
    paths = [tmp_path / name for name in ("a.txt", "b.txt")]
    for seed, path in enumerate(paths):
        path.write_bytes(text(seed + 10, 300_000))
    out, back = tmp_path / "out.air", tmp_path / "back.txt"
    result = run("compress", paths[1], "--base", paths[0], "-o", out)
    assert result.exit_code == 0, result.output
    assert (
        "Warning: The versions differ too much, so the whole file was stored. "
        "It opens without the older version.\n" in result.output
    )
    assert "Needs" not in result.output
    assert run("decompress", out, "-o", back).exit_code == 0
    assert back.read_bytes() == paths[1].read_bytes()
    # A base that is not needed does no harm
    assert run("decompress", out, "-o", back, "--base", paths[0]).exit_code == 0


@pytest.mark.parametrize("patch_size, whole_size, chosen", [
    (200, 250, "patch"), (200, 249, "whole"), (20, 24, "whole"), (1000, 100, "whole"),
])
def test_choice(tmp_path, monkeypatch, patch_size, whole_size, chosen):
    old, new, out = (tmp_path / name for name in ("old", "new", "out"))
    old.write_bytes(b"old")
    new.write_bytes(bytes(1000))
    airone = AirOne()
    monkeypatch.setattr(air2, "make_patch", lambda *args: bytes(patch_size))

    def whole(input_path, below=None, progress=None):
        return ("whole", b"w" * whole_size) if whole_size < below else None

    monkeypatch.setattr(airone.orchestrator, "_whole", whole)
    if chosen == "whole":
        with pytest.warns(StoredWholeWarning, match="differ too much"):
            assert airone.compress_file(str(new), str(out), base=str(old)) == "whole"
        assert out.read_bytes() == b"w" * whole_size
    else:
        airone.compress_file(str(new), str(out), base=str(old))
        assert out.read_bytes() == bytes(patch_size)


def test_empty_and_large_files_are_stored_whole(tmp_path, old, new, monkeypatch):
    empty, out, back = (tmp_path / name for name in ("empty", "out.air", "back"))
    empty.write_bytes(b"")
    airone = AirOne()

    def check(base, source, reason):
        with pytest.warns(StoredWholeWarning, match=reason):
            airone.compress_file(str(source), str(out), base=str(base))
        airone.decompress_file(str(out), str(back))
        assert back.read_bytes() == source.read_bytes()

    check(empty, new, "older version is empty")
    airone.compress_file(str(empty), str(out), base=str(old))
    airone.decompress_file(str(out), str(back), base=str(old))
    assert back.read_bytes() == b""
    monkeypatch.setattr(core, "PATCH_FILE_LIMIT", max(len(OLD), len(NEW)))
    airone.compress_file(str(new), str(out), base=str(old))
    monkeypatch.setattr(core, "PATCH_FILE_LIMIT", max(len(OLD), len(NEW)) - 1)
    check(old, new, "too large")
    monkeypatch.undo()
    monkeypatch.setattr(core, "pack_patch", lambda *args: None)
    check(old, new, "cannot be stored as changes")


def logs(seed):
    rng = random.Random(seed)
    lines = (
        b"2026-12-%02d %02d:%02d INFO request %d served in %d ms\n"
        % (rng.randint(1, 31), rng.randrange(24), rng.randrange(60), rng.randrange(10**6), i % 90)
        for i in range(12_000)
    )
    return b"".join(lines)


@pytest.mark.parametrize("kind", ["log", "docx"])
def test_a_patch_is_never_larger_than_the_whole_file(tmp_path, kind):
    """Text that becomes very small either way, and nothing in common."""
    old, new, out, whole = (tmp_path / name for name in ("old", "new", "out", "whole"))
    for path, seed in ((old, 1), (new, 2)):
        path.write_bytes(logs(seed) if kind == "log" else make_docx(logs(seed)))
    AirOne().compress_file(str(new), str(whole))
    with pytest.warns(StoredWholeWarning, match="differ too much"):
        AirOne().compress_file(str(new), str(out), base=str(old))
    assert out.read_bytes() == whole.read_bytes()


def test_a_small_patch_is_found_without_storing_the_whole_file(tmp_path, monkeypatch):
    old, new, out = (tmp_path / name for name in ("old", "new", "out"))
    data = text(5, 400_000)
    old.write_bytes(data)
    new.write_bytes(data[:200_000] + b"new" + data[200_000:])

    def refuse(*args, **kwargs):
        raise AssertionError("tried a slow compressor")

    airone = AirOne()
    monkeypatch.setattr(airone.orchestrator, "_best_air1", refuse)
    airone.compress_file(str(new), str(out), base=str(old))
    assert out.stat().st_size < 1000


def test_no_temporary_folder_is_needed(tmp_path, monkeypatch):
    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    old, new, out = (tmp_path / name for name in ("old.zip", "new.zip", "out"))
    old.write_bytes(make_docx(logs(1)))
    new.write_bytes(make_docx(logs(2)))
    monkeypatch.setattr("tempfile.TemporaryDirectory", full)
    monkeypatch.setattr("tempfile.mkstemp", full)
    AirOne().compress_file(str(new), str(out))
    with pytest.warns(StoredWholeWarning):
        AirOne().compress_file(str(new), str(out), base=str(old))


def test_the_wrong_base(tmp_path, old, patch):
    """The receiver has opened and saved the old version: same content, other bytes."""
    saved = tmp_path / "saved.docx"
    saved.write_bytes(make_docx(BODY + b" "))
    back = tmp_path / "back.docx"
    back.write_bytes(b"keep me")
    result = run("decompress", patch, "-o", back, "--base", saved)
    assert result.exit_code != 0
    assert str(saved) in result.output and hashlib.sha256(OLD).hexdigest() in result.output
    for base in (None, saved):
        with pytest.raises(BaseFileError, match=f"{len(OLD):,}|{len(OLD)}") as error:
            AirOne().decompress_file(str(patch), str(back), base=base and str(base))
        assert (error.value.size, error.value.sha256) == (
            len(OLD), hashlib.sha256(OLD).hexdigest()
        )
    assert back.read_bytes() == b"keep me"


def test_a_base_that_changes_while_it_is_read(tmp_path, monkeypatch):
    old, new, air, back = (tmp_path / name for name in ("old", "new", "x.air", "back"))
    content = text(5, 1 << 20)
    old.write_bytes(content)
    new.write_bytes(content[:-1000] + b"another end")
    AirOne().compress_file(str(new), str(air), base=str(old))
    unpack = core.unpack

    class Changing:
        """Has the right content only while it is hashed."""

        def __init__(self, file):
            self.file = file
            self.left = len(content)

        def seek(self, *args):
            return self.file.seek(*args)

        def read(self, size):
            data = self.file.read(size)
            self.left -= len(data)
            return data if self.left >= 0 else bytes(len(data))

    monkeypatch.setattr(core, "unpack", lambda *args: unpack(*args[:-1], Changing(args[-1])))
    with pytest.raises(DecompressionError):
        AirOne().decompress_file(str(air), str(back), base=str(old))
    assert not back.exists()
    monkeypatch.undo()
    AirOne().decompress_file(str(air), str(back), base=str(old))
    assert back.read_bytes() == new.read_bytes()


def test_the_base_is_not_replaced_when_compressing(tmp_path, old, new):
    link = tmp_path / "link.air"
    link.symlink_to(old)
    for output in (old, link):
        result = run("compress", new, "--base", old, "-o", output)
        assert result.exit_code != 0 and "Choose another output path" in result.output
        assert old.read_bytes() == OLD


@pytest.mark.parametrize("whole", [False, True])
def test_the_base_is_only_replaced_on_request(tmp_path, old, patch, new, whole):
    """Both versions have the same name, so the default output is the base."""
    if whole:
        AirOne().compress_file(str(new), str(patch))
    air = tmp_path / f"{old.name}.air"
    patch.rename(air)
    for base in [old] if whole else [old, tmp_path]:
        result = run("decompress", air, "--base", base)
        assert result.exit_code != 0 and "with -o" in result.output, result.output
        assert old.read_bytes() == OLD
    result = run("decompress", air, "--base", old, "-o", old)
    assert result.exit_code == 0, result.output
    assert old.read_bytes() == NEW


def test_a_patch_that_claims_a_huge_size(tmp_path):
    old, new, out, back = (tmp_path / name for name in ("old", "new", "out.air", "back"))
    old.write_bytes(b"old")
    new.write_bytes(bytes(100 << 20))
    out.write_bytes(air2.make_patch(str(old), str(new)))
    result = run("decompress", out, "-o", back, "--base", old)
    assert result.exit_code != 0 and not back.exists()
    assert "--max-output" in result.output
    result = run("decompress", out, "-o", back, "--base", old, "--max-output", 100 << 20)
    assert result.exit_code == 0, result.output
    assert back.stat().st_size == 100 << 20


def test_other_types_of_base(tmp_path, new):
    """Like a .doc file for a .docx file, or a plain text for a compressed one."""
    out, back = tmp_path / "out.air", tmp_path / "back"
    base = tmp_path / "report.doc"
    base.write_bytes(b"\xd0\xcf\x11\xe0" + BODY)
    result = AirOne().compress_file(str(new), str(out), base=str(base))
    assert result.strategy_name == "air2_patch_standard"
    AirOne().decompress_file(str(out), str(back), base=str(base))
    assert back.read_bytes() == NEW


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_pipe_is_no_base(tmp_path, new, patch):
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    with pytest.raises(CompressionError, match="must be a file"):
        AirOne().compress_file(str(new), str(tmp_path / "x.air"), base=str(pipe))
    with pytest.raises(DecompressionError, match="neither a file nor a folder"):
        AirOne().decompress_file(str(patch), str(tmp_path / "back"), base=str(pipe))


def test_without_core(tmp_path, old, new, patch, monkeypatch):
    monkeypatch.setattr(air2, "airone_core", None)
    out = tmp_path / "x.air"
    with pytest.raises(CompressionError) as error:
        AirOne().compress_file(str(new), str(out), base=str(old))
    assert str(error.value) == air2.CORE_MISSING and not out.exists()
    with pytest.raises(DecompressionError) as error:
        AirOne().decompress_file(str(patch), str(out), base=str(old))
    assert str(error.value) == air2.CORE_MISSING and not out.exists()
