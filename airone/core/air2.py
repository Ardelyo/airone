"""
AIR2 files, written and read by the Rust core. This is the only place that uses
the core's Python module, so that everything else also works without it.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import stat
import time
from typing import BinaryIO, Callable, Optional, Union

from airone.compressors.base import CompressionResult
from airone.core.atomic import atomic_write
from airone.exceptions import BaseFileError, CompressionError, DecompressionError

try:
    import airone_core
except ImportError:
    airone_core = None

MAGIC = b"AIR2"
MODES = ("standard", "small")
RELEASES_URL = "https://github.com/ardelyo/airone/releases"
CORE_MISSING = (
    "The AirOne core is not installed. Get the file for your system from "
    f"{RELEASES_URL} and install it with pip."
)

# How much of a file has to be known to tell its type
_START = 4096
_HEADER = 32

# Called with the number of original bytes that are done, and their total
Progress = Callable[[int, int], None]


def is_available() -> bool:
    return airone_core is not None


def supports(path: str) -> bool:
    """Whether AIR2 is made for this type of file. The content decides, not the name."""
    if not stat.S_ISREG(os.stat(path).st_mode):
        return False
    with open(path, "rb") as fh:
        start = fh.read(_START)
    if airone_core is not None:
        return airone_core.is_supported(start)
    return start.startswith((b"PK\3\4", b"\x1f\x8b\x08", b"\xff\xd8\xff")) or (
        b"%PDF-" in start[:1029]
    )


def compress_file(
    input_path: str,
    output_path: str,
    mode: str = "standard",
    progress: Optional[Progress] = None,
) -> CompressionResult:
    """Write *input_path* to *output_path* as an AIR2 file."""
    _check_mode(mode)
    with atomic_write(output_path) as out:
        return compress(input_path, out, mode, progress)


def compress(
    input_path: str,
    out: BinaryIO,
    mode: str = "standard",
    progress: Optional[Progress] = None,
) -> CompressionResult:
    """Write *input_path* to *out* as an AIR2 file."""
    _check_mode(mode)
    started = time.perf_counter()
    with open(input_path, "rb") as src:
        size = os.fstat(src.fileno()).st_size
        try:
            packed_size = airone_core.pack(src, size, out, mode, progress)
        except airone_core.CoreError as exc:
            raise CompressionError(f"{input_path}: {exc}") from exc
    return CompressionResult(
        compressed_data=b"",  # only on disk, because it can be large
        original_size=size,
        compressed_size=packed_size,
        strategy_name=f"air2_{mode}",
        execution_time=time.perf_counter() - started,
        metadata={},
    )


def _check_mode(mode: str) -> None:
    if airone_core is None:
        raise CompressionError(CORE_MISSING)
    if mode not in MODES:
        raise CompressionError(f"Unknown mode {mode!r}. Choose one of: {', '.join(MODES)}")


def make_patch(
    base_path: str,
    input_path: str,
    mode: str = "standard",
    progress: Optional[Progress] = None,
) -> Union[bytes, str]:
    """
    Return *input_path* as an AIR2 file that needs *base_path*, an older version. If
    that is not possible, return a sentence that says why.
    """
    _check_mode(mode)
    for path in (base_path, input_path):
        if not stat.S_ISREG(os.stat(path).st_mode):
            raise CompressionError(f"{path} must be a file to compare it with another version.")
    contents = []
    for path in (base_path, input_path):
        with open(path, "rb") as src:
            contents.append(src.read(airone_core.PATCH_FILE_LIMIT + 1))
        if len(contents[-1]) > airone_core.PATCH_FILE_LIMIT:
            return "The files are too large to compare"
    base, new = contents
    if not base:
        return "The older version is empty"
    out = io.BytesIO()
    try:
        size = airone_core.pack_patch(base, new, out, mode, progress)
    except airone_core.CoreError as exc:
        raise CompressionError(f"{input_path}: {exc}") from exc
    return "These versions cannot be stored as changes" if size is None else out.getvalue()


def decompress(
    src: BinaryIO,
    output_path: str,
    max_output: Optional[int] = None,
    progress: Optional[Progress] = None,
    base_path: Optional[str] = None,
    replace_base: bool = True,
) -> int:
    """
    Restore the AIR2 file *src*, which must be seekable. Return the original size.
    *base_path* is the older version that a patch needs, or a folder that contains it.
    Unless *replace_base*, it is an error if the result would replace that version.
    """
    if airone_core is None:
        raise DecompressionError(CORE_MISSING)
    if max_output is not None:
        max_output = min(max_output, 2**64 - 1)  # sizes in the format have 64 bits
    try:
        size = airone_core.original_size(src.read(_HEADER))
        src.seek(0)
        base = airone_core.base_id(src)
        packed_size = src.seek(0, os.SEEK_END)
        src.seek(0)
        if base is not None:
            base_path = _choose_base(base_path, *base)
            if not replace_base:
                check_output(output_path, base_path)
            likely = 16 * base[0] + 1000 * packed_size + (64 << 20)
            if max_output is None and size > likely:
                raise DecompressionError(
                    f"The restored file would have {size:,} bytes, which is suspicious for "
                    "such small files. If you trust the sender, allow this size with "
                    "--max-output."
                )
        if max_output is None or size <= max_output:
            _check_space(output_path, size)
        with atomic_write(output_path) as out:
            if base is None or base_path is None:
                return airone_core.unpack(src, out, max_output, progress)
            # Closed before the output replaces a file, because that can be this one
            with open(base_path, "rb") as base_file:
                return airone_core.unpack(src, out, max_output, progress, base_file)
    except airone_core.BaseError as exc:
        raise BaseFileError(f"{base_path}: {exc.args[0]}", *exc.args[1:]) from exc
    except airone_core.CoreError as exc:
        raise DecompressionError(str(exc.args[0])) from exc


def is_same_file(path: str, other: str) -> bool:
    return os.path.exists(path) and os.path.exists(other) and os.path.samefile(path, other)


def check_output(output_path: str, base_path: str) -> None:
    if is_same_file(output_path, base_path):
        raise DecompressionError(
            f"The restored file would replace {output_path}, the older version. Choose "
            "another name with -o."
        )


def _choose_base(path: Optional[str], size: int, sha256: str) -> str:
    """The older version, which is *path* or in that folder."""
    what = f"It has {size:,} bytes and the SHA-256 {sha256}"
    if path is None:
        raise BaseFileError(
            "This file holds only the changes to an older version. Give that version "
            f"with --base. {what}",
            size,
            sha256,
        )
    if os.path.isdir(path):
        found = find_base(path, size, sha256)
        if found is None:
            raise BaseFileError(
                f"The older version that this file needs is not in {path}. {what}", size, sha256
            )
        return found
    if os.path.exists(path) and not os.path.isfile(path):
        raise DecompressionError(f"{path} is neither a file nor a folder")
    return path


def find_base(path: str, size: int, sha256: str) -> Optional[str]:
    """
    Return *path* if it is the file with this size and SHA-256 (in hexadecimal), or if
    it is a folder, the first such file directly in it. Others are skipped, also those
    that cannot be read.
    """
    if os.path.isdir(path):
        candidates = sorted(os.path.join(path, name) for name in os.listdir(path))
    else:
        candidates = [path]
    for candidate in candidates:
        try:
            status = os.stat(candidate)
            if stat.S_ISREG(status.st_mode) and status.st_size == size:
                if _sha256(candidate) == sha256:
                    return candidate
        except OSError:
            continue
    return None


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _check_space(output_path: str, needed: int) -> None:
    """Fail now instead of after minutes of work on a disk that is too small."""
    if os.path.exists(output_path) and not os.path.isfile(output_path):
        return
    folder = os.path.dirname(os.path.realpath(output_path))
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return  # opening the output gives a better message
    if needed > free:
        raise DecompressionError(
            f"Not enough disk space in {folder}: the original file has {needed:,} bytes, "
            f"but only {free:,} bytes are free."
        )
