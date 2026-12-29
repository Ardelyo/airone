"""
AIR2 files, written and read by the Rust core. This is the only place that uses
the core's Python module, so that everything else also works without it.
"""

from __future__ import annotations

import os
import shutil
import stat
import time
from typing import BinaryIO, Callable, Optional

from airone.compressors.base import CompressionResult
from airone.core.atomic import atomic_write
from airone.exceptions import CompressionError, DecompressionError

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
    if airone_core is None:
        raise CompressionError(CORE_MISSING)
    if mode not in MODES:
        raise CompressionError(f"Unknown mode {mode!r}. Choose one of: {', '.join(MODES)}")
    started = time.perf_counter()
    with open(input_path, "rb") as src:
        size = os.fstat(src.fileno()).st_size
        try:
            with atomic_write(output_path) as out:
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


def decompress(
    src: BinaryIO,
    output_path: str,
    max_output: Optional[int] = None,
    progress: Optional[Progress] = None,
) -> int:
    """Restore the AIR2 file *src*, which must be seekable. Return the original size."""
    if airone_core is None:
        raise DecompressionError(CORE_MISSING)
    if max_output is not None:
        max_output = min(max_output, 2**64 - 1)  # sizes in the format have 64 bits
    try:
        size = airone_core.original_size(src.read(_HEADER))
        src.seek(0)
        if max_output is None or size <= max_output:
            _check_space(output_path, size)
        with atomic_write(output_path) as out:
            return airone_core.unpack(src, out, max_output, progress)
    except airone_core.CoreError as exc:
        raise DecompressionError(str(exc.args[0])) from exc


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
