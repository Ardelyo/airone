"""Write a file so that readers see either the old content or all of the new."""

from __future__ import annotations

import os
import secrets
import stat
from contextlib import contextmanager
from typing import BinaryIO, Iterator, Union


@contextmanager
def atomic_write(path: Union[str, "os.PathLike[str]"]) -> Iterator[BinaryIO]:
    """
    Open *path* for binary writing; the new content appears only on success.

    If the block raises, an existing file keeps its content and no partial
    file is left behind. Symlinks are followed. Anything that is not a
    regular file (a device, a pipe) cannot be swapped and is written directly.
    """
    target = os.path.realpath(path)
    try:
        existing = os.stat(target)
    except FileNotFoundError:
        existing = None

    if existing is not None and not stat.S_ISREG(existing.st_mode):
        with open(target, "wb") as fh:
            yield fh
        return
    if existing is not None and not os.access(target, os.W_OK):
        raise PermissionError(f"File is read-only: {target}")

    temporary = os.path.join(os.path.dirname(target), f".airone-{secrets.token_hex(8)}.tmp")
    try:
        with open(temporary, "xb") as fh:
            yield fh
        if existing is not None:
            os.chmod(temporary, stat.S_IMODE(existing.st_mode))
        os.replace(temporary, target)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
