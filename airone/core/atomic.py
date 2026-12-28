"""Write a file so that readers see either the old content or all of the new."""

from __future__ import annotations

import errno
import os
import secrets
import shutil
import stat
from contextlib import contextmanager
from typing import BinaryIO, Iterator, Optional, Union

_FOLDER_REFUSES_NEW_FILES = {errno.EACCES, errno.EPERM, errno.EROFS}


@contextmanager
def atomic_write(path: Union[str, "os.PathLike[str]"]) -> Iterator[BinaryIO]:
    """
    Open *path* for binary writing; the new content appears only on success.

    If the block raises, an existing file keeps its content and no partial
    file is left behind. Symlinks are followed.

    Two kinds of output cannot be swapped and are written in place: anything
    that is not a regular file (a device, a pipe), and an existing file whose
    folder does not accept new files.
    """
    target = os.path.realpath(path)
    existing = _stat_or_none(path)
    if existing is not None:
        # /dev/stdout and /dev/fd/N resolve to names that are not real paths
        resolved = _stat_or_none(target)
        if (
            not stat.S_ISREG(existing.st_mode)
            or resolved is None
            or not os.path.samestat(existing, resolved)
        ):
            with open(path, "wb") as fh:
                yield fh
            return
        if not os.access(target, os.W_OK):
            raise PermissionError(errno.EACCES, "File is read-only", target)

    temporary = os.path.join(os.path.dirname(target), f".airone-{secrets.token_hex(8)}.tmp")
    fh = _create(temporary, target, existing)
    if fh is None:
        with open(target, "wb") as fh:
            yield fh
        return

    try:
        with fh:
            yield fh
        try:
            os.replace(temporary, target)
        except OSError as exc:
            if existing is None or exc.errno != errno.EBUSY:
                raise
            shutil.copyfile(temporary, target)  # a mount point: replace is refused
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _stat_or_none(path: Union[str, "os.PathLike[str]"]) -> Optional[os.stat_result]:
    try:
        return os.stat(path)
    except FileNotFoundError:
        return None


def _create(
    temporary: str, target: str, existing: Optional[os.stat_result]
) -> Optional[BinaryIO]:
    """
    Create the temporary file with the permissions the target will have.
    Returns None if only writing the existing target in place is possible.
    """
    try:
        if existing is None:
            return open(temporary, "xb")
        # Private from the start, so a private target is never readable by others
        fh = open(temporary, "xb", opener=lambda name, flags: os.open(name, flags, 0o600))
    except OSError as exc:
        if existing is not None and exc.errno in _FOLDER_REFUSES_NEW_FILES:
            return None
        raise OSError(exc.errno, exc.strerror, target) from exc
    os.chmod(temporary, stat.S_IMODE(existing.st_mode))
    return fh
