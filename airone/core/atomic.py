"""Write a file so that readers see either the old content or all of the new."""

from __future__ import annotations

import errno
import os
import secrets
import shutil
import stat
import tempfile
from contextlib import contextmanager, suppress
from typing import BinaryIO, Iterator, Optional, Union

# Creating a file next to the target, or swapping it in, can be refused even
# though the target itself is writable: mount points, sticky or read-only folders.
_ONLY_IN_PLACE = {errno.EACCES, errno.EPERM, errno.EROFS, errno.EBUSY}


@contextmanager
def atomic_write(path: Union[str, "os.PathLike[str]"]) -> Iterator[BinaryIO]:
    """
    Open *path* for binary writing; the new content appears only on success.

    If the block raises, an existing file keeps its content and no partial
    file is left behind. Symlinks are followed. An existing file that cannot
    be swapped is overwritten once the new content is complete, and gets its
    old content back if that fails. Anything that is not a regular file
    (a device, a pipe) is written directly.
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
            with open(path, "wb") as direct:
                yield direct
            return
        if not os.access(target, os.W_OK):
            raise PermissionError(errno.EACCES, "File is read-only", target)

    fh, temporary = _create_temporary(target, existing)
    try:
        with fh:
            yield fh
        if os.path.dirname(temporary) != os.path.dirname(target):
            _copy_into_place(temporary, target)
            return
        try:
            os.replace(temporary, target)
        except OSError as exc:
            if existing is None or exc.errno not in _ONLY_IN_PLACE:
                raise
            _copy_into_place(temporary, target)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary)


def _stat_or_none(path: Union[str, "os.PathLike[str]"]) -> Optional[os.stat_result]:
    try:
        return os.stat(path)
    except FileNotFoundError:
        return None


def _create_temporary(
    target: str, existing: Optional[os.stat_result]
) -> tuple[BinaryIO, str]:
    """
    Open a new file next to *target*, or in the system's temporary folder if
    the target exists but its folder does not accept new files.
    """
    name = f".airone-{secrets.token_hex(8)}.tmp"
    temporary = os.path.join(os.path.dirname(target), name)
    try:
        if existing is None:
            return open(temporary, "xb"), temporary
        fh = _open_private(temporary)
    except OSError as exc:
        if existing is None or exc.errno not in _ONLY_IN_PLACE:
            raise OSError(exc.errno, exc.strerror, target) from exc
        descriptor, temporary = tempfile.mkstemp(prefix="airone-")
        return os.fdopen(descriptor, "wb"), temporary

    # Some filesystems refuse this; the file then simply stays private
    with suppress(OSError):
        os.chmod(temporary, stat.S_IMODE(existing.st_mode))
    return fh, temporary


def _open_private(name: str) -> BinaryIO:
    """Create a file that only its owner can read, from the first byte on."""
    return open(name, "xb", opener=lambda path, flags: os.open(path, flags, 0o600))


def _copy_into_place(source: str, target: str) -> None:
    """Overwrite *target* with *source*; on failure put the old content back."""
    backup = source + ".old"
    try:
        _open_private(backup).close()
        shutil.copyfile(target, backup)
    except OSError:
        with suppress(FileNotFoundError):
            os.unlink(backup)
        raise

    try:
        shutil.copyfile(source, target)
    except BaseException:
        try:
            shutil.copyfile(backup, target)
        except OSError as exc:
            raise OSError(
                exc.errno, f"Could not write; the previous content is saved in {backup}", target
            ) from exc
        os.unlink(backup)
        raise
    os.unlink(backup)
