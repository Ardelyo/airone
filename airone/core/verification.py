import hashlib
from typing import Callable, Optional

from airone.exceptions import DecompressionError


def verify_lossless(original_data: bytes, decompressed_data: bytes) -> bool:
    """True only when both are the same, byte for byte."""
    return original_data == decompressed_data


def get_hash(data: bytes) -> str:
    """Return SHA256 string for data"""
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def check_size(original_size: int, max_output: Optional[int]) -> None:
    """Refuse to restore a file that is larger than the caller allows."""
    if max_output is not None and original_size > max_output:
        raise DecompressionError(
            f"The original file has {original_size} bytes, more than allowed"
        )


def collect(read: Callable[[int], bytes], max_output: int) -> bytes:
    """
    Join what *read* returns until it returns nothing. *read* gets the most bytes that
    are still useful. Fails as soon as there are more than *max_output* bytes.
    """
    parts: list[bytes] = []
    size = 0
    while size <= max_output:
        # Asks for one byte more than allowed, to notice when there is more
        part = read(min(max_output + 1 - size, 1 << 20))
        if not part:
            return b"".join(parts)
        parts.append(part)
        size += len(part)
    raise DecompressionError(
        f"The file contains more than {max_output} bytes, more than allowed"
    )
