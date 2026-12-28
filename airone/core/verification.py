import hashlib
from typing import Optional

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
