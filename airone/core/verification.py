import hashlib


def verify_lossless(original_data: bytes, decompressed_data: bytes) -> bool:
    """True only when both are the same, byte for byte."""
    return original_data == decompressed_data


def get_hash(data: bytes) -> str:
    """Return SHA256 string for data"""
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()
