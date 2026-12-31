class AirOneError(Exception):
    """Base exception for all AirOne errors"""
    pass

class CompressionError(AirOneError):
    """Raised when compression fails"""
    pass

class DecompressionError(AirOneError):
    """Raised when decompression fails"""
    pass

class BaseFileError(DecompressionError):
    """
    Raised when a file holds only the changes to an older version, and that version
    is missing or another one. ``size`` and ``sha256`` describe the right one.
    """
    def __init__(self, message: str, size: int, sha256: str) -> None:
        super().__init__(message, size, sha256)
        self.size = size
        self.sha256 = sha256

    def __str__(self) -> str:
        return str(self.args[0])

class VerificationError(AirOneError):
    """Raised when lossless verification fails"""
    pass

class FormatError(AirOneError):
    """Raised when file format is invalid"""
    pass

class StrategyError(AirOneError):
    """Raised when no suitable strategy found"""
    pass

class ReferenceNotFoundError(AirOneError):
    """Raised when reference DB lookup fails"""
    pass


class AirOneWarning(UserWarning):
    """Something that the user should know, although the operation succeeded"""
    pass


class CoreMissingWarning(AirOneWarning):
    """A file was compressed less than possible, because the core is not installed"""
    pass


class StoredWholeWarning(AirOneWarning):
    """A file was not stored as the changes to an older version, but completely"""
    pass


class IntegrityWarning(AirOneWarning):
    """A file was restored, but AirOne cannot prove it equals the original"""
    pass
