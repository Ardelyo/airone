class AirOneError(Exception):
    """Base exception for all AirOne errors"""
    pass

class CompressionError(AirOneError):
    """Raised when compression fails"""
    pass

class DecompressionError(AirOneError):
    """Raised when decompression fails"""
    pass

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


class IntegrityWarning(AirOneWarning):
    """A file was restored, but AirOne cannot prove it equals the original"""
    pass
