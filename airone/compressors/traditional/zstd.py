import time

import zstandard as zstd

from airone.core.verification import collect
from airone.exceptions import DecompressionError

from ..base import BaseCompressor, CompressionResult


class ZstdCompressor(BaseCompressor):

    def __init__(self, level: int = 19) -> None:
        self._level = level

    @property
    def name(self) -> str:
        return "traditional_zstd"

    def can_handle(self, analysis):
        return True  # Can compress anything

    def estimate_ratio(self, analysis):
        if analysis and hasattr(analysis, 'entropy'):
            return max(1.0, 8.0 - analysis.entropy.global_entropy)
        return 2.0

    def compress(self, data: bytes, analysis=None) -> CompressionResult:
        start = time.time()

        compressor = zstd.ZstdCompressor(level=self._level)
        compressed = compressor.compress(data)

        return CompressionResult(
            compressed_data=compressed,
            original_size=len(data),
            compressed_size=len(compressed),
            strategy_name=self.name,
            execution_time=time.time() - start,
            metadata={"level": self._level}
        )
    
    def decompress(self, compressed_data: bytes, metadata: dict) -> bytes:
        decompressor = zstd.ZstdDecompressor()
        try:
            return decompressor.decompress(compressed_data)
        except zstd.ZstdError as exc:
            raise DecompressionError(f"ZstdCompressor: the data is damaged: {exc}") from exc

    def decompress_limited(
        self, compressed_data: bytes, metadata: dict, max_output: int
    ) -> bytes:
        # The size that the data itself announces is not trusted
        try:
            with zstd.ZstdDecompressor().stream_reader(compressed_data) as reader:
                restored = collect(reader.read, max_output)
            announced = zstd.frame_content_size(compressed_data)
        except zstd.ZstdError as exc:
            raise DecompressionError(f"ZstdCompressor: the data is damaged: {exc}") from exc
        # The reader does not complain about data that ends too early
        if announced not in (-1, len(restored)):
            raise DecompressionError("ZstdCompressor: the data ends too early")
        return restored
