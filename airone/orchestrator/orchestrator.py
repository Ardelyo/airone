"""
AirOne Compression Orchestrator — Phase 2
Drives the full compression pipeline end-to-end:
    Analyse → Select Strategies → Execute → Verify → Package
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

from airone.analysis.engine import AnalysisEngine, AnalysisReport
from airone.compressors.base import CompressionResult
from airone.compressors.traditional.brotli import BrotliCompressor
from airone.compressors.traditional.lzma import LZMACompressor
from airone.compressors.procedural.gradient import GradientCompressor
from airone.compressors.traditional.zstd import ZstdCompressor
from airone.compressors.semantic.pdf import PDFSemanticCompressor
from airone.compressors.semantic.json_semantic import SemanticJSONCompressor
from airone.core.atomic import atomic_write
from airone.core.file_format import AirFileFormat
from airone.core.verification import get_hash, verify_lossless
from airone.exceptions import (
    AirOneError,
    CompressionError,
    DecompressionError,
    IntegrityWarning,
    VerificationError,
)
from airone.strategy.registry import StrategyRegistry
from airone.strategy.selector import StrategySelector


@dataclass
class AirOneConfig:
    """Production configuration for AirOne."""
    excellent_ratio_threshold: float = 50.0
    always_verify:             bool  = True
    memory_budget_mb:          int   = 512
    max_threads:              int   = 4


def _build_default_registry() -> StrategyRegistry:
    registry = StrategyRegistry()
    registry.register(ZstdCompressor())
    registry.register(BrotliCompressor())
    registry.register(LZMACompressor())
    registry.register(GradientCompressor())
    registry.register(PDFSemanticCompressor())
    registry.register(SemanticJSONCompressor())
    return registry


# Older versions did not store the strategy name for these compressors, but
# each one leaves its own key in the metadata.
_STRATEGY_BY_LEGACY_KEY = {
    "kind":    "procedural_gradient",
    "quality": "traditional_brotli",
    "preset":  "traditional_lzma",
}


def _strategy_of(metadata: dict) -> str:
    """Name of the strategy that must decode a container with this metadata."""
    name = metadata.get("strategy_name") or metadata.get("strategy")
    if name:
        return str(name)
    for key, legacy_name in _STRATEGY_BY_LEGACY_KEY.items():
        if key in metadata:
            return legacy_name
    return "traditional_zstd"


def _check_restored(raw_data: bytes, container: dict, strategy_name: str) -> None:
    """
    Raise if *raw_data* is not the original file; warn if that is unknowable
    because an older version wrote the container without a hash.
    """
    expected_hash = container["metadata"].get("sha256")

    if expected_hash is None and strategy_name == "procedural_gradient":
        # Redrawn from colours; older versions accepted small pixel differences
        warnings.warn(
            "This image was saved by an older AirOne version, which redraws gradients. "
            "The restored file may not be identical to the original.",
            IntegrityWarning,
            stacklevel=4,
        )
        return

    if len(raw_data) != container["original_size"] or (
        expected_hash is not None and get_hash(raw_data) != expected_hash
    ):
        raise DecompressionError(
            "The restored data does not match the original file. "
            "The .air file is damaged, so nothing was written."
        )

    if expected_hash is None:
        warnings.warn(
            "This file was saved by an older AirOne version without a checksum. "
            "The restored file cannot be verified.",
            IntegrityWarning,
            stacklevel=4,
        )


class CompressionOrchestrator:
    """
    Manages the compression pipeline.

    Workflow per file
    -----------------
    1. Analyse → :class:`~airone.analysis.engine.AnalysisReport`
    2. Select strategies → ordered :class:`~airone.strategy.selector.StrategyCandidate` list
    3. Try strategies in order, collecting successful results
    4. Pick the result with the best compression ratio
    5. Verify lossless fidelity
    6. Write the `.air` container

    Early exit:  If a strategy achieves a ratio ≥ *excellent_ratio_threshold*
                 no further strategies are attempted.
    """

    def __init__(
        self,
        registry: Optional[StrategyRegistry] = None,
        config:   Optional[AirOneConfig] = None,
    ) -> None:
        self._registry   = registry or _build_default_registry()
        self._config     = config or AirOneConfig()
        self._analyser   = AnalysisEngine()
        self._selector   = StrategySelector(self._registry)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compress_file(self, input_path: str, output_path: str) -> CompressionResult:
        """
        Compress *input_path* → *output_path* (.air).
        Returns the winning :class:`CompressionResult`.
        """
        # 1. Analyse
        analysis = self._analyser.analyse(input_path)

        # 2. Read raw bytes
        with open(input_path, "rb") as fh:
            raw_data = fh.read()

        # 3. Select strategy candidates
        candidates = self._selector.select(analysis)

        # 4. Try strategies
        best_result: Optional[CompressionResult] = None

        for candidate in candidates:
            try:
                # Memory safety check
                if not self._is_memory_safe(candidate.strategy_name):
                    continue

                compressor = self._registry.get(candidate.strategy_name)
                result = compressor.compress(raw_data, analysis)

                # Lossless verification
                if self._config.always_verify:
                    decompressed = compressor.decompress(
                        result.compressed_data, result.metadata
                    )
                    if not verify_lossless(raw_data, decompressed):
                        raise VerificationError(
                            f"Strategy '{candidate.strategy_name}' failed lossless check."
                        )

                # Track best
                if best_result is None or result.ratio > best_result.ratio:
                    best_result = result

                # Early exit on excellent ratio
                if result.ratio >= self._config.excellent_ratio_threshold:
                    break

            except (CompressionError, VerificationError):
                continue    # Try next strategy
            except Exception:
                continue

        if best_result is None:
            raise CompressionError(f"All strategies failed for: {input_path}")

        # 5. Write .air file, with what decompress_file needs to open and check it
        best_result.metadata = {
            **best_result.metadata,
            "strategy_name": best_result.strategy_name,
            "sha256": get_hash(raw_data),
        }
        AirFileFormat.write(output_path, best_result)

        return best_result

    def decompress_file(self, input_path: str, output_path: str) -> int:
        """
        Decompress *input_path* (.air) → *output_path*.
        Returns the number of bytes written.
        """
        container = AirFileFormat.read(input_path)
        metadata = container["metadata"]
        strategy_name = _strategy_of(metadata)

        try:
            raw_data = self._registry.get(strategy_name).decompress(
                container["compressed_data"], metadata
            )
        except AirOneError:
            raise
        except Exception as exc:
            raise DecompressionError(
                f"The .air file is damaged ({strategy_name}: {exc})"
            ) from exc

        _check_restored(raw_data, container, strategy_name)

        with atomic_write(output_path) as fh:
            fh.write(raw_data)

        return len(raw_data)

    def analyse_file(self, file_path: str) -> AnalysisReport:
        """Public wrapper around the analysis engine."""
        return self._analyser.analyse(file_path)

    def _is_memory_safe(self, strategy_name: str) -> bool:
        """
        Heuristic check: can we afford to run this strategy?
        LZMA requires ~100MB; Zstd/Brotli ~10MB.
        """
        import psutil
        
        mem = psutil.virtual_memory()
        available_mb = mem.available / (1024 * 1024)
        
        # Required memory estimate (rough defaults)
        required = 10.0
        if "lzma" in strategy_name.lower():
            required = 100.0  # Heuristic for level 6-9
        
        # Enforce both config budget and physical availability
        if required > self._config.memory_budget_mb:
            return False
            
        if available_mb < required:
            return False
            
        return True
