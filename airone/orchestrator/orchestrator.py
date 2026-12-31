"""
AirOne Compression Orchestrator — Phase 2
Drives the full compression pipeline end-to-end:
    Analyse → Select Strategies → Execute → Verify → Package
"""

from __future__ import annotations

import io
import os
import shutil
import tempfile
import time
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple

import zstandard

from airone.analysis.engine import AnalysisEngine, AnalysisReport
from airone.compressors.base import CompressionResult
from airone.compressors.procedural.gradient import GradientCompressor
from airone.compressors.semantic.json_semantic import SemanticJSONCompressor
from airone.compressors.semantic.pdf import PDFSemanticCompressor
from airone.compressors.traditional.brotli import BrotliCompressor
from airone.compressors.traditional.lzma import LZMACompressor
from airone.compressors.traditional.zstd import ZstdCompressor
from airone.core import air2
from airone.core.atomic import atomic_write
from airone.core.file_format import AirFileFormat
from airone.core.streaming import StreamingCompressor
from airone.core.verification import check_size, get_hash, verify_lossless
from airone.exceptions import (
    AirOneError,
    CompressionError,
    CoreMissingWarning,
    DecompressionError,
    IntegrityWarning,
    StoredWholeWarning,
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
    # AIR2 files (PDF, ZIP, Office, GZIP, JPEG): "standard", or "small", which
    # takes much longer to compress
    mode:                      str   = "standard"
    # Refuse to restore files that are larger than this many bytes. Holds for damaged
    # and hostile files too, whatever size they claim
    max_output:                Optional[int] = None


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


# Changes to an older version are used if they have at most this part of the size of the
# whole file as AirOne stores it otherwise. The older version is a burden.
_WORTHWHILE_PATCH = 0.8
# The slow compressors are not tried if they would have to make the file smaller than
# this part of what a quick run of zstd gives.
_BEST_GAIN = 0.4

# If AIR2 finds little to take apart, general compressors can do better. A quick run of
# zstd tells: it gets close to the size of the AIR2 file. "Close" is more generous if
# much can be gained. The others are slow, so other files, and large ones, are not tried
# twice. Neither are archives of videos and the like, which zstd does not make smaller: the
# others gain less than 1% there, and that is not worth it from a few MB on.
_WHOLE_MAX = 64 * 1024 * 1024
_WHOLE_GAIN = 0.995
_WHOLE_MAX_WITHOUT_GAIN = 8 * 1024 * 1024
_WHOLE_CLOSE = 1.02
_WHOLE_RATIO = 0.7
_WHOLE_CLOSE_IF_SMALL = 1.1

# Redrawing a gradient runs a PNG encoder, and its bytes depend on the zlib
# build of the machine. A file that is exact here could be unreadable elsewhere,
# so the strategy only opens files that older versions wrote.
_READ_ONLY_STRATEGIES = {"procedural_gradient"}


def _check_restored(raw_data: bytes, container: dict, strategy_name: str) -> Optional[str]:
    """
    Raise if *raw_data* is known to be wrong. Return None if it is proven equal
    to the original, or else (for files from older versions, which have no
    hash) the reason why that is unknown.
    """
    expected_hash = container["metadata"].get("sha256")
    same_length = len(raw_data) == container["original_size"]

    if expected_hash is None:
        if strategy_name == "procedural_gradient" or (
            strategy_name == "semantic_json" and not same_length
        ):
            # Rebuilt from its meaning; older versions accepted small differences
            return ("It was saved by an older AirOne version that rebuilt this kind of "
                    "file. The restored file may not be identical to the original.")
        if same_length:
            return ("It was saved by an older AirOne version without a checksum. "
                    "The restored file cannot be verified.")
    elif same_length and get_hash(raw_data) == expected_hash:
        return None

    raise DecompressionError(
        "The restored data does not match the original file. "
        "The .air file is damaged, so nothing was written."
    )


class _TooLarge(Exception):
    """The file is not needed, because it became too large."""


class _Buffer(io.BytesIO):
    """Stops whoever writes *below* or more bytes to it."""

    def __init__(self, below: Optional[float]) -> None:
        super().__init__()
        self._below = below

    def write(self, data) -> int:
        if self._below is not None and self.tell() + len(data) >= self._below:
            raise _TooLarge
        return super().write(data)


def _quick_size(path: str) -> int:
    with open(path, "rb") as fh:
        return len(zstandard.ZstdCompressor(level=3).compress(fh.read()))


def _warn_stored_whole(reason: str) -> None:
    warnings.warn(
        f"{reason}, so the whole file was stored. It opens without the older version.",
        StoredWholeWarning,
        stacklevel=4,
    )


def _has_other_content(path: str, data: bytes) -> bool:
    """True if *path* is a non-empty file that differs from *data*."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False
    if os.path.getsize(path) != len(data):
        return True
    with open(path, "rb") as fh:
        return fh.read() != data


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
        # Whoever passes a registry wants exactly those strategies
        self._use_air2   = registry is None
        self._registry   = registry or _build_default_registry()
        self._config     = config or AirOneConfig()
        self._analyser   = AnalysisEngine()
        self._selector   = StrategySelector(self._registry)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compress_file(
        self,
        input_path: str,
        output_path: str,
        progress: Optional[air2.Progress] = None,
        base: Optional[str] = None,
    ) -> CompressionResult:
        """
        Compress *input_path* → *output_path* (.air).
        Returns the winning :class:`CompressionResult`.

        PDF, ZIP, Office, GZIP and JPEG files become AIR2 files. For these,
        *progress* is called with the number of bytes that are done and their total.

        *base* is an older version of any type of file. If the changes are clearly
        smaller than the whole file, only they are stored, and *base* is needed again
        to open the result. Its ``metadata`` then has ``base_path`` and ``base_size``.
        """
        if base is not None:
            return self._compress_changes(base, input_path, output_path, progress)
        if self._use_air2 and air2.supports(input_path):
            if air2.is_available():
                if os.path.getsize(input_path) > _WHOLE_MAX:
                    return air2.compress_file(
                        input_path, output_path, self._config.mode, progress
                    )
                whole = self._whole(input_path, progress=progress)
                assert whole is not None  # there is no limit
                # Only now, because the output can be the input
                with atomic_write(output_path) as out:
                    out.write(whole[1])
                return whole[0]
            warnings.warn(
                f"{input_path} could become smaller. {air2.CORE_MISSING}",
                CoreMissingWarning,
                stacklevel=3,
            )
        return self._compress_air1(input_path, output_path)

    def _whole(
        self,
        input_path: str,
        below: Optional[float] = None,
        progress: Optional[air2.Progress] = None,
    ) -> Optional[Tuple[CompressionResult, bytes]]:
        """
        The smallest way to store the whole file, as the result and the content of the
        .air file. With *below*, None if that is not smaller than so many bytes, or
        clearly will not be.
        """
        best: Optional[Tuple[CompressionResult, bytes]] = None
        size = os.path.getsize(input_path)
        by_air2 = self._use_air2 and air2.is_available() and air2.supports(input_path)
        if by_air2:
            buffer = _Buffer(below)
            try:
                result = air2.compress(input_path, buffer, self._config.mode, progress)
                best = result, buffer.getvalue()
            except _TooLarge:
                pass
            if size > _WHOLE_MAX:
                return best

        if best is not None:
            quick = _quick_size(input_path)
            close = _WHOLE_CLOSE_IF_SMALL if quick < _WHOLE_RATIO * size else _WHOLE_CLOSE
            if quick > close * len(best[1]):
                return best
            if quick > _WHOLE_GAIN * size and size > _WHOLE_MAX_WITHOUT_GAIN:
                return best
        elif below is not None and below < _BEST_GAIN * _quick_size(input_path):
            return None

        try:
            # The others can refuse to open files with a size limit
            result = self._best_air1(input_path, only="traditional_" if by_air2 else "")
        except CompressionError:
            if by_air2:
                return best
            raise
        data = AirFileFormat.encode(result)
        if best is not None and len(best[1]) <= len(data):
            return best
        return None if below is not None and len(data) >= below else (result, data)

    def _compress_air1(self, input_path: str, output_path: str) -> CompressionResult:
        result = self._best_air1(input_path)
        AirFileFormat.write(output_path, result)
        return result

    def _best_air1(self, input_path: str, only: str = "") -> CompressionResult:
        """*only* is how the names of the strategies start that may be used."""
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
            if candidate.strategy_name in _READ_ONLY_STRATEGIES:
                continue
            if not candidate.strategy_name.startswith(only):
                continue
            try:
                # Memory safety check
                if not self._is_memory_safe(candidate.strategy_name):
                    continue

                compressor = self._registry.get(candidate.strategy_name)
                result = compressor.compress(raw_data, analysis)

                # Lossless verification. Strategies that rebuild the file from its
                # meaning can be inexact by design, so those are always checked.
                if self._config.always_verify or not candidate.strategy_name.startswith(
                    "traditional_"
                ):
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

        # 5. Add what decompress_file needs to open and check it
        best_result.metadata = {
            **best_result.metadata,
            "strategy_name": best_result.strategy_name,
            "sha256": get_hash(raw_data),
        }
        return best_result

    def _compress_changes(
        self,
        base: str,
        input_path: str,
        output_path: str,
        progress: Optional[air2.Progress],
    ) -> CompressionResult:
        if air2.is_same_file(base, output_path):
            raise CompressionError(
                f"{output_path} is the older version, which is needed to open the result. "
                "Choose another output path."
            )
        started = time.perf_counter()
        mode = self._config.mode
        patch = air2.make_patch(base, input_path, mode, progress)
        if isinstance(patch, str):
            result = self.compress_file(input_path, output_path, progress)
            _warn_stored_whole(patch)
            return result

        # Stops early if the whole file becomes too large, so this is quick for small patches
        whole = self._whole(input_path, below=len(patch) / _WORTHWHILE_PATCH)
        if whole is not None:
            result, data = whole
            with atomic_write(output_path) as out:
                out.write(data)
            _warn_stored_whole("The versions differ too much")
            return result
        size = os.path.getsize(input_path)
        with atomic_write(output_path) as out:
            out.write(patch)
        return CompressionResult(
            compressed_data=b"",
            original_size=size,
            compressed_size=len(patch),
            strategy_name=f"air2_patch_{mode}",
            execution_time=time.perf_counter() - started,
            metadata={"base_path": base, "base_size": os.path.getsize(base)},
        )

    def decompress_file(
        self,
        input_path: str,
        output_path: str,
        progress: Optional[air2.Progress] = None,
        base: Optional[str] = None,
        replace_base: bool = True,
    ) -> int:
        """
        Decompress *input_path* (.air) → *output_path*.
        Returns the number of bytes written.

        The content decides how the file is read. *progress* is only used for AIR2 files,
        and *base* only for those that hold the changes to an older version: it is that
        version, or a folder that contains it. Unless *replace_base*, it is an error if
        the result would replace that version.
        """
        if base is not None and not replace_base:
            air2.check_output(output_path, base)
        with open(input_path, "rb") as src:
            if not src.seekable():
                # A pipe can be read only once, but its type has to be known first
                with tempfile.TemporaryDirectory(prefix="airone-") as folder:
                    copy = os.path.join(folder, "input.air")
                    with open(copy, "wb") as fh:
                        shutil.copyfileobj(src, fh)
                    return self.decompress_file(
                        copy, output_path, progress, base, replace_base
                    )
            magic = src.read(10)
            src.seek(0)
            if magic.startswith(air2.MAGIC):
                return air2.decompress(
                    src, output_path, self._config.max_output, progress, base, replace_base
                )
        if magic == StreamingCompressor.MAGIC:
            return StreamingCompressor().decompress_file(
                input_path, output_path, max_output=self._config.max_output
            )
        return self._decompress_air1(input_path, output_path)

    def _decompress_air1(self, input_path: str, output_path: str) -> int:
        container = AirFileFormat.read(input_path)
        check_size(container["original_size"], self._config.max_output)
        metadata = container["metadata"]
        strategy_name = _strategy_of(metadata)

        try:
            compressor = self._registry.get(strategy_name)
            data = container["compressed_data"]
            if self._config.max_output is None:
                raw_data = compressor.decompress(data, metadata)
            else:
                raw_data = compressor.decompress_limited(
                    data, metadata, self._config.max_output
                )
        except AirOneError:
            raise
        except Exception as exc:
            raise DecompressionError(
                f"The .air file is damaged ({strategy_name}: {exc})"
            ) from exc

        doubt = _check_restored(raw_data, container, strategy_name)
        if doubt is not None:
            if _has_other_content(output_path, raw_data):
                raise DecompressionError(
                    f"{output_path} already exists and differs from the restored file. "
                    f"{doubt} Choose another output path to keep both."
                )
            warnings.warn(f"{input_path}: {doubt}", IntegrityWarning, stacklevel=4)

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
