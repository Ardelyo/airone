# Changelog

All notable changes to AirOne are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

### Added
- **AirOne in the browser** (`web/`): a page that makes files smaller, opens `.air` files and sends only the changes to an older version, on the device and without installing anything. `python web/build.py` produces a single HTML file and a static website.
- **AIR2 format for PDF, ZIP, Office, GZIP and JPEG files.** On 190 public files (195 MB) the result was 65.9% of the original size, or 61.1% with `--mode small`; before it was 87.4%. Every part is rebuilt and compared before it is written. The format is specified in `docs/format/air2.md`.
- The Rust core in `core/`, an optional package that reads and writes AIR2. Without it, these files are compressed as before, with a warning.
- `airone compress --mode small`, and `airone decompress --max-output BYTES` for files from strangers. The limit also holds for files that lie about their size. Files stored with a strategy that has no such limit are refused: some JSON files, and images and PDFs from older versions.
- **`--base` for sending only the changes since an older version**, in `airone compress`, `airone decompress`, and the Python API. On 33 pairs of public Word, Excel and PowerPoint files the changes were 10.8% of the new file (median), and the whole file 73%. If the changes are not clearly smaller, the whole file is stored, with a `StoredWholeWarning`. The older version is recognised by its SHA-256; a wrong one gives a `BaseFileError` before anything is written.
- `airone decompress` also opens files written by `StreamingCompressor`.
- The progress bar shows the real progress of AIR2 files.

### Fixed
- **Files that could not be opened again.** `.air` files written with the gradient, Brotli or LZMA strategy did not record their strategy, so decompressing failed. Existing files of this kind open again.
- **Gradient files that opened on one computer only.** The strategy redraws the PNG, and the resulting bytes depend on the installed zlib. New files no longer use it; older ones still open.
- **Images that changed slightly.** PNG files whose pixels differed by up to two levels passed as lossless. The comparison is now byte for byte.
- **Undetected damage.** `.air` files had no checksum, so a damaged file could be restored wrongly without an error. New files store the SHA-256 of the original. `StreamingCompressor` now also notices missing windows and checks single windows.
- A failed compress or decompress no longer overwrites an existing output file.
- Restoring a file from an older version no longer replaces an existing file with different content.
- `always_verify=False` no longer skips the check for strategies that can be inexact.
- `airone analyze --format json` printed a progress label in front of the JSON when its output was piped. The label now goes to stderr. The text report shows the content type of images again.
- Damaged Zstandard data and deltas raise `DecompressionError` instead of an error of the library, and Zstandard data that is cut off is no longer accepted by `ZstdCompressor.decompress_limited`.
- `StreamingCompressor` removes its temporary file when it fails or is interrupted.
- `PDFSemanticCompressor` crashed when it was given only bytes, and `OfficeSemanticCompressor` left out parts that it could not read.
- Finding similar files crashed when the same name was added twice.
- `airone --version` and the installed package report the same version.
- `pytest` finds the `scripts` folder when run as in CI.
- `pip install .` works: the build backend was invalid, nine packages were left out, and `psutil` was not declared.
- LSH signatures overflowed on NumPy 2 and lost precision on NumPy 1.

### Changed
- PDF, ZIP, Office, GZIP and JPEG files are also tried with the general compressors if those come close to AIR2, and the smallest result is kept.
- Brotli 1.2.0 or newer is required, because older versions cannot limit the output.
- Python 3.9 is now the minimum. Version 3.8 was listed but already failed to import.
- Files from older versions open with an `IntegrityWarning`, because they have no checksum. Old gradient files get a stronger warning: the restored image may not be identical to the original.

---

## [1.0.0] - 2026-04-21 — Production Release

### Added
- **PDF Positional Reconstructor v2**: CTM-based pixel-perfect element placement
- **MinHash LSH Similarity Engine**: O(n) scaling to millions of files with 100% precision/recall on benchmarks
- **Office Document Semantic Compressor**: DOCX, XLSX, PPTX decomposition with Brotli XML + media deduplication
- **Streaming Compressor**: Window-based O(1)-memory compression with random-access decompression
- **Deep Benchmark Suite**: `scripts/deep_benchmark.py` — full corpus, delta, LSH, and streaming benchmarks
- **141 passing tests** across all architectural layers

### Changed
- `ZstdCompressor` now accepts `level` parameter at construction (default 19)
- Strategy registry `_build_default_registry` is now importable for testing

---

## [0.4.0] - 2026-04-20 — Phase 4: Neural Codecs

### Added
- ONNX Runtime inference engine for domain-specific neural codecs
- PyTorch training pipeline with ONNX export
- Delta encoding (`DeltaEncoder`, `DeltaCollectionEncoder`) using ZSTD patch-from
- Benchmark runner with JSON/CSV/terminal output
- Phase 4 test suite (95 tests)

---

## [0.3.0] - 2026-04-20 — Phase 3: Semantic Documents

### Added
- `PDFDecomposer`: page-by-page semantic decomposition
- `PDFSemanticCompressor`: component-aware PDF compression
- `ContentAddressableStorage`: SHA-256 block deduplication
- `SimilarityAnalyser`: O(n²) Jaccard similarity (replaced by LSH in v1.0)
- `CollectionOptimizer`: CAS + similarity for collection-level compression
- Brotli and LZMA traditional codecs
- Extended CLI `analyse` command

---

## [0.2.0] - 2026-04-19 — Phase 2: Intelligence Layer

### Added
- `FormatDetector`: magic-byte + extension file type identification
- `ImageClassifier`: gradient vs solid vs natural image classification
- `EntropyAnalyser`: Shannon entropy measurement for compressibility estimation
- `GradientCompressor`: procedural image codec
- `StrategySelector`: entropy + format-aware codec selection
- Phase 2 test suite

---

## [0.1.0] - 2026-04-19 — Phase 1: Foundation

### Added
- `.air` container format (msgpack header + zstd body)
- `ZstdCompressor` — universal baseline codec
- `CompressionOrchestrator` — end-to-end pipeline
- `verify_lossless` — round-trip fidelity checking
- Initial CLI (`compress`, `decompress`)
- Foundation test suite
