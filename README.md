# AirOne — Intelligent Semantic Compression Platform

<p align="center">
  <img src="https://img.shields.io/badge/version-1.0.0-blue.svg" />
  <img src="https://img.shields.io/badge/tests-495%20passing-brightgreen.svg" />
  <img src="https://img.shields.io/badge/python-3.9%2B-blue.svg" />
  <img src="https://img.shields.io/badge/license-MIT-green.svg" />
  <img src="https://img.shields.io/badge/lossless-100%25-brightgreen.svg" />
  <img src="https://img.shields.io/badge/report-Technical%20PDF-orange.svg" />
</p>

<p align="center">
  <b>📄 <a href="docs/AirOne_Technical_Report_v1.0.docx">Download Full Technical Report (DOCX, Bilingual EN+ID)</a></b><br/>
  <i>by Ardellio Satria Anindito — 16 years old</i>
</p>

> **AirOne** is a production-ready, multi-layer intelligent compression platform that understands what it compresses. It achieves **up to 25× compression** on text, **100% lossless** fidelity on all file types, and **O(n) scaling** to millions of files using MinHash LSH.

---

## Benchmark Results (v1.0.0)

| Data Type | Strategy | Ratio | Speed |
|-----------|----------|-------|-------|
| JSON logs | ZSTD-19 | **24.95×** | 700ms/MB |
| JSON logs | Brotli-9 | 21.08× | 26ms/MB |
| Text corpus | ZSTD-19 | **8.01×** | 512ms/MB |
| Binary (low entropy) | LZMA | **16.08×** | 330ms/MB |
| Binary (high entropy) | ZSTD | 1.00× | 54ms/MB |
| Similar files (delta) | DeltaEncoder | **11.95×** (91.6% savings) | 130ms |
| 10MB stream (4MB window) | StreamingCompressor | **10.18×** | 7.3s |

> **All results verified lossless. 495 tests passing.**

### PDF, ZIP, Office, GZIP and JPEG files (AIR2)

These files are compressed inside, so ZIP or ZSTD cannot make them much smaller. AirOne takes the inner compression apart, stores the content with a stronger codec, and rebuilds the original bit for bit when the file is opened.

Size after compression, as a share of the original (190 public files, 195 MB, all restored bit for bit):

| Files | AirOne before | `standard` | `small` |
|---|---:|---:|---:|
| PDF (69) | 80.8% | 68.2% | 64.1% |
| DOCX (25) | 81.6% | 66.7% | 61.6% |
| PPTX (25) | 86.0% | 65.8% | 62.6% |
| XLSX (25) | 88.2% | 59.0% | 49.4% |
| ZIP, JAR, WHL (14) | 94.3% | 59.5% | 53.3% |
| JPEG (25) | 98.0% | 81.5% | 81.5% |
| GZIP (6) | 99.5% | 92.5% | 86.1% |
| **All (190, with one PNG)** | **87.4%** | **65.9%** | **61.1%** |

On 4 cores, `standard` compressed 5.2 MB/s and `small` 1.8 MB/s; both opened at about 20 MB/s. That is slower than unzip, so AIR2 saves time only when the connection is slow. None of these files became larger than before AIR2 ([sizes](docs/research/air2/data/stage2/whole_files.tsv)): AirOne also tries general compressors where they could do better. Results per file: [stage1_measurements.tsv](docs/research/air2/data/stage1_measurements.tsv). The format is described in [air2.md](docs/format/air2.md).

### Sending a new version of a file

If the receiver still has the older version, send only the changes:

```bash
airone compress report-v2.docx --base report-v1.docx -o report-v2.docx.air
airone decompress report-v2.docx.air --base report-v1.docx -o report-v2.docx
```

`--base` can also be a folder that contains the older version. It has to be exactly the same file, byte for byte.

Median size of what has to be sent, as a share of the new file (80 pairs of public files that were not used during development):

| New version of | Whole file | Changes only |
|---|---:|---:|
| Word, OpenDocument (13) | 73% | 15% |
| Excel (12) | 72% | 13% |
| PowerPoint (8) | 81% | 0.8% |
| PDF (10) | 75% | 17% |
| ZIP (4) | 89% | 0.2% |
| Python packages (12) | 84% | 2.6% |
| npm packages (12) | 93% | 5.1% |
| NuGet packages (3) | 74% | 47% |
| Rust crates (6) | 100% | 94% |

- **When it does not help:** versions with little in common, archives that were packed with an unusual compressor (many Rust crates), encrypted files, video. If the changes are not clearly smaller, AirOne stores the whole file and tells you so.
- Works for files up to 512 MB and needs the Rust core. Making the changes for a 96 MB archive took 85 seconds and 1.1 GB of memory; most documents take a second or two.
- **Privacy:** `.air` files are not encrypted, and contain the SHA-256 of the original and of the older version. Whoever has a candidate can check whether it is the same file. Encrypt the `.air` file if the content is secret.
- It pays off for large files, slow or metered connections, and many receivers. Details: [stage2.md](docs/research/air2/stage2.md) (Indonesian).

---

## Architecture

```
AirOne v1.0
├── Analysis Layer          Format detection, entropy measurement, image classification
├── Strategy Engine         Auto-selects best codec per file type
├── Compression Layer
│   ├── Traditional         ZSTD / Brotli / LZMA
│   ├── Procedural          Gradient-aware image compressor (opens older files only)
│   ├── Semantic            PDF decomposer, Office (DOCX/XLSX/PPTX) compressor
│   └── Neural              ONNX runtime inference + PyTorch trainer
├── Collection Engine
│   ├── CAS Deduplication   SHA-256 content-addressed block store
│   ├── Delta Encoding      ZSTD patch-from for versioned file sets
│   └── LSH Similarity      MinHash LSH — O(n) scaling to millions of files
├── Core
│   ├── Streaming           Window-based O(1) memory compression for huge files
│   ├── File Format         .air container (msgpack header + zstd body)
│   ├── AIR2                PDF, ZIP, Office, GZIP, JPEG — Rust core in core/
│   └── Verification        Lossless round-trip checking
└── CLI                     click-based command line interface
```

---

## In the browser

`.air` files can be made and opened in a web browser, without installing AirOne. The files stay on the device: nothing is uploaded, and the security policy of the page forbids it to send them anywhere.

```bash
python web/build.py
```

This needs [Rust](https://rustup.rs) 1.99.1 or newer with the target `wasm32-unknown-unknown`, and clang. It produces `web/dist/airone.html`, a single file that works when opened from disk, and `web/dist/site/`, to put on a web server. See [web/README.md](web/README.md) for what it can and cannot do.

---

## Installation

Requires Python 3.9 or newer. AirOne is not on PyPI, so install it from source:

```bash
git clone https://github.com/Ardelyo/airone
cd airone

# Core dependencies only
pip install .

# With ML/neural codec support
pip install ".[ml]"

# Development environment
pip install -e ".[dev]"
```

The AIR2 format for PDF, ZIP, Office, GZIP and JPEG files needs the Rust core. Download the wheel for your system from [Releases](https://github.com/Ardelyo/airone/releases) and install it with `pip install <file>.whl`. If there is no release yet, build it with [Rust](https://rustup.rs) 1.99.1 or newer:

```bash
pip install ./core
```

Without the core, AirOne still compresses these files the old way and tells you so. It cannot open AIR2 files then.

---

## Quick Start

### CLI

```bash
# Compress a file
airone compress document.pdf -o document.pdf.air

# Smaller, but takes several times longer to compress (PDF, ZIP, Office, GZIP, JPEG)
airone compress slides.pptx --mode small

# Only the changes since an older version, which the receiver has too
airone compress report-v2.docx --base report-v1.docx
airone decompress report-v2.docx.air --base report-v1.docx -o report-v2.docx

# Decompress
airone decompress document.pdf.air -o restored.pdf

# A file from a stranger: refuse it if the original is larger than 1 GB
# (also refuses some JSON files, and images and PDFs from older versions)
airone decompress unknown.zip.air --max-output 1000000000

# Analyse without compressing
airone analyze document.pdf
```

### Python API

```python
from airone.orchestrator.orchestrator import CompressionOrchestrator

orch = CompressionOrchestrator()

# Compress (auto-selects best strategy)
result = orch.compress_file("invoice.pdf", "invoice.pdf.air")
print(f"Compressed {result.ratio:.1f}x in {result.execution_time*1000:.0f}ms")

# Decompress
orch.decompress_file("invoice.pdf.air", "invoice_restored.pdf")

# Only the changes since an older version
orch.compress_file("report-v2.docx", "report-v2.docx.air", base="report-v1.docx")
orch.decompress_file("report-v2.docx.air", "report-v2.docx", base="report-v1.docx")
```

### Collection Optimization (LSH)

```python
from airone.collection.lsh import ScalableCollectionAnalyser

analyser = ScalableCollectionAnalyser()
analyser.ingest_files(my_file_paths)           # O(n) indexing
clusters = analyser.find_clusters(threshold=0.6)
print(f"Found {len(clusters)} similarity clusters")
```

### Streaming Large Files

```python
from airone.core.streaming import StreamingCompressor

sc = StreamingCompressor(window_size=64 * 1024 * 1024)  # 64MB windows
manifest = sc.compress_file("50gb_dataset.bin", "50gb_dataset.air")
print(f"Compressed {manifest.window_count} windows, ratio={manifest.window_count}x")

# Random access — decompress only window 42
sc.decompress_window("50gb_dataset.air", window_index=42)
```

---

## Running Tests

```bash
# All tests
pytest tests/ -v

# With coverage report
pytest tests/ --cov=airone --cov-report=html

# Just one module
pytest tests/test_lsh_similarity.py -v

# The Rust core
cd core && cargo test --release
```

---

## Running Benchmarks

```bash
python scripts/deep_benchmark.py
```

Results are saved to `results/benchmark_<timestamp>.json`.

---

## Project Structure

```
airone/
├── airone/                     # Main package
│   ├── analysis/               # Format detection & analysis
│   ├── benchmarks/             # Benchmark runner
│   ├── cli/                    # CLI commands
│   ├── collection/             # CAS, delta, LSH
│   ├── compressors/            # All codec implementations
│   │   ├── neural/             # ONNX runtime + PyTorch trainer
│   │   ├── procedural/         # Gradient-aware image codec
│   │   ├── semantic/           # PDF, Office, PDF reconstructor v2
│   │   └── traditional/        # ZSTD, Brotli, LZMA
│   ├── core/                   # Streaming, file format, verification
│   ├── orchestrator/           # Pipeline orchestrator
│   └── strategy/               # Strategy registry & selector
├── core/                       # Rust core for the AIR2 format
├── tests/                      # 495 tests across all modules
├── scripts/                    # Benchmark & utility scripts
├── results/                    # Benchmark output (JSON, CSV)
├── examples/                   # Usage examples
├── docs/                       # Documentation
├── pyproject.toml
├── setup.py
├── CHANGELOG.md
└── README.md
```

---

## 🖼️ Visual Benchmarking & Research Data

> Research-grade visualizations generated from live benchmark runs on the AirOne v1.0 platform.

---

### 📊 Research Dashboard (Summary)

<p align="center">
  <img src="assets/bench_research_dashboard.png" alt="AirOne Research Dashboard" width="100%" />
</p>

---

### 📈 Compression Ratios by Strategy

<p align="center">
  <img src="assets/bench_compression_ratios.png" alt="Compression Ratios" width="90%" />
</p>

> **Correction:** The 640× shown for the Procedural Gradient strategy could not be reproduced. On `gradient_4096.png` it measured 85× for the whole `.air` file, and the restored image differed by one colour level. AirOne no longer uses this strategy for new files, because the redrawn PNG can also differ between computers. The same image now shrinks 58× with ZSTD and comes back byte for byte.

---

### ⚡ Speed vs. Compression Ratio (Pareto Frontier)

<p align="center">
  <img src="assets/bench_speed_scatter.png" alt="Speed vs Ratio Scatter" width="90%" />
</p>

> ZSTD-19 sits in the sweet spot — high ratio with reasonable speed.

---

### 🎯 Strategy Selection Heatmap

<p align="center">
  <img src="assets/bench_strategy_heatmap.png" alt="Strategy Heatmap" width="90%" />
</p>

> The AirOne Analysis Engine automatically routes each file type to its optimal strategy. Higher scores (warmer color) indicate a better fit.

---

### 📦 File Size Savings: Original vs. Compressed

<p align="center">
  <img src="assets/bench_size_waterfall.png" alt="File Size Savings" width="90%" />
</p>

---

### 🔬 Lossless Pixel-Perfect Proof (Before / After)

<p align="center">
  <img src="assets/bench_visual_comparison.png" alt="Visual Lossless Comparison" width="100%" />
</p>

> **Left:** Original photograph. **Centre:** Restored from `.air` container. **Right:** Pixel difference map (magnified 8×). The difference image is fully black — confirming **Infinity PSNR** and zero data loss.

---

## 📈 Platform Stability

AirOne 1.0 incorporates production-grade safety features:
- **Memory Budgeting**: Integrated `psutil` checks prevent OOM during heavy LZMA/Neural operations.
- **LSH Deduplication**: $O(n)$ collection analysis at 50+ files/sec.
- **Lossless Verification**: Every compression cycle is verified by an internal decompress-and-compare loop, byte for byte.
- **Checksums**: Every new `.air` file stores the SHA-256 of the original (streaming files: of each window). A damaged file is refused instead of restored wrongly. Files from older versions still open, with a warning that they cannot be verified.

---

## 📄 License

MIT © AirOne Team
