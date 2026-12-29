# Tahap 0: Fondasi v1 — Rencana Kerja

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** AirOne v1 bisa dipasang, setiap file `.air` yang dibuatnya bisa dibuka lagi, dan kerusakan selalu ketahuan.

**Architecture:** Orchestrator menulis nama strategi dan SHA-256 file asli ke metadata AIR1, lalu mengeceknya saat membuka. Semua hasil ditulis lewat satu fungsi penulisan atomik. Tidak ada perubahan pada tata letak biner AIR1, jadi AirOne lama masih bisa membaca file baru.

**Tech Stack:** Python 3.9+, setuptools, pytest, click, tkinter.

**Spec:** `docs/superpowers/specs/2026-12-28-air2-core-design.md`, bagian "Tahap 0". Tahap 1 mendapat rencana sendiri setelah ini selesai.

## Global Constraints

- Python minimum 3.9.
- Dependensi hanya didaftarkan di `pyproject.toml`; `psutil` termasuk di dalamnya.
- Perbandingan hasil selalu byte demi byte, tanpa pengecualian untuk PNG.
- File AIR1 lama tetap bisa dibuka. Yang tanpa hash memunculkan peringatan "tidak bisa diverifikasi"; gradient memunculkan peringatan yang lebih tegas.
- API memakai `warnings.warn`; CLI dan GUI menampilkannya. Teks aplikasi berbahasa Inggris, mengikuti yang sudah ada.
- Pesan aplikasi tidak boleh menyuruh memasang `airone` atau `airone-core` dari PyPI, karena kedua nama itu belum dimiliki proyek.
- Satu bit rusak di file `.air` baru tidak boleh menghasilkan file salah tanpa pesan.

## Review Focus

- Membuka file rusak ke path yang sudah berisi file: file lama harus tetap utuh (Task 3).
- Output berupa symlink atau `/dev/null`: tidak boleh diganti menjadi file biasa (Task 2).
- Hak akses hasil mengikuti umask atau file yang ditimpa, bukan 0600 dari file sementara (Task 2).
- File terpotong, kosong, atau bukan `.air`: pesan yang jelas, bukan `MemoryError` atau kesalahan zstd mentah (Task 3).
- File lama dari Brotli dan LZMA: metadatanya juga tidak punya nama strategi, jadi sekarang gagal dibuka seperti gradient (Task 3).

## Peta file

| File | Tugas |
|---|---|
| `airone/core/atomic.py` (baru) | `atomic_write` |
| `airone/core/notices.py` (baru) | `call_with_notices`, dipakai CLI dan GUI |
| `airone/core/verification.py` | Perbandingan byte |
| `airone/core/file_format.py` | Baca/tulis AIR1, tolak file terpotong |
| `airone/orchestrator/orchestrator.py` | Nama strategi, hash, file lama |
| `airone/collection/lsh.py` | Hash dalam `uint64` |
| `pyproject.toml`, `setup.py`, 9 `__init__.py`, `ci.yml` | Pemasangan |

---

### Task 1: Paket bisa dipasang

**Files:** Modify `pyproject.toml`, `setup.py`, `requirements/base.txt`, `.github/workflows/ci.yml`, `airone/compressors/neural/{trainer,onnx_runtime}.py` (pesan). Create `__init__.py` kosong di `airone/{analysis,benchmarks,cli,collection,compressors,compressors/neural,compressors/semantic,core,orchestrator}`. Test: `tests/test_packaging.py`.

- [x] Tulis tes yang gagal:
  - `test_every_code_folder_is_a_package`: setiap folder di `airone/` yang berisi `.py` punya `__init__.py`.
  - `test_third_party_imports_are_declared`: setiap import tingkat atas pihak ketiga di `airone/`, kecuali `torch`, `torchvision`, `onnx`, `onnxruntime`, ada di `dependencies` `pyproject.toml`.
  - `test_no_message_points_to_unowned_pypi_name`: tidak ada `pip install airone` di `airone/**/*.py`.
- [x] Jalankan `pytest tests/test_packaging.py`; ketiganya gagal.
- [x] Ubah: `build-backend = "setuptools.build_meta"`; `requires-python = ">=3.9"`; tambah `psutil>=5.9.0`; `[tool.setuptools.packages.find] include = ["airone*"]`; `setup.py` tinggal `setup()`; target ruff dan black `py39`; `python_version` mypy menjadi `3.10` (minimum yang didukung mypy); matriks CI tanpa 3.8.
- [x] CI: job `package` yang membangun wheel, memasangnya di venv bersih, lalu dari luar repo menjalankan `compress`, `decompress`, dan `cmp`.
- [x] Jalankan langkah job `package` secara lokal di Python 3.9 dan 3.13. Hasil: `cmp` tanpa keluaran.
- [x] Commit.

### Task 2: Perbandingan persis dan penulisan atomik

**Files:** Create `airone/core/atomic.py`. Modify `airone/core/verification.py`. Test: `tests/test_integrity.py`.

**Interfaces — Produces:** `atomic_write(path: str | os.PathLike) -> ContextManager[BinaryIO]`.

- [x] Tulis tes yang gagal:
  - `verify_lossless` menolak dua PNG yang pikselnya beda 1 tingkat, dan dua PNG berpiksel sama tetapi byte-nya beda.
  - `atomic_write`: isi masuk setelah selesai; saat exception, file lama utuh dan tidak ada sisa file sementara; symlink tetap symlink dan targetnya yang berubah; hak akses `0o666 & ~umask` untuk file baru dan dipertahankan untuk file lama; `/dev/null` tetap character device.
- [x] Jalankan; gagal.
- [x] Implementasi: file sementara di folder tujuan (setelah `realpath`), lalu `os.replace`. Kalau path ada tetapi bukan file biasa, tulis langsung.
- [x] Jalankan; lulus. Commit.

### Task 3: File AIR1 selalu bisa dibuka dan dicek

**Files:** Modify `airone/orchestrator/orchestrator.py`, `airone/core/file_format.py`, `airone/exceptions.py`, `tests/test_routing.py`. Test: `tests/test_integrity.py`.

**Interfaces — Consumes:** `atomic_write`. **Produces:** `airone.exceptions.IntegrityWarning(UserWarning)`; metadata AIR1 selalu memuat `strategy_name: str` dan `sha256: str` (hex file asli).

- [x] Tulis tes yang gagal:
  - Untuk Brotli, LZMA, zstd, JSON, dan gradient: `compress_file` lalu `decompress_file` identik, tanpa peringatan.
  - File lama (metadata hanya `quality`, `preset`, `level`, atau `kind`) terbuka dan memunculkan `IntegrityWarning`; untuk `kind` pesannya memuat "may not be identical".
  - Balik setiap bit di file kecil hasil zstd dan 300 bit acak di file dari data acak 40.000 byte: hasilnya identik atau `AirOneError`. Tidak pernah salah diam-diam.
  - File terpotong di setiap panjang, file kosong, dan file teks: `AirOneError`.
  - Kegagalan membuka tidak mengubah file yang sudah ada di path tujuan.
- [x] Ubah `test_routing.py`: `gradient_4096.png` (tidak identik) harus kembali byte demi byte lewat strategi lain; gradient buatan Pillow yang identik tetap memakai `procedural_gradient`.
- [x] Jalankan; gagal.
- [x] Implementasi. Strategi file lama ditebak dari kunci metadata: `kind` → `procedural_gradient`, `quality` → `traditional_brotli`, `preset` → `traditional_lzma`, selain itu `traditional_zstd`. `AirFileFormat.read` menolak kalau `512 + meta_len + comp_size` melebihi ukuran file, sebelum membaca. Exception non-AirOne dari kompresor dibungkus `DecompressionError`. Panjang hasil juga dicek terhadap `original_size`.
- [x] Jalankan; lulus. Commit.

### Task 4: Peringatan terlihat di CLI dan GUI

**Files:** Create `airone/core/notices.py`. Modify `airone/cli/commands/decompress.py`, `airone_gui.py`. Test: `tests/test_cli.py`.

**Interfaces — Consumes:** `IntegrityWarning`. **Produces:** `call_with_notices(fn, *args) -> tuple[Any, list[str]]`; menangkap `IntegrityWarning` saja, peringatan lain diteruskan.

- [x] Tes: `decompress` file lama keluar dengan kode 0 dan mencetak peringatannya; file baru tidak mencetak peringatan; file rusak keluar dengan kode bukan 0.
- [x] Jalankan; gagal. Implementasi. GUI menulis peringatan ke log dengan tag `warn`.
- [x] Jalankan; lulus. Jalankan GUI di layar virtual kalau tkinter tersedia. Commit.

### Task 5: LSH di NumPy 2

**Files:** Modify `airone/collection/lsh.py`. Test: `tests/test_lsh_similarity.py` (4 tes yang sudah gagal).

- [x] Tambah `test_signature_matches_exact_arithmetic`: tanda tangan sama dengan `min((a*x+b) % P)` yang dihitung dengan bilangan Python untuk shingle bernilai di atas 2^63.
- [x] Implementasi: `_a`, `_b` bertipe `uint64`; `x % P` lebih dulu, sehingga hasil kali di bawah 2^62.
- [x] Jalankan `pytest tests/test_lsh_similarity.py`; semua lulus, juga dengan NumPy 1.x di Python 3.9. Commit.

### Task 6: Dokumentasi sesuai kenyataan

**Files:** Modify `README.md`, `CHANGELOG.md`.

- [x] README: cara pasang dari sumber, Python 3.9+, jumlah tes yang terukur, catatan 640× dikoreksi dengan hasil ukur ulang `gradient_4096.png`.
- [x] CHANGELOG: bagian `Unreleased` berisi perbaikan di atas, termasuk nasib file lama.
- [x] Commit.

## Selesai kalau

Semua tes lulus di Python 3.9 dan 3.13, wheel terpasang dan bekerja di luar repo, dan peninjau baru tidak menemukan cara membuat hasil salah tanpa pesan.

**Hasil:** 215 tes lulus di Python 3.13; di 3.9 lulus 214 dan satu dilewati. Dua putaran peninjauan mengubah tiga hal dari rencana awal:

- Strategi gradient tidak dipakai untuk file baru, karena byte PNG hasil gambar ulang bergantung pada zlib di komputer penerima.
- File lama tanpa hash tidak boleh menimpa file lain yang isinya berbeda.
- `StreamingCompressor` ikut dibenahi, karena README menjanjikan pengecekan untuk semua file `.air`.

Belum dikerjakan: langkah `ruff` dan batas cakupan tes 80% di CI masih merah (78 catatan ruff, cakupan 69%). Keduanya sudah begitu sebelum tahap ini.
