# AIR2 Patch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** `airone compress BARU --base LAMA` menulis file `.air` yang hanya berisi perubahan, dan `airone decompress X.air --base LAMA` mengembalikan file baru sama persis.

**Architecture:** Patch adalah AIR2 jenis 1. Ia mendaftar bagian file lama yang dipakai sebagai acuan zstd, dan menyalin byte yang tidak berubah langsung dari file lama. Penulis dan pembaca memakai satu modul `base.rs` untuk membaca file lama. Python memilih antara patch dan file utuh.

**Tech Stack:** Rust 2024, PyO3 (abi3, Python 3.9+), zstd 0.13, flate2 (miniz_oxide), rayon; Python 3.9+, click.

**Spec:** `docs/superpowers/specs/2026-12-31-air2-patch-design.md` dan `docs/format/air2.md`

## Global Constraints

- Hasil dibuka selalu sama persis, atau ada kesalahan. Penulis membuka ulang setiap grup dan mencocokkannya sebelum ditulis.
- Isi patch tidak boleh bergantung pada cara AirOne membongkar file lama. Hanya byte mentah dan aliran DEFLATE yang disebut posisinya.
- Batas di desain bagian *Batas keamanan* berlaku untuk penulis dan pembaca.
- Kode Rust milik kita tanpa `unsafe`. Panic pustaka menjadi kesalahan.
- File `.air` jenis 0 dari tahap 1 tetap terbuka; `core/tests/golden` tidak diubah, hanya ditambah.
- Tidak ada pesan yang menyebut `pip install airone-core`. README tidak menyebut AIR2 "universal".
- Prototipe di folder kerja hanya acuan. Kodenya tidak disalin utuh: ia tidak punya batas dan bisa panic.

## Review Focus

- File lama sudah dibuka-simpan ulang oleh penerima (isi sama, byte beda): ditolak dengan pesan yang menyebut ukuran dan SHA-256 yang dibutuhkan.
- Nama versi lama dan baru sama, jadi keluaran bawaan jatuh tepat di file dasar: berhenti dan meminta `-o`; file dasar utuh.
- `--base` berupa folder berisi ribuan file, pipa, atau file yang tidak bisa dibaca: hanya file biasa dengan ukuran cocok yang di-hash, sisanya dilewati.
- File dasar yang berbeda jenis dari file baru, misalnya `.doc` ke `.docx`: tetap sah, atau disimpan utuh.
- File dasar berubah saat sedang dibaca: kesalahan, tidak ada hasil yang ditulis.

Kelimanya punya tes di Task 6.

## Berkas

```
core/src/base.rs           baru: file dasar, segmen, jendela, kerja
core/src/diff.rs           baru: cari byte yang sama, pilih segmen
core/src/pack_patch.rs     baru: alur membuat patch
core/src/unpack_patch.rs   baru: alur membuka patch
core/src/{container,recipe,rebuild,pack,unpack,lib,python}.rs   diubah
core/tests/patch.rs        baru; core/tests/{damaged,memory,golden}.rs, common/ ditambah
core/examples/measure_patch.rs   baru
airone/core/air2.py, airone/api.py, airone/exceptions.py
airone/orchestrator/orchestrator.py
airone/cli/commands/{compress,decompress}.py
tests/test_air2_patch.py, tests/air2_reference.py   baru
scripts/check_core.py, .github/workflows/core.yml
docs/format/air2.md, README.md, CHANGELOG.md
```

---

### Task 1: Bandingkan dengan T-saur (gerbang)

Menjalankan kode orang lain, jadi baru dikerjakan setelah pemilik proyek menyetujuinya. Dibangun dari crates.io di folder kerja, di luar repo.

- [x] Unduh 33 pasang Office dari `docs/research/air2/data/stage2/fresh_sources.tsv`, dengan jeda antarunduhan
- [x] Bangun `tsaur` 1.0.0-rc.1; kemas file lama, lalu `pack --ref` file baru, untuk 33 pasang itu dan dua pasang 3GPP
- [x] Catat ukuran dan apakah file kembali identik di `stage2.md`; commit
- [x] **Berhenti dan lapor ke pemilik** kalau median ukurannya ≤ 110% dari median patch AIR2 (12,0%). Kalau tidak, atau kalau tidak bisa dibangun, catat dan lanjut

### Task 2: Format dan wadah

**Files:** Modify `docs/format/air2.md`, `core/src/{container,recipe,rebuild,pack,unpack,lib}.rs`, `core/tests/{damaged,golden}.rs`, `core/tests/common/`

**Interfaces — Produces:**
```rust
pub enum Kind { File = 0, Patch = 1 }                      // Header.kind
pub enum BlockKind { Lane(u8), Recipe, Footer, Base, PatchGroup, Skippable }
Op::Copy { from: u64, len: u64 }                           // hanya tingkat teratas
pub fn parse(data: &[u8], lane_lens: [usize; LANES], base_len: Option<u64>) -> Result<Vec<Op>>  // None = jenis 0
pub struct PatchGroup { pub segments: Range<usize>, pub group: Group }
impl PatchGroup {
    pub fn read(block: &Block, base_len: u64, window: impl FnOnce(Range<usize>) -> Result<Vec<u8>>) -> Result<Self>;
    pub fn to_block(&self, window: &[u8], level: i32) -> Result<Block>; }
```

`Op::output_len` tetap untuk perintah lain; panjang SALIN dibaca dengan `varint::get`, bukan `get_len`, dan tidak lewat `usage.build` atau `usage.stream`.

- [ ] Tulis bagian patch di `docs/format/air2.md` dari desain, dengan contoh byte untuk satu PNG dan dua aliran bersarang yang induknya berbeda
- [ ] Tes: blok jenis 128 setelah kepala dilewati di jenis 0; 64 KiB + 1 ditolak; blok itu di tempat lain ditolak; jenis 6 ditolak
- [ ] Tes: SALIN di jenis 0, di dalam aliran, dengan panjang 0, sebelum awal, melewati ujung, dan meluap → semuanya `Error::Damaged`; satu SALIN 100 MiB diterima
- [ ] Tes: grup patch dengan dua frame, jendela zstd > 128 MiB, jumlah panjang tidak cocok, atau panjang tersimpan > asli + 128 → ditolak
- [ ] Implementasi; `unpack` menolak jenis 1 dengan `Error::NeedsBase` sampai Task 4; `chainLog` dan `hashLog` diatur menurut panjang jendela yang sebenarnya, supaya `2^max(hashLog+3, chainLog+1)` menutupnya
- [ ] `cargo test --release --locked` lulus, termasuk file acuan lama; commit

### Task 3: Membaca file dasar

**Files:** Create `core/src/base.rs`, `tests/air2_reference.py`; Modify `core/Cargo.toml` (`miniz_oxide` 0.9 langsung, fitur `block-boundary`)

**Interfaces — Produces:**
```rust
pub trait Base { fn len(&self) -> u64; fn read_at(&mut self, buf: &mut [u8], at: u64) -> io::Result<()>; }
pub struct BaseId { pub size: u64, pub sha256: [u8; 32] }
pub struct Step { pub png: bool, pub at: u64, pub len: u64 }
pub struct Segment { pub path: Vec<Step>, pub from: u64, pub len: u64 }
pub fn encode_segments(id: &BaseId, segments: &[Segment]) -> Vec<u8>;
pub fn parse_segments(data: &[u8]) -> Result<(BaseId, Vec<Segment>)>;
pub fn check(base: &mut dyn Base, id: &BaseId) -> Result<()>;   // Error::WrongBase
pub struct Windows<'a>;  // new(base, segments); get(Range<usize>) -> Result<&[u8]>; work() -> u64
```

- [ ] Tes: segmen mentah, DEFLATE, PNG dengan 3 potongan `IDAT`, dan DEFLATE di dalam DEFLATE menghasilkan isi yang benar; jendela yang bergeser sama dengan jendela yang dibuat dari awal
- [ ] Tes: `work()` sama dengan angka yang dihitung tangan menurut desain untuk lanjut, lompat mundur, dan ganti induk
- [ ] Tes kerja tanpa hasil: 10 MB blok kosong dengan 1 segmen; 1 KB blok kosong dengan 65.536 segmen; versi bersarang 3 tingkat → ditolak dalam ≤ 5 detik
- [ ] Tes batas: setiap baris tabel batas dilanggar satu per satu → ditolak
- [ ] Tes: aliran yang habis sebelum segmennya lengkap → ditolak
- [ ] Tes acuan bebas: `air2_reference.py` membuat jendela yang sama hanya dengan `zlib` Python, dan sepakat dengan inti pada aliran sah, kode Huffman tidak lengkap, simbol berlebih, dan jarak terlalu jauh
- [ ] Implementasi; commit

### Task 4: Membuka patch

**Files:** Create `core/src/unpack_patch.rs`, `core/tests/patch.rs`; Modify `core/src/{unpack,rebuild,lib,python}.rs`, `core/tests/{common/,damaged.rs}`

**Interfaces — Produces:**
```rust
pub fn unpack_patch(src: &mut dyn Read, base: &mut dyn Base, out, max_output, progress) -> Result<u64>  // jenis 0: base diabaikan
pub fn base_id(src: &mut dyn Read) -> Result<Option<BaseId>>     // None untuk jenis 0
Error::NeedsBase(BaseId), Error::WrongBase(BaseId); Info.base: Option<BaseId>
```
`unpack` tidak berubah tanda tangannya.

- [ ] Tes dengan patch yang disusun tangan lewat `testing::`: SALIN saja, SALIN + RAW, RAW dengan jendela, DEFLATE dengan jendela, dua grup dengan jendela bergeser, aliran panjang dua bagian, blok jenis 128 di patch
- [ ] Tes: tanpa file dasar → `NeedsBase`; ukuran salah atau satu byte berubah → `WrongBase`; keduanya sebelum satu byte pun ditulis
- [ ] Tes: jumlah dan panjang SALIN di atas batas seluruh patch → ditolak
- [ ] Implementasi; SALIN mengalir per 1 MiB; commit

### Task 5: Membuat patch

**Files:** Create `core/src/{diff,pack_patch}.rs`, `core/examples/measure_patch.rs`; Test `core/tests/patch_write.rs`

**Interfaces — Produces:**
```rust
pub fn pack_patch(base: &[u8], new: &[u8], out: &mut dyn Write, mode: Mode,
                  progress: &mut dyn FnMut(u64) -> Result<()>) -> Result<Option<Summary>>
// None: batas terlampaui, simpan utuh. Tidak ada yang ditulis ke `out`.
```
Ikuti *Cara memilih acuan* di desain dan `docs/research/air2/patch-prototype/det.rs`.

- [x] Tes bolak-balik: identik, file baru kosong, 1 byte, tidak berhubungan, terpotong, isi ditambah di depan/tengah/belakang; ZIP, DOCX di dalam ZIP, PDF, PNG, JPEG, GZIP 40 MiB
- [x] Tes ukuran: file identik → patch ≤ 250 byte. DOCX sintetis dengan satu kalimat berubah → ≤ 5% dari file
- [x] Tes cacat prototipe: file dasar ZIP `stored`, file baru `deflated` dengan isi acak 1 MiB yang sama → patch ≤ 10% dari file baru; begitu pula arah sebaliknya
- [x] Tes: GZIP yang butuh kerja melebihi batas → segmen mundur dibuang, patch tetap jadi dan terbuka
- [x] Tes: isi terbongkar > 2 GiB → `None`, tanpa memuat semuanya; hasil sama persis dengan 1 dan 4 thread
- [x] Implementasi; setiap grup dibuka ulang dan dicocokkan sebelum ditulis; commit
- [x] Ukur 80 pasangan segar, dua pasang 3GPP, dan satu `.tar.gz` ≥ 40 MB. Lulus kalau semua identik dan median Office ≤ 13%. Catat waktu dan memori membuat maupun membuka. **Kalau median > 13%, berhenti:** cari sebabnya dengan membandingkan per file ke prototipe, dan lapor ke pemilik kalau tetap tidak tercapai

### Task 6: Python, CLI, dan pilihan patch atau utuh

**Files:** Modify `core/src/python.rs`, `airone/core/air2.py`, `airone/{api,exceptions}.py`, `airone/orchestrator/orchestrator.py`, `airone/cli/commands/{compress,decompress}.py`; Test `tests/test_air2_patch.py`

**Interfaces — Produces:**
```python
airone_core.pack_patch(base, src, out, mode="standard", progress=None) -> int | None
airone_core.unpack(src, out, max_output=None, progress=None, base=None) -> int
airone_core.base_id(src) -> tuple[int, str] | None        # ukuran, SHA-256 heksadesimal
airone_core.BaseError(CoreError)                          # args: pesan, ukuran, SHA-256

air2.compress_patch(base_path, input_path, output_path, mode, progress) -> Optional[CompressionResult]
air2.find_base(path: str, size: int, sha256: str) -> Optional[str]   # file, atau isi langsung sebuah folder
AirOne.compress_file(input_path, output_path, progress=None, base=None)
AirOne.decompress_file(input_path, output_path, progress=None, base=None)
airone.exceptions.BaseFileError(DecompressionError)       # .size, .sha256
airone.exceptions.StoredWholeWarning(AirOneWarning)
```
`strategy_name` = `air2_patch_standard` atau `air2_patch_small`; `metadata` memuat `base_path` dan `base_size` untuk baris `Needs`. Orkestrator menerapkan *Aturan memilih*: patch dan file utuh dibuat di file sementara, lalu yang terpilih dipindahkan.

- [ ] Tes: bolak-balik lewat API dan CLI, `--base` file dan folder saat membuka (tidak masuk ke subfolder); folder saat membuat ditolak; keluaran CLI sama dengan desain
- [ ] Tes aturan memilih: patch ≤ 20% langsung dipakai; dua teks besar yang tidak berhubungan disimpan utuh dan terbuka tanpa `--base`; file dasar kosong; file 512 MiB + 1 dengan batas yang dikecilkan lewat tes
- [ ] Tes: tanpa `--base`, dan dengan file dasar yang salah → pesan memuat ukuran dan SHA-256; file tujuan yang sudah ada tidak berubah
- [ ] Tes: `compress` dengan keluaran = `--base`, juga lewat symlink → ditolak; `decompress` tanpa `-o` yang jatuh di file dasar → ditolak; dengan `-o` eksplisit → berhasil
- [ ] Tes: patch yang mengaku berukuran di atas batas bawaan → ditolak kecuali `--max-output` diberi; tidak pernah terjadi pada pasangan yang diukur
- [ ] Tes *Review Focus* yang belum tercakup di atas
- [ ] Tes: inti tidak terpasang + `--base` → kesalahan `CORE_MISSING`, bukan diam-diam memakai cara lama
- [ ] Implementasi; `pytest` lulus di Python 3.9 dan 3.13; ruff dan mypy bersih; commit

### Task 7: Putuskan perintah 6 (selisih kecil)

- [ ] Buat di cabang kerja lokal: `Op::Add { lane, from, len }`, keluaran = byte jalur + byte jendela mulai `from`, modulo 256; `from` = selisih zigzag dari akhir ADD sebelumnya di grup; boleh bersarang
- [ ] Ukur di dalam patch jadi: lima dokumen > 3 MB dan lima XLSX dari `pairs.tsv` yang **bukan** kelima file di laporan, lalu 80 pasangan segar
- [ ] Pakai kalau median penghematan ≥ 10% pada kesepuluh file itu **dan** total pasangan segar tidak lebih besar. Kalau dipakai: tulis di `docs/format/air2.md` dengan batasnya, dan tambah tes bolak-balik serta tes batas. Kalau tidak: buang kodenya dan tulis nomor 6 sebagai dipesan
- [ ] Catat angkanya di `stage2.md`; commit

### Task 8: Patch rusak dan jahat, lalu bekukan format

**Files:** Modify `core/tests/{damaged,memory,golden}.rs`

- [ ] Tes: balik setiap bit patch kecil dan potong di setiap posisi → selalu kesalahan
- [ ] Tes: 20.000 mutasi pada blok dasar, bagian depan grup, dan resep dengan sidik jari dibetulkan → tidak ada panic keluar, tidak ada hasil salah yang diterima, tiap kasus ≤ 5 detik
- [ ] Tes: 262.144 SALIN penuh atas file dasar 10 MB ditolak
- [ ] Tes memori membuka: jendela penuh tanpa JPEG ≤ 512 MiB; jendela penuh + induk 64 MiB + JPEG 512 MiB ≤ 1 GiB. Memori membuat, dua file 40 MB, `standard`: ≤ 1,5 GiB
- [ ] Simpan file acuan patch dan file dasarnya di `core/tests/golden/`; commit

### Task 9: File utuh tidak lebih besar dari zstd

**Files:** Modify `airone/orchestrator/orchestrator.py`; Test `tests/test_air2.py`

- [ ] Tes: XLSX sintetis yang lebih kecil dengan zstd biasa → hasil `compress_file` ≤ hasil jalur lama; file > 64 MiB tidak dicoba dua kali
- [ ] Implementasi penjaga: file ≤ 64 MiB dan zstd-3 < 70%
- [ ] Ukur korpus 190 file: semuanya identik, tidak ada yang lebih besar dari sebelumnya; commit

### Task 10: CI, dokumentasi, tinjauan

- [ ] `scripts/check_core.py` ikut membuat dan membuka patch beserta file dasarnya, jadi patch dari satu sistem dibuka di kelima sistem; `core.yml` menjalankan `pytest tests/test_air2.py tests/test_air2_patch.py`
- [ ] README: contoh `--base`, tabel ukuran terukur, kapan patch tidak berguna, catatan privasi dan `--max-output`; CHANGELOG
- [ ] Peninjauan segar atas seluruh cabang; perbaiki; jalankan semua tes; push
- [ ] Lapor ke pemilik. Pull request hanya kalau diminta
