# AIR2 Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `airone compress` mengecilkan PDF, ZIP/Office, GZIP, dan JPEG lewat format AIR2, dan `airone decompress` mengembalikannya sama persis.

**Architecture:** Paket Rust `airone-core` di `core/` membaca sumber dari depan ke belakang, membongkar DEFLATE dan JPEG per grup, membuktikan setiap grup bisa dibangun ulang, lalu menulisnya. Python memilih jalur AIR2 atau v1 dan menangani penulisan file yang aman.

**Tech Stack:** Rust 2024, PyO3 (abi3, Python 3.9+), maturin, zstd, rayon, salinan preflate-rs 0.7.6 dan lepton_jpeg 0.5.9.

**Spec:** `docs/superpowers/specs/2026-12-28-air2-core-design.md` dan `docs/format/air2.md`

## Penyesuaian dari desain

| Desain | Dikerjakan | Alasan |
|---|---|---|
| `cabac` dan `bitcode` ikut disalin | Diganti pengode biner dan susunan parameter sendiri | `cabac` berlisensi LGPL-3.0; format `bitcode` tidak dijanjikan tetap |
| `pack(src, dst)` dari path ke path | `pack(src, out)`, `out` = file Python yang terbuka | Penulisan aman di `airone/core/atomic.py` cukup satu, tidak dibuat dua kali |
| Blok JPEG boleh 32 MB | Semua blok maksimal 4 MB | Satu aturan lebih sedikit |
| Aliran panjang boleh berbagi grup | Selalu sendirian di grupnya | Aturan pembaca lebih sederhana |
| Perintah JPEG tanpa ukuran memori | Mencatat memori koefisien | Pembaca bisa menjatah memori sebelum mulai |

## Global Constraints

- Hasil dibuka selalu sama persis, atau ada kesalahan. Pengecekan grup sebelum ditulis tidak bisa dimatikan.
- Batas di `docs/format/air2.md` berlaku untuk penulis dan pembaca.
- Kode Rust milik kita tanpa `unsafe`, kecuali yang dihasilkan PyO3. Panic di pustaka menjadi kesalahan.
- Python 3.9 ke atas. Tidak ada pesan yang menyebut `pip install airone-core`.
- Kalau inti tidak terpasang: `compress` memakai v1 dan mengatakannya; `decompress` AIR2 gagal dengan pesan yang menunjuk ke halaman rilis repo.
- PNG berdiri sendiri, teks, dan jenis lain tetap lewat v1.

## Review Focus

- File yang berubah saat sedang dibungkus: harus gagal, bukan menghasilkan `.air` yang salah.
- ZIP bersandi, ZIP64, dan ZIP dengan data descriptor: kembali persis.
- PDF atau ZIP terpotong di tengah aliran: kembali persis.
- Ctrl-C di tengah proses: tidak ada file setengah jadi, file lama utuh.
- Bom ZIP: penulis tidak menghabiskan memori.

## Berkas

```
core/Cargo.toml, pyproject.toml, README.md, THIRD_PARTY.md
core/src/lib.rs        batas format, kesalahan, daftar modul
core/src/varint.rs     tulis/baca varint
core/src/container.rs  kepala, blok, penutup
core/src/recipe.rs     perintah resep: tulis, baca, periksa batas
core/src/rebuild.rs    bangun ulang satu grup
core/src/scan.rs       cari aliran di dalam byte
core/src/plan.rs       tentukan isi satu grup, hemat memori
core/src/emit.rs       bagi aliran ke jalur dan susun resepnya
core/src/unwrap.rs     bongkar DEFLATE, PNG, JPEG secara paralel
core/src/jpeg.rs       panggilan ke Lepton dan jatah memorinya
core/src/pack.rs       alur membungkus
core/src/unpack.rs     alur membuka dan info
core/src/python.rs     sambungan PyO3
core/tests/            bolak-balik, kerusakan, musuh, file acuan
core/vendor/           preflate-rs, lepton_jpeg
airone/core/air2.py    satu-satunya tempat Python memanggil airone_core
```

### Task 1: Kerangka dan pustaka salinan

**Produces:** `RecreateStreamProcessor::recompress_limited(&mut self, plain: &[u8], corrections: &[u8], max_output: usize) -> Result<Vec<u8>>`; `cargo test` jalan di `core/`.

- [x] Salin kedua pustaka dalam commit tersendiri tanpa perubahan, supaya perubahannya terlihat di commit berikutnya
- [x] Tes: resep berisi 100.000 blok kosong ditolak; parameter di luar batas ditolak; setiap parameter hasil penaksir kembali sama
- [x] Ganti `cabac` dan `bitcode`, tambah batas, buang `git-version`
- [x] Tes bawaan pustaka tetap lulus; tulis `THIRD_PARTY.md`; commit

### Task 2: Wadah

**Produces:** `pack::pack(src: &mut dyn Read, size: u64, out: &mut dyn Write, mode: Mode, progress: &mut dyn FnMut(u64) -> Result<()>) -> Result<PackSummary>`, `unpack::unpack(src: &mut dyn Read, out: &mut dyn Write, max_output: Option<u64>, progress) -> Result<u64>`, `unpack::info`.

- [x] Tes: 0 byte, 1 byte, 4 MB ± 1, 70 MB kembali persis lewat RAW
- [x] Tes: balik setiap bit file kecil, potong di setiap posisi, tambah byte di belakang → selalu kesalahan
- [x] Tes: ukuran sumber tidak sama dengan yang dijanjikan → kesalahan
- [x] Implementasi, commit

### Task 3: DEFLATE

- [x] Tes bolak-balik: zlib level 0–9, ZIP (data descriptor, bersandi, ZIP64, bersarang 6 lapis), PDF, GZIP beberapa anggota, aliran terpotong
- [x] Tes: isi 70 MB rasio 1.000:1, tanpa kompresi, dan rusak di tengah
- [x] Tes: aliran yang gagal dibangun ulang disimpan apa adanya dan file tetap sah
- [x] Implementasi `scan`, `plan`, `unwrap`, `rebuild`; commit

### Task 4: JPEG dan PNG

- [x] Tes bolak-balik: JPEG dasar, progresif, abu-abu, terpotong, dengan sampah di belakang; PNG satu dan banyak IDAT, CRC salah, Adler salah
- [x] Implementasi, commit

### Task 5: Masukan musuh dan file acuan

- [x] Tes: setiap batas di tabel dilanggar satu per satu dengan hash yang sah → ditolak
- [x] Tes: 20.000 mutasi acak pada resep dan jalur dengan hash dibetulkan → tidak pernah panic keluar, macet, atau melewati batas memori
- [x] Simpan file acuan `.air` kecil di `core/tests/golden/` dan tes bahwa semuanya terbuka; commit

### Task 6: Sambungan Python

**Produces:** `airone_core.pack(src, out, mode, progress)`, `unpack(src, out, max_output, progress)`, `info(src)`, `supports(src)`; `airone.core.air2`; `AirOneConfig.mode`, `AirOneConfig.max_output`; `airone compress --mode`, `airone decompress --max-output`.

- [x] Tes Python: keempat jenis file lewat API dan CLI; tanpa inti ada peringatan dan jalur v1 dipakai; membuka AIR2 tanpa inti gagal dengan pesan jelas; AIR1 dan AIRSTREAM1 tetap terbuka lewat `decompress_file`; kesalahan inti tidak diam-diam pindah ke v1; ruang disk kurang; `max_output`
- [x] Implementasi, GUI, commit

### Task 7: CI dan rilis

- [x] Job `core`: `cargo test` dan wheel di Linux x64/ARM64, Windows x64, macOS ARM64/x64; setiap platform membuka file buatan platform lain
- [x] Workflow rilis: saat pemilik menerbitkan rilis, wheel dan SHA-256 dilampirkan; commit

### Task 8: Ukur dan tinjau

- [x] Skrip ukur korpus; README dan CHANGELOG memakai angka yang terukur
- [x] Peninjauan segar atas seluruh cabang; perbaiki; push

**Catatan:** peninjau menemukan delapan hal, semuanya diperbaiki. Yang terberat: keluaran
debug pustaka preflate-rs ikut tertulis ke stdout, `--max-output` tidak membatasi file AIR1
dan AIRSTREAM1 yang berbohong soal ukurannya, dan file kecil buatan khusus bisa membuat
proses macet.

Empat pemeriksa lain lalu mencoba merusak perbaikan itu. Mereka tidak menemukan file yang
gagal kembali identik, tetapi menemukan celah lain yang juga sudah diperbaiki: berkas tes
yang tidak ikut ter-commit, file 320 byte yang membuat pembaca memakai 11 GB memori, gambar
kosong raksasa di dalam file 545 byte, dan aliran panjang yang justru membesar. Yang
dibiarkan: data dua huruf buatan khusus bisa membuat penulisan 10 MB memakan 90 detik, dan
pembacaan file buatan khusus bisa memakan lima detik per grup.

CI baru belum pernah berjalan di GitHub, jadi Windows dan macOS belum diuji.
