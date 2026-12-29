# Desain: inti AIR2 (tahap 0 dan 1)

*28 Desember 2026. Status: disetujui 28 Desember 2026. Tahap 0 dikerjakan lebih dulu.*
Dasar angka: [laporan riset AIR2](../../research/air2/README.md).

## Tujuan

Pengguna mau file besar jadi kecil saat dibagikan, lalu kembali utuh saat dibuka. Fokus pertama: PDF, ZIP, dan file utama lain. AIR2 membongkar kompresi lama di dalam file itu, mengompres isinya dengan metode modern, dan menyimpan resep untuk membangun ulang file yang **identik bit demi bit**.

Yang dirasakan pengguna:

```
$ airone compress skripsi.pdf
  Output       skripsi.pdf.air
  Original     2,215,244 bytes
  Compressed   620,000 bytes          (angka contoh)
  Strategy     air2 (standard)
  Verified     identical, SHA-256 OK

$ airone decompress skripsi.pdf.air   → skripsi.pdf, persis sama
```

GUI memakai API yang sama, jadi ikut mendapat manfaatnya tanpa tampilan baru.

### Berhasil kalau

Diukur di mesin 4 core pada korpus riset yang sama (179 file tanpa versi ganda). Hasil prototipe ditulis sebagai pembanding.

| Syarat | Target | Prototipe |
|---|---|---|
| File kembali identik | 100% | 100% |
| Ukuran total, mode `standard` | ≤ 75% | belum diukur di 179 file; 72,0% di 90 file |
| Ukuran total, mode `small` | ≤ 69% | 64,9%, tanpa pemotongan blok |
| Membungkus, `standard` | ≥ 5 MB/s | 6,1 MB/s (90 file) |
| Membuka persis | ≥ 20 MB/s | 21–23 MB/s |
| Memori membungkus / membuka, file 1 GB | ≤ 1 GB / ≤ 512 MB | 151 MB pada aliran GZIP 29 MB dengan potongan 8 MB |
| Satu bit rusak di mana pun, di file `.air` baru (AIR1 maupun AIR2) | tidak pernah menghasilkan file salah tanpa pesan | gagal di jalur "apa adanya" |

Ukuran, kesamaan, dan kerusakan adalah syarat lulus. Kecepatan dan memori diukur dan dilaporkan; kalau meleset, dibahas dulu sebelum lanjut.

### Tidak termasuk

- Mode patch untuk kirim revisi (tahap 2), halaman web untuk penerima (tahap 3), mode *lihat*, token replay, dan pemrosesan paralel di dalam satu aliran panjang (tahap 4).
- Banyak file atau folder dalam satu `.air`, enkripsi, kamus bersama.
- Menerbitkan ke PyPI. Itu keputusan pemilik proyek; lihat *Cara inti sampai ke pengguna*.

### Yang akan membuat ini gagal walau kodenya jalan

- File yang tidak bisa dibuka lagi, atau berubah tanpa pemberitahuan.
- Beralih diam-diam ke cara lama, seperti yang terjadi pada kompresor PDF v1.
- File `.air` hari ini tidak bisa dibuka oleh versi AirOne berikutnya.

## Pendekatan yang dipertimbangkan

| | Untung | Rugi |
|---|---|---|
| **A. Inti Rust, dipakai dari Python. Dipilih pengguna.** | Satu-satunya yang terbukti membangun ulang Office | Perlu wheel per OS dan toolchain Rust di CI |
| B. Python murni, menebak level zlib | Sederhana | 0% aliran Office berhasil, PDF web 32% dari byte |
| C. Memakai precomp | Kerja paling sedikit | Belum diuji di korpus ini, formatnya milik orang lain |

Pilihan lain di dokumen ini adalah usulanku kecuali disebut sebaliknya.

## Tahap 0: benahi fondasi v1

Rust tidak bisa ditambahkan di atas paket yang belum bisa dipasang. Semua temuan ini sudah dibuktikan dengan menjalankannya.

| Masalah | Perbaikan |
|---|---|
| **File hilang.** `gradient_4096.png` dikompres menjadi 687 byte, lalu gagal dibuka. `GradientCompressor` tidak mencatat `strategy_name`, jadi `decompress_file` memakai zstd | Orchestrator selalu menulis `strategy_name` ke metadata. File lama dengan metadata `kind` tanpa nama strategi dikenali sebagai gradient |
| **Tidak persis.** `verify_lossless` menerima PNG yang pikselnya beda sampai 2 tingkat. File di atas berbeda 1 tingkat di kanal merah | Bandingkan byte demi byte. Pengecualian PNG dihapus. `tests/test_routing.py` mewajibkan gradient untuk file ini, jadi tes itu ikut diubah |
| **Kerusakan tidak ketahuan.** AIR1 tidak menyimpan hash. Dari 60 kali pembalikan satu bit, PNG menghasilkan file salah tanpa pesan 60 kali, teks 34 kali | Simpan SHA-256 file asli di metadata AIR1 dan cek saat membuka. Hasil ditulis ke file sementara dulu |
| **Paket tidak bisa dipasang.** `build-backend` di `pyproject.toml` menunjuk modul yang tidak ada | Ganti ke `setuptools.build_meta` |
| **Kalaupun terpasang, isinya kurang.** 9 folder tidak punya `__init__.py`, jadi hanya `airone` dan `airone.strategy` yang ikut terpasang | Tambahkan ke-9 file itu. CI memasang wheel di lingkungan bersih di luar repo, lalu mencoba bungkus dan buka |
| `psutil` tidak dideklarasikan, sehingga `compress` selalu gagal | Tambahkan ke dependensi. Daftar dependensi cukup di `pyproject.toml`, tidak lagi ganda di `setup.py` |
| **Python 3.8 dijanjikan, tapi `import airone` sudah gagal di sana**, dan PyO3 terbaru tidak mendukungnya | Minimum menjadi Python 3.9 |
| 4 tes LSH gagal karena `OverflowError` dengan NumPy 2.5 | Hitung hash dalam `uint64` |

**Perubahan saat pengerjaan:** strategi gradient tidak dipakai lagi untuk file baru, hanya untuk membuka file lama. Desain awalnya membolehkannya kalau hasilnya identik. Peninjauan menunjukkan bahwa byte PNG hasil gambar ulang bergantung pada zlib di komputer penerima, sehingga file bisa gagal dibuka di tempat lain. Tahap 1 tidak terpengaruh, karena `preflate-rs` membawa kodenya sendiri.

**Tambahan:** file lama tanpa hash tidak boleh menimpa file yang sudah ada dengan isi berbeda.

**Akibat yang perlu diketahui:** Klaim "640×" untuk gradient di README harus diukur ulang dan dikoreksi. Bukti "perbedaan nol" untuk foto tetap benar; file itu kembali identik saat diuji.

**File AIR1 lama** tetap dibuka. Yang tidak punya hash diberi catatan "tidak bisa diverifikasi". Khusus gradient, catatannya lebih tegas: hasilnya gambar ulang yang mungkin tidak identik dengan aslinya. API memakai `warnings.warn`; CLI dan GUI menampilkannya.

## Tahap 1: inti AIR2

### Bagian-bagiannya

```
airone/ (Python)                       core/ (Rust, paket "airone-core")
  api, CLI, GUI                          detect    kenali jenis file
  orchestrator ── file didukung? ──ya──► scan      cari aliran DEFLATE dan JPEG
       │                                 unwrap    bongkar, buat resep
       └─ tidak ─► strategi v1           container tulis/baca blok AIR2
                                         rebuild   bangun ulang, cek hash
                                         vendor/   preflate-rs, lepton_jpeg
```

- `airone-core` paket terpisah di folder `core/` pada repo yang sama, dibangun dengan maturin dan PyO3.
- Fungsi untuk Python: `supports(path)`, `pack(src, dst, mode, progress)`, `unpack(src, dst, max_output, progress)`, `info(path)`. Semuanya bekerja dari path ke path dan melepas GIL.
- Kesalahan Rust menjadi exception AirOne yang sudah ada: `FormatError`, `CompressionError`, `DecompressionError`.

### File yang ditangani

| Jenis | Cara |
|---|---|
| PDF | Aliran `FlateDecode` (zlib) dan JPEG di dalamnya |
| Keluarga ZIP: ZIP, DOCX, XLSX, PPTX, JAR, WHL, EPUB, ODF | Anggota dengan metode DEFLATE, dan isi yang tersimpan |
| JPEG, GZIP | Langsung |
| PNG di dalam file lain | `IDAT` dibongkar |
| PNG berdiri sendiri, teks, JSON, lainnya | Tetap lewat jalur v1 |

Jenis dikenali dari isi file, bukan ekstensi. Pembongkaran berlapis sampai kedalaman 4, misalnya PNG di dalam DOCX di dalam ZIP.

### Aturan membungkus

1. Baca sumber per **grup** sampai 32 MB isi terbongkar.
   - Aliran yang lebih panjang selalu mulai di grup baru, lalu disambung ke grup berikutnya memakai mode bertahap `preflate-rs`. Pada uji GZIP 29 MB dengan potongan 8 MB, cara ini menambah ukuran 0,5%.
   - Data terkompresi disuapkan dalam potongan terbatas, karena `plain_text_limit` milik `preflate-rs` tidak berlaku untuk blok DEFLATE yang tersimpan tanpa kompresi.
   - Kalau aliran panjang gagal di tengah, sisanya mulai dari byte utuh terakhir disimpan apa adanya. Aliran tanpa tanda "akhir" adalah sah.
2. Aliran dibongkar kalau hasilnya diperkirakan lebih kecil. Aliran kecil diterima lebih longgar karena untung saat digabung dengan yang mirip.
3. Isi dipisah ke jalur menurut jenisnya, dipotong menjadi blok sampai 4 MB, lalu dikompres paralel.
4. **Setiap grup dibuka lagi dan dibandingkan dengan byte sumbernya sebelum ditulis.** Kalau berbeda, aliran yang gagal di grup itu disimpan apa adanya, lalu grup diperiksa lagi. Pengecekan ini tidak bisa dimatikan.
5. Hasil ditulis ke file sementara di folder tujuan, lalu diganti namanya setelah selesai. Kegagalan tidak meninggalkan file setengah jadi dan tidak merusak file yang sudah ada.

Blok 4 MB dipilih, bukan 1 MB seperti usulan di laporan. Ongkos ukurannya 1,6%, bukan 3,9%, dan akses acak belum dibutuhkan di tahap ini.

| Mode | Codec | Ukuran* | Membungkus* |
|---|---|---:|---:|
| `standard` (bawaan) | zstd-9 | 72,0% | 6,1 MB/s |
| `small` | zstd-19 | 66,6% | 0,7 MB/s |

\* Prototipe, 90 file yang sama, tanpa pemotongan blok. zstd-3 tidak dipakai: kecepatannya sama dengan zstd-9 tetapi hasilnya 77,5%.

Mode arsip (xz-9) dari laporan tidak dimasukkan. Tambahan hematnya sekitar 3 poin, sedangkan semua pembaca AIR2 selamanya harus membawa codec kedua. Nomor codec-nya dipesan kalau nanti diperlukan.

### Aturan membuka

- `decompress_file` memilih pembaca dari isi file: `AIR2` ke inti Rust, `AIR1` ke pembaca lama, `AIRSTREAM1` ke `StreamingCompressor`. File AIR1 yang sudah ada tetap bisa dibuka.
- Hash tiap blok dicek **sebelum** blok didekompresi. SHA-256 seluruh file dicek sebelum file hasil diberi nama akhir.
- Hash mendeteksi kerusakan. Ia tidak membuktikan siapa pembuatnya.

### Kalau inti Rust tidak terpasang

- `compress` memakai jalur v1 dan **mengatakannya** dengan jelas.
- `decompress` file AIR2 gagal dengan pesan yang sama jelasnya.
- Kedua pesan menunjuk ke halaman rilis repo ini.
- Kalau inti terpasang tetapi gagal pada suatu file, kesalahannya ditampilkan. Tidak ada peralihan diam-diam.

### Cara inti sampai ke pengguna

Usulanku: wheel dilampirkan ke **GitHub Releases** repo ini, lengkap dengan SHA-256-nya. Pemilik proyek yang menekan tombol rilis. Sebelum ada rilis, pengembang memakai `pip install ./core` dengan Rust terpasang.

Pesan aplikasi dan `pyproject.toml` **tidak boleh** menyebut `pip install airone-core` selama nama itu belum dimiliki proyek. Saat ini `airone` dan `airone-core` masih kosong di PyPI, sehingga siapa pun bisa mendaftarkannya dan kodenya akan terpasang di komputer pengguna.

### Tata letak file

Semua angka little-endian. `varint` = LEB128 tanpa tanda.

```
Kepala, 32 byte
   0  "AIR2"
   4  u8   versi = 1
   5  u8   jenis: 0 = file, 1 = patch (dipesan)
   6  u16  fitur wajib; bit yang tidak dikenal → tolak
   8  u64  ukuran asli
  16  u32  isi terbongkar terbesar per grup
  20  u8   versi resep DEFLATE = 1
  21  u8   versi resep JPEG = 1
  22  u16  nol
  24  u64  XXH64 dari byte 0–23

Grup, berulang: blok jalur, lalu satu blok resep yang menutup grup
  Kepala blok, 24 byte
     0  u8   jenis: 1 = jalur, 2 = resep, 3 = penutup
     1  u8   nomor jalur
     2  u8   codec: 0 = apa adanya, 1 = zstd, 2 = xz (dipesan)
     3  u8   nol
     4  u32  panjang asli
     8  u32  panjang tersimpan
    12  u32  nol
    16  u64  XXH64 dari kepala blok 0–15 + isi tersimpan
  Isi blok

Penutup (blok jenis 3)
   jumlah grup; per grup: posisi di .air, posisi dan panjang di file asli,
   nomor grup mandiri terdekat (untuk grup lanjutan)
   SHA-256 file asli
Ekor, 16 byte
   u64 posisi penutup, "AIR2END\0"
```

Jalur: 0 mentah, 1 teks dan isi halaman PDF, 2 XML, 3 font, 4 piksel, 5 biner lain, 6 JPEG Lepton, 7 koreksi DEFLATE.

Resep adalah daftar perintah berurutan. Tiap perintah mengambil byte dari jalur di grup yang sama:

| Perintah | Arti |
|---|---|
| `RAW jalur, panjang` | Salin apa adanya |
| `DEFLATE jalur, panjang isi, panjang koreksi, panjang keluaran, tanda` | Bangun ulang aliran. Tanda: ada Adler-32 (hanya di akhir), awal/lanjutan/akhir aliran panjang, isinya berlapis |
| `PNG` 2 byte kepala zlib, jumlah dan ukuran tiap `IDAT`, lalu isian seperti `DEFLATE` | Bangun ulang, pecah menjadi chunk, hitung CRC. Jumlah ukuran `IDAT` = 2 + panjang DEFLATE + 4 |
| `JPEG panjang, panjang keluaran` | Kembalikan dari Lepton |

PNG dengan CRC salah, tanpa Adler-32, atau dengan byte tambahan setelahnya disimpan apa adanya.

Untuk isi berlapis, induk mencatat jumlah perintah anak, lalu daftar anaknya langsung mengikuti. Aliran yang melintasi grup tidak dibongkar berlapis. Kode perintah dan urutan bit tanda ditetapkan pembangun dan ditulis di `docs/format/air2.md` sebelum kode ditulis.

Data mengalir dari depan ke belakang, sehingga file bisa dibuka selagi diunduh. Indeks di penutup hanya untuk loncat. Grup lanjutan harus dibuka dari grup mandiri terdekatnya; kalau tidak cocok dengan blok yang dibaca, file ditolak.

### Batas keamanan

Pembaca memeriksa seluruh resep satu grup **sebelum** membangun apa pun. File ditolak kalau:

- jumlah panjang keluaran tidak sama dengan panjang grup, atau total grup tidak sama dengan ukuran asli di kepala;
- satu grup melewati 32 MB isi (semua jalur, termasuk koreksi dan JPEG) atau 64 MB keluaran; satu blok melewati 4 MB, kecuali blok JPEG yang boleh sampai 32 MB; atau kedalaman melewati 4;
- ada grup lanjutan tanpa aliran yang terbuka, blok tumpang tindih, sisa byte yang tidak terpakai, byte cadangan yang tidak nol, atau jenis yang tidak dikenal.

Tiga batas lain:

- **Pustaka ikut dibatasi.** Salinan `preflate-rs` diberi batas jumlah byte keluaran dan jumlah blok. Tanpa itu, resep 17.753 byte dengan isi nol byte menghasilkan 3,75 MB dan memakai 315 MB memori; resepnya sendiri masih bisa dikompres jauh lebih kecil.
- **Memori JPEG** mengikuti jumlah piksel, bukan ukuran file. Batas koefisiennya 192 MB di penulis dan pembaca; JPEG yang lebih besar disimpan apa adanya. Pekerjaan berat berbagi satu jatah memori supaya tidak berjalan bersamaan.
- **Ruang disk** dicek terhadap ukuran asli sebelum mulai. Tidak ada batas ukuran bawaan, supaya file yang bisa dibungkus selalu bisa dibuka, juga lewat GUI. Pemakai di server bisa memberi `--max-output`.

Semua batas ini bagian dari format dan ditulis di `docs/format/air2.md`.

Kode Rust milik kita melarang `unsafe`, kecuali yang dihasilkan PyO3. Panic di pustaka ditangkap dan menjadi exception.

### Menjaga file lama tetap terbuka

`preflate-rs` 0.8 menolak resep buatan 0.7, jadi bergantung pada rilis barunya berisiko mengunci file pengguna. Karena itu:

- Sumber `preflate-rs` 0.7.6 dan `lepton_jpeg` 0.5.9 disalin ke `core/vendor/`, lengkap dengan catatan asalnya. Teks lisensinya diambil dari repo asal, karena paket terbitannya tidak menyertakannya.
- `bitcode` 0.6.9 dan `cabac` 0.15.0 ikut disalin, karena sebagian bentuk resep ditentukan oleh keduanya dan `bitcode` tidak menjanjikan format yang tetap.
- "Versi resep 1" berarti persis kode itu. Pembaruan yang mengubah resep mendapat nomor baru, dan pembaca nomor lama tetap disertakan.
- Repo menyimpan beberapa file `.air` acuan yang kecil. Setiap versi AirOne wajib bisa membukanya.

Dekoder kedua pustaka berhasil dikompilasi ke WebAssembly (710 KB, belum dijalankan), jadi pilihan codec ini tidak menutup jalan ke tahap 3.

## Pengujian

- **Bolak-balik**: file kecil buatan sendiri untuk tiap jenis; berbagai encoder (zlib level 1–9, aliran tanpa kompresi, dan file Office dari LibreOffice); file kosong, 1 byte, terpotong, ZIP bersandi, ZIP64, dan PDF bertanda tangan.
- **Kerusakan**: balik satu bit di setiap bagian file, termasuk jalur "apa adanya". Hasil yang salah tidak boleh lolos.
- **Musuh**: file `.air` dengan panjang palsu, blok tumpang tindih, bom ekspansi, dan jutaan blok DEFLATE kosong. Ditambah fuzzing untuk pembaca.
- **Aliran panjang**: lebih dari 64 MB dengan rasio 1.000:1, tanpa kompresi, dan GZIP yang rusak di tengah.
- **Lintas perangkat**: file yang dibungkus di Linux x64 dibuka di Windows x64 dan macOS ARM64, dan sebaliknya. Ini belum pernah diuji.
- **Kompatibilitas**: file AIR1 lama, termasuk gradient tanpa nama strategi.
- **Korpus riset**: skrip ukur yang dijalankan manual dan mencatat hasilnya. Korpusnya tidak masuk repo atau CI.
- **Precomp**: dibandingkan di korpus yang sama kalau pemilik proyek mengizinkan pembangunannya. Hasilnya informasi, bukan syarat lulus.

CI membangun wheel untuk Windows x64, macOS ARM64 dan x64, serta Linux x64 dan ARM64, dengan abi3 supaya satu wheel melayani semua versi Python yang didukung (3.9 ke atas, tidak termasuk Python tanpa GIL).

## Urutan kerja

1. Tahap 0, sebagai perubahan terpisah. Berguna walau tahap 1 berhenti.
2. Kerangka `core/`, pustaka yang disalin, dan wheel di CI.
3. Spesifikasi format tertulis, penulis dan pembaca wadah, jalur "apa adanya", uji kerusakan.
4. DEFLATE untuk GZIP, ZIP/Office, dan PDF; aliran panjang; isi berlapis.
5. JPEG dan PNG di dalam dokumen.
6. Sambungan ke orchestrator, CLI, dan GUI; ukur di korpus; perbarui README dengan angka yang terukur.

## Diserahkan ke pembangun

Versi PyO3, tata letak modul Rust, cara membaca file (mmap atau bertahap), penjadwalan thread, ambang "layak dibongkar", dan cara mengenali jalur. Ambang dan pengenalan jalur di prototipe (`docs/research/air2/spike/src/main.rs`) boleh dijadikan titik awal, tetapi kode prototipenya tidak dipakai ulang.
