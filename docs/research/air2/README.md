# AIR2: riset format baru untuk AirOne

*28 Desember 2026. Status: riset dan usulan. Belum ada kode produk yang berubah.*

*Diperbarui 31 Desember 2026: hasil kirim revisi dengan file asli ada di [riset tahap 2](stage2.md). Angka 271 byte di bawah adalah simulasi; pada revisi asli, median patch Office 12% dari ukuran file.*

## Jawaban singkat

**Bisa**, dengan janji yang lebih tepat daripada "semua file besar jadi kecil":

> File PDF, ZIP, dan Office mengecil saat dibagikan, lalu kembali **persis sama bit demi bit** saat dibuka. Kalau versi lamanya sudah ada di kedua pihak, yang dikirim cukup bagian yang berubah.

Ada dua hasil utama:

1. **Kirim pertama kali: file menyusut ke sekitar 65–76% ukuran asli.** ZIP dan zstd mentok di 90–92%.
2. **Kirim revisi: jauh lebih kecil lagi.** DOCX 148 KB yang ditambah satu kalimat cukup dikirim sebagai 271 byte. Delta biasa butuh 112.536 byte.

Yang **belum** tercapai: lebih cepat dari ZIP. Membangun ulang file persis masih lebih lambat daripada unzip. Lihat [bagian kecepatan](#soal-lebih-cepat-dari-zip).

### Ukuran, 179 file nyata (165 MB)

| | Total | Median per file |
|---|---:|---:|
| ZIP level 9 | 92,1% | 93,0% |
| zstd-19 | 90,0% | 90,4% |
| xz-9 | 90,0% | 90,7% |
| AirOne v1 (sekarang) | 90,1% | 90,8% |
| **Prototipe, cepat** (zstd-3) | **76,2%** | 76,2% |
| **Prototipe, seimbang** (zstd-19) | **64,9%** | 67,4% |
| **Prototipe, arsip** (xz-9) | **61,6%** | 64,7% |

Angka prototipe belum termasuk ongkos frame 1 MB yang diusulkan di bawah, sekitar +4–5%. Jadi mode seimbang di format final kira-kira **68%**.

## Kenapa ZIP dan AirOne v1 mentok

PDF, DOCX, XLSX, PPTX, PNG, dan JAR isinya **sudah dikompres** dengan DEFLATE, teknologi tahun 1990-an. Hasil DEFLATE terlihat acak, jadi kompresor yang datang belakangan hampir tidak menemukan pola.

AirOne v1 kena masalah yang sama. Pada semua 190 file uji, strategi yang menang selalu `traditional_zstd`. Dua strategi dokumennya tidak pernah terpakai:

- `PDFSemanticCompressor.decompress()` mengembalikan paket msgpack, bukan PDF. Verifikasi lossless menolaknya, lalu orchestrator diam-diam beralih ke zstd (`airone/compressors/semantic/pdf.py`, `airone/orchestrator/orchestrator.py`).
- `OfficeSemanticCompressor` tidak didaftarkan di `_build_default_registry()`. Kalaupun didaftarkan, ia menulis ulang ZIP dengan encoder lain, sehingga hasilnya tidak identik.

Verifikasi itu mencegah PDF rusak, tetapi manfaat semantiknya belum sampai ke pengguna.

**Koreksi, ditemukan setelah laporan pertama:** jalur gradient PNG di v1 bisa menghilangkan file. `results/corpus/gradient_4096.png` dikompres menjadi 687 byte lalu gagal dibuka, karena nama strateginya tidak tercatat. Dengan strategi yang benar pun hasilnya tidak identik: `verify_lossless` menerima selisih piksel sampai 2 tingkat.

## Ide inti: bongkar, simpan resep, bangun lagi

```
kirim:   PDF/ZIP/DOCX ──► bongkar DEFLATE & JPEG ──► isi asli + "resep" kecil ──► kompres ulang ──► .air
terima:  .air ──► isi asli ──► ikuti resep ──► file yang persis sama (dicek SHA-256)
```

Resep mencatat *bagaimana* encoder aslinya mengambil keputusan. `preflate-rs` (Microsoft, Apache-2.0) menebak keputusan itu lalu menyimpan tebakan yang salah saja. Di korpus ini resepnya hanya **1,8%** dari ukuran aliran DEFLATE.

Inilah arti "mengecil saat dikirim, membesar saat dipakai": yang berjalan di jaringan bentuk kecil, dan bentuk besar dibangun kembali di sisi penerima.

### Hasil per jenis file

Ukuran akhir dibanding asli, makin kecil makin baik. Tabel ini memakai semua 190 file, termasuk versi lama dari file yang sama.

| Korpus | File | MB | ZIP-9 | xz-9 | Cepat | Seimbang | Arsip |
|---|---:|---:|---:|---:|---:|---:|---:|
| PDF dari web (Common Crawl) | 60 | 55,5 | 91,8% | 90,5% | 82,2% | **75,1%** | 72,2% |
| PDF arXiv (2 paper, 9 versi) | 9 | 16,8 | 52,9% | 48,6% | 36,6% | **29,0%** | 27,9% |
| DOCX | 25 | 6,3 | 83,7% | 79,4% | 73,1% | **61,0%** | 57,0% |
| XLSX | 25 | 9,2 | 93,1% | 87,0% | 68,0% | **49,3%** | 38,7% |
| PPTX | 25 | 35,8 | 89,9% | 85,7% | 69,7% | **61,3%** | 58,6% |
| ZIP berisi paket Python/Java | 14 | 59,7 | 95,4% | 94,7% | 69,1% | **51,9%** | 49,4% |
| JPEG | 25 | 3,8 | 97,8% | 97,7% | 81,4% | **81,4%** | 81,4% |
| GZIP | 6 | 7,2 | 99,5% | 99,3% | 99,3% | **85,3%** | 78,7% |
| PNG (hanya 1 file) | 1 | 1,0 | 100% | 100% | 100% | 97,6% | 91,0% |

Contoh: PDF "Attention Is All You Need" 2.215.244 → 592.575 byte. Wheel Django 5.0 8.136.382 → 3.473.562 byte.

Hasilnya tidak merata. Di PDF web, file terbaik turun ke 21% dan yang terburuk tetap 99%. Sebanyak 41 dari 60 PDF hemat lebih dari 20%. Kasus lemahnya: PDF terenkripsi, gambar JPEG 2000/JBIG2/CCITT, dan JPEG 4 komponen (CMYK) yang belum ditangani prototipe.

## "Transformer saat sharing": dua arti, dua jawaban

### Arti 1: file berubah bentuk selama perjalanan. Ini yang direkomendasikan.

Kalau **pengirim dan penerima** sama-sama punya versi lama, kirim perbedaannya saja, dihitung dari isi yang sudah dibongkar. Byte yang perlu dikirim dibanding ukuran file:

| Revisi | Ukuran file | Delta file mentah | **Delta isi terbongkar** |
|---|---:|---:|---:|
| DOCX, satu kalimat ditambah* | 148 KB | 76,0% | **0,2%** |
| DOCX bergambar, satu kalimat ditambah* | 1,57 MB | 1,0% | **0,04%** |
| PPTX, satu teks ditambah* | 330 KB | 0,3% | **0,2%** |
| Django 5.0 → 5.0.1 | 8,1 MB | 3,0% | **0,4%** |
| Django 5.0.1 → 5.1 | 8,2 MB | 29,9% | **5,1%** |
| Paper BERT v1 → v2 | 775 KB | 42,4% | **23,4%** |
| Paper Attention v6 → v7 | 2,2 MB | 3,0% | **1,0%** |
| Paper Attention v2 → v3 | 2,2 MB | **0,1%** | 0,2% |

\* Simulasi lewat skrip, kedua versi ditulis encoder yang sama. Belum diuji dengan dokumen yang disimpan dari Microsoft Word. Kalau versi barunya disimpan **aplikasi lain**, delta mentah naik ke 74–99%, sedangkan delta terbongkar 3–34%.

Setiap patch isi terbongkar sudah diterapkan balik dan hasilnya identik. Baris terakhir menunjukkan delta mentah kadang menang, jadi AIR2 sebaiknya menghitung keduanya dan memilih yang terkecil.

Kalau pengirim **tidak** punya versi lama penerima, keduanya bisa saling mencocokkan hash potongan kecil. Cara ini perlu koneksi dua arah dan hematnya lebih sedikit: Django 5.0.1 → 5.1 butuh 16,8%, bukan 5,1%.

Google Play memakai prinsip yang sama untuk update APK. Rata-rata patch membaik dari 47% menjadi 65% lebih kecil daripada APK penuh ([Android Developers, 2016](https://android-developers.googleblog.com/2016/12/saving-data-reducing-the-size-of-app-updates-by-65-percent.html)).

### Arti 2: jaringan saraf Transformer/LLM. Belum layak sebagai inti format.

- LLM 0,5 miliar parameter yang sudah dioptimalkan membuka teks 43,2 KB/s di GPU H100. zstd-19 membuka file yang sama 1.246 MB/s. Hasil LLM memang 2,7× lebih kecil daripada xz ([arXiv 2611.05871](https://arxiv.org/abs/2611.05871)).
- Pada satu pasang MacBook yang diuji, tidak satu pun file dari laptop pertama bisa dibuka di laptop kedua. Versi pustakanya juga berbeda ([arXiv 2612.14170](https://arxiv.org/abs/2612.14170)).
- Penerima harus mengunduh model lebih dulu, sekitar 1 GB untuk model di atas.

Untuk nanti, model mungil berbasis integer untuk gambar layak dipantau. PerLIC-S 8,4% lebih kecil daripada JPEG XL, tetapi kecepatan setaranya hanya di CPU server 8 thread, dan rasio itu butuh GPU saat membungkus ([arXiv 2611.37389](https://arxiv.org/abs/2611.37389)).

## Usulan format: AIR2

Tetap berekstensi `.air`, versi 2. File AIR1 lama tetap bisa dibuka.

```
┌───────────────────────────────────────────────┐
│ Kepala   magic, versi, jenis, batas ukuran    │
├───────────────────────────────────────────────┤
│ Frame    label + hash + resep + data   (±1 MB)│  tiap frame berdiri sendiri:
│ Frame    label + hash + resep + data          │  bisa dibuka paralel dan
│ ...      jalur: teks, XML, font, piksel, JPEG │  selagi diunduh
├───────────────────────────────────────────────┤
│ Penutup  indeks frame, ukuran & SHA-256 asli  │  wajib cocok dengan frame
└───────────────────────────────────────────────┘
```

Sifat yang membedakannya dari ZIP:

1. **Bongkar berlapis.** PNG di dalam DOCX di dalam ZIP ikut dibuka.
2. **Dua cara buka.** *Lihat*: ambil isinya langsung. *Persis*: bangun file asli bit demi bit. Aplikasi bisa menampilkan isi dulu dan membangun file persis di belakang.
3. **Mode patch.** File `.air` bisa berisi perbedaan terhadap file dasar yang disebut hash-nya.
4. **Kamus bersama, opsional.** Dengan kamus 1 MB, bagian XML pada DOCX kecil turun dari 51,6% ke 35,8%, dan XLSX kecil dari 60,7% ke 45,0%. Dokumen uji tidak dipakai melatih, tetapi semuanya dari satu sumber, jadi angka ini mungkin optimistis.
5. **Hampir tidak pernah membesar.** Kalau tidak ada untungnya, isi disimpan apa adanya. Tambahannya hanya kepala, hash, dan indeks.

Isi banyak file dan folder dalam satu `.air`, serta enkripsi, belum dirancang. Tempatnya dipesan di indeks.

**Seberapa baru?** Bongkar-bangun DEFLATE sudah dikerjakan precomp, preflate, PZA, dan `tzip`. Lepton sudah melakukannya untuk JPEG, dan Google Play untuk patch. Jadi penghematan ukurannya bukan penemuan baru. **Koreksi 31 Desember 2026:** laporan ini semula menulis bahwa tidak ada format terbuka yang menggabungkan semuanya. Ternyata ada dua yang sangat dekat, T-saur dan Aqueous. Lihat [riset tahap 2](stage2.md#format-yang-sudah-ada).

### Aturan keamanan yang masuk sejak awal

- **Satu tafsir.** Mode *lihat* dan *persis* membaca dari resep yang sama, supaya satu file tidak bisa menampilkan dua isi berbeda. Pada ZIP, 1.221 dari 1.225 pasangan parser berbeda tafsir minimal di satu hal ([USENIX Security 2025](https://www.usenix.org/system/files/usenixsecurity25-you.pdf)).
- **Batas ekspansi, kedalaman, dan memori; frame tumpang tindih ditolak.** Zip bomb bisa memuaikan 10 MB menjadi 281 TB ([Fifield, WOOT 2019](https://www.usenix.org/system/files/woot19-paper_fifield_0.pdf)).
- **Hash wajib di semua jalur, termasuk data yang disimpan apa adanya.** Pada uji balik satu bit, jalur terkompres prototipe menolak semua kerusakan. Jalur "apa adanya" belum punya hash dan meloloskannya, jadi ini harus diperbaiki di produk. Hash mendeteksi kerusakan, bukan pemalsuan.
- **Dedup hanya antar pihak yang memang berbagi.** Dedup lintas pengguna bisa membocorkan siapa punya file apa ([Harnik dkk., 2010](https://www.pinkas.net/PAPERS/hps.pdf)).
- **Tanda tangan digital PDF tetap sah** karena bytenya identik. Kompresor PDF biasa yang menulis ulang isi file merusaknya.

## Soal "lebih cepat dari ZIP"

Diukur di 4 core pada 190 file, dihitung terhadap ukuran file asli:

| | Membungkus | Membuka persis | Mengambil isi saja |
|---|---:|---:|---:|
| Cepat | 6,8 MB/s | 21,9 MB/s | 390 MB/s |
| Seimbang | 0,76 MB/s | 20,7 MB/s | 378 MB/s |
| Arsip | 0,88 MB/s | 15,6 MB/s | 51 MB/s |
| Inflate modern (zlib-ng) pada file asli | – | – | 368 MB/s |

"Mengambil isi saja" belum termasuk membuka JPEG dan belum diuji di dalam aplikasi pembaca. Per jenis, cara ini lebih cepat dari inflate di PDF web dan XLSX, tetapi 3–4× lebih lambat di DOCX dan PPTX.

**File besar adalah titik lemah.** Satu GZIP 29 MB (isi 116 MB) hanya turun ke 88,7%. Membukanya 4,6 detik, sedangkan `gzip` 0,7 detik, dengan RAM sekitar 520 MB. Penyebabnya, satu aliran panjang diproses di satu core.

Yang bisa lebih cepat adalah **waktu total sampai file diterima**, kalau jaringannya lambat. AIR2 menang di bawah kecepatan ini:

| Situasi | Lawan file asli | Lawan ZIP-9 |
|---|---:|---:|
| Bungkus, kirim, buka berurutan (mode cepat) | ±12 Mbps | ±9 Mbps |
| Sudah dibungkus sebelumnya, hanya waktu pengunduh (mode seimbang) | ±66 Mbps | ±51 Mbps |

**Koreksi 31 Desember 2026:** angka tabel ini terlalu tinggi. Uji tahap 2 dengan inti yang sudah jadi memberi batas ±5 Mbps untuk sekali kirim dan ±25 Mbps untuk file yang disiapkan dulu ([rinciannya](stage2.md#waktu-kirim)).

Ini hitungan dari kecepatan terukur, bukan uji jaringan. Mode patch terutama menghemat **kuota**. Penghematan waktunya terbatas karena penerima harus membongkar file lamanya dulu.

Cara mempercepat:

1. **Pecah aliran panjang menjadi potongan paralel.** Ini syarat untuk file di atas 100 MB.
2. **Mode *token replay***: simpan keputusan encoder langsung, bukan ditebak ulang. Pada 15 APK, median pemulihannya sekitar 3× lebih cepat menurut hitunganku dari data pembuat alat itu. Thread-nya tidak setara ([preflate-rs #83](https://github.com/microsoft/preflate-rs/issues/83)).
3. **Verifikasi sambil membungkus.** Mematikan verifikasi menaikkan kecepatan dari 8,0 ke 10,4 MB/s, jadi ongkosnya nyata. Verifikasinya sendiri tidak boleh dihapus.

## Batas yang tidak bisa ditembus

Tidak ada kompresor lossless yang mengecilkan **semua** file. Jumlah kemungkinan file pendek lebih sedikit daripada file panjang, jadi sebagian pasti tidak kebagian. Video, file terenkripsi, dan data acak akan tetap sebesar semula. Mengompres hasil kompresi berulang-ulang juga tidak menolong.

## Pilihan cara membangun

| | Kelebihan | Kekurangan |
|---|---|---|
| **A. Inti Rust, dipakai dari Python** (rekomendasi) | Hasil seperti di atas. Bisa dicoba dikompilasi ke WebAssembly | Perlu wheel per OS. Format resep `preflate-rs` berubah antar versi, jadi harus dibekukan di spesifikasi. Gagal membungkus 5 dari 20 APK di uji pihak ketiga, sehingga butuh fallback |
| B. Python murni, menebak level zlib | Tanpa dependensi baru | **0%** aliran Office berhasil dibangun ulang. PDF web hanya 32% dari byte, arXiv 60%. Wheel dan JAR 100% |
| C. Pakai alat yang ada (precomp), bangun patch dan mode lihat saja | Kerja paling sedikit | Belum sempat diuji di korpus ini. Kita bergantung pada format milik orang lain |
| D. Codec LLM/Transformer | Teks bisa jauh lebih kecil | Ribuan kali lebih lambat dan rapuh antar perangkat |

**Rekomendasi: A**, dengan urutan:

1. **Inti bongkar-bangun** untuk PDF, ZIP, dan Office. Syarat lulus: identik bit demi bit, resep dibekukan dengan test vector, hash di semua jalur, memori dibatasi, dan dibandingkan langsung dengan precomp.
2. **Mode patch.** Repo sudah punya `DeltaEncoder` (`airone/collection/delta.py`), jadi tinggal diberi isi yang sudah dibongkar. Di sinilah hasil terbesarnya.
3. **Penerima tanpa aplikasi**: halaman web dengan dekoder WebAssembly. File HTML yang membuka dirinya sendiri perlu hati-hati karena mirip teknik malware *HTML smuggling* ([MITRE T1027.006](https://attack.mitre.org/techniques/T1027/006/)).
4. **Kecepatan**: token replay, kamus bersama, codec gambar.

## Cara riset ini dilakukan

- **Literatur**: 5 sudut riset. Tiap temuan diperiksa ulang oleh agen lain yang diminta membantahnya: 46 terkonfirmasi, 29 dikoreksi. Semuanya ada di [`data/literature.json`](data/literature.json).
- **Korpus**: sampel acak dengan seed tetap dari CC-MAIN-2021-31-PDF-UNTRUNCATED dan GovDocs1 ([Digital Corpora](https://digitalcorpora.org/)) serta NapierOne, ditambah wheel PyPI, JAR Maven, dan PDF arXiv. File korpus tidak ikut di repo.
- **Prototipe**: [`spike/`](spike/), kode eksperimen sekali pakai, bukan kode produk.
- **Bukti lossless**: 190/190 file dibungkus dan dibuka oleh dua proses terpisah lalu dibandingkan dengan `cmp` (mode cepat). Dua mode lain dicek di dalam proses benchmark, juga 190/190.
- **Audit**: dua pemeriksa independen menghitung ulang angka dan menyerang desainnya. Draf awal memuat beberapa klaim yang salah, dan sudah diperbaiki di sini. Temuan lengkapnya di [`data/audit.json`](data/audit.json), pengukuran tunggal di [`data/oneoff.md`](data/oneoff.md).
- **Keterbatasan**: satu mesin Linux x86-64. Lintas CPU/OS belum diuji. ZIP biasa buatan pengguna belum ada di korpus. Dokumen Office dari satu dataset. Ukuran file di korpus paling besar 13 MB, ditambah satu uji GZIP 29 MB.

## Temuan sampingan di repo

- Paket tidak bisa dipasang dengan `pip install .`: `build-backend` di `pyproject.toml` menunjuk modul yang tidak ada.
- `psutil` diimpor orchestrator tetapi tidak dideklarasikan di `requirements/`, `pyproject.toml`, maupun `setup.py`. Pada instalasi bersih, `compress` selalu gagal dengan "All strategies failed".
- Setelah `psutil` dipasang, 144 tes lulus dan 4 gagal di `tests/test_lsh_similarity.py`. Penyebabnya `OverflowError` di `airone/collection/lsh.py:81` dengan NumPy 2.5. README utama menyebut semua tes lulus.
