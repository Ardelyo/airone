# Riset tahap 2: kirim revisi, dan apakah AIR2 bisa jadi format universal

*31 Desember 2026. Lanjutan dari [laporan riset AIR2](README.md).*

## Jawaban singkat

1. **Kirim revisi: ya.** Pada 33 pasang file Office buatan orang lain yang tidak dipakai saat merancang, patch-nya bermedian **12%** dari ukuran file. Mengirim ulang seluruh file dengan AIR2 butuh 73%, dan patch biasa tanpa membongkar isi butuh 65%. Semuanya kembali identik.
2. **Format universal: belum, dan sebagian tidak bergantung pada kode.** Dari delapan syarat yang kami susun, tidak satu pun terpenuhi penuh hari ini.
3. **Lebih cepat untuk semua transfer: tidak.** Untuk sekali kirim, AIR2 penuh hanya lebih cepat di bawah kira-kira 5 Mbps. Ini hitungan dari kecepatan terukur; uji jaringannya baru sebagian.
4. **Dua koreksi atas laporan pertama.** Format terbuka yang menggabungkan semua ini ternyata sudah ada dua yang sangat dekat: T-saur dan Aqueous. Batas kecepatan yang dulu ditulis (±12 dan ±66 Mbps) juga terlalu tinggi; sekarang ±5 dan ±25 Mbps.

Posisi yang didukung data: **AIR2 mengirim dokumen dan revisinya dengan hasil sama persis.** Bukan pengganti ZIP untuk segala hal.

## Cara mengujinya

- **Korpus:** 158 pasang versi berurutan yang asli (454 MB): Word, Excel, PowerPoint, ODT, PDF, wheel, jar, APK, npm, crate, dan deb. Sumbernya badan standar, kantor statistik, arXiv, dan registri paket.
- **Pasangan segar:** 80 pasang lain yang dipilih pemeriksa dengan aturan tetap: 47 revisi dari Zenodo (diunggah peneliti) dan 33 paket.
- **File tunggal:** 52 file berbagai jenis, dari video sampai SQLite.
- **Patch:** angka di tabel "patch jadi" berasal dari file patch sungguhan yang dibuka di proses terpisah lalu dibandingkan. Prototipenya belum menjadi bagian AirOne.
- **Pembanding patch biasa** = yang terkecil dari zstd, bsdiff, dan HDiffPatch.

**Bukan sampel acak pekerjaan kantor.** Sebanyak 45 dari 158 pasang korpus berasal dari satu penerbit (3GPP), dan semua pasangan Office segar dari satu gudang data (Zenodo).

Setelah pengukuran, dua pemeriksa terpisah mencoba membantah hasilnya. Koreksi mereka sudah masuk di sini.

## Kirim revisi

Median ukuran yang dikirim, dibanding file barunya (pasangan segar, patch jadi, zstd level 9):

| Jenis | Pasang | Seluruh file, AIR2 | Patch biasa | **Patch AIR2** | Rentang patch AIR2 |
|---|---:|---:|---:|---:|---:|
| Word dan ODT | 13 | 73% | 65% | **14%** | 0,4–68% |
| Excel | 12 | 72% | 74% | **14%** | 0,8–68% |
| PowerPoint | 8 | 81% | 5,6% | **2,3%** | 0,1–22% |
| PDF | 10 | 75% | 40% | **17%** | 0,6–50% |
| ZIP | 4 | 89% | 0,4% | **0,2%** | 0,1–0,7% |
| Wheel dan sdist Python | 12 | 84% | 87% | **3,2%** | 0,3–98% |
| npm | 12 | 93% | 93% | **5,4%** | 0,3–97% |
| NuGet | 3 | 74% | 91% | 51% | 1,4–90% |
| Crate Rust | 6 | 100% | 94% | 94% | 87–100% |

**Dalam ukuran nyata, hematnya sering kecil.** File Office segar itu bermedian 70 KB. Patch menghemat median 42 KB dibanding file AIR2 utuh dan 18 KB dibanding patch biasa. Manfaatnya terasa untuk file besar, kuota seluler, banyak penerima, atau menyimpan banyak versi.

Di 158 pasang korpus, median Word 3GPP turun dari 45% (patch biasa) ke 7%, dan Excel dari 86% ke 16%. Angka korpus itu belum termasuk pembungkus file.

**Kalau versi lamanya jauh lebih tua,** untungnya mengecil tapi tetap ada. Empat dokumen Word 3GPP: 6% pada jarak satu versi, 26% pada jarak sepuluh versi. Patch biasa: 45% dan 69%.

**Kalau aplikasinya berganti,** misalnya dari Word ke LibreOffice, patch naik ke 53–63% dari file di mode `standard` dan 39–47% di mode `small`. Itu sekitar 0,55–0,65 kali patch biasa.

### Yang tidak terbantu

- Semua crate Rust, sebagian npm, dan beberapa wheel (ruff, pydantic-core): pengompresnya belum bisa ditiru AIR2.
- `.deb`, serta `.doc` dan `.xls` lama: patch biasa sudah sama kecil atau lebih kecil.
- Patch AIR2 lebih besar dari patch biasa di 11 dari 80 pasangan segar, paling banyak 19 KB. Di satu `.doc` lama selisihnya 163 KB (192 KB lawan 29 KB, file 6,4 MB).
- Untuk kebanyakan wheel, jar, dan APK, menebak level zlib saja sudah cukup. Teknik AIR2 baru benar-benar diperlukan untuk file Microsoft Office.

## Cara patch menunjuk file lama

Pengukuran pertama memakai cara termudah: kedua pihak membongkar file lama, lalu hasil bongkarannya dijadikan acuan. **Cara itu tidak aman.** Hasil bongkaran bergantung pada versi AirOne. Begitu aturan pembongkarannya diubah sedikit, semua patch yang diuji gagal dibuka (3 dari 3, lalu 9 dari 9 pada uji ulang).

Yang dipilih: patch menyebut sendiri bagian mana dari **file lama mentah** yang dipakai, yaitu potongan byte dan aliran DEFLATE pada posisi tertentu. Membuka DEFLATE sudah baku, jadi hasilnya sama di versi mana pun. Program Python terpisah menghasilkan acuan yang sama persis pada 65 dari 65 pasang.

| 46 pasang, zstd-19 | Cara pertama | **Cara terpilih** |
|---|---:|---:|
| Total patch | 13,5 MB | **13,0 MB** |
| Waktu CPU membuka | 158 detik | **17,6 detik** |
| Memori puncak | 1.041 MB | **140 MB** |

Sebabnya, bagian yang tidak berubah disalin langsung dari file lama tanpa dibongkar.

Hal yang ditemukan pemeriksa dan masuk ke desain:

- **Cacat prototipe:** kalau file lama menyimpan gambar tanpa kompresi dan versi baru mengompresnya, patch membengkak dari 129 KB ke 4,2 MB. Penulis harus ikut mengindeks byte mentah.
- **Batas yang bisa dibohongi:** batas kerja tidak boleh dihitung dari angka yang ditulis pengirim. Patch 216 byte bisa meminta 2,6 TB keluaran.
- **Kerja tanpa hasil:** blok DEFLATE kosong memakan waktu tanpa menghasilkan byte. Patch 127 byte dengan file dasar 10 MB buatan khusus membuat prototipe bekerja 23 detik, dan bisa diulang 65.536 kali.
- **Cara selisih lain:** pada lima file besar yang sengaja dipilih karena tampak menguntungkan, metode ala bsdiff 18–43% lebih kecil untuk tiga dokumen dan 48–49% untuk dua file kode. Pada 100 pasang yang lebih kecil hasilnya seimbang.

## Waktu kirim

Lewat koneksi TCP yang dibatasi, jeda 20 ms tiap arah, 4 core yang sedang sibuk. Total detik sampai file terbuka.

**File utuh, 10 file (54 MB), sudah dikompres sebelumnya:**

| Kecepatan | Asli | zstd-19 | AIR2 |
|---|---:|---:|---:|
| 20 Mbps | 22,9 | **21,5** | 21,6 |
| 50 Mbps | 9,4 | **8,8** | 11,4 |
| 100 Mbps | 4,9 | **4,6** | 8,3 |
| 1000 Mbps | 0,9 | **0,8** | 6,0 |

**Revisi, 3 pasang yang besar (Word 7,7 MB, wheel 8,2 MB, PDF 2,2 MB), patch sudah jadi:**

| Kecepatan | File asli | Patch biasa | Patch AIR2 |
|---|---:|---:|---:|
| 20 Mbps | 7,4 | 1,5 | **0,8** |
| 50 Mbps | 3,0 | **0,7** | **0,7** |
| 100 Mbps | 1,6 | **0,4** | 0,6 |
| 1000 Mbps | 0,3 | **0,2** | 0,6 |

Jadi patch AIR2 menghemat waktu terutama di bawah 50 Mbps. Di atas itu, yang dihemat dibanding patch biasa hanya kuota. Waktu patch AIR2 diukur dengan prototipe lain yang cara kerjanya mirip, bukan yang terpilih. Membuat patch butuh sekitar 0,3 detik CPU per MB di level 9.

Grup 8 MB, bukan 28 MB, membuat data pertama keluar dalam 0,39 detik, bukan 1,83 detik (20 Mbps), dengan ukuran 1,3% lebih besar. Batas menangnya naik dari sekitar 25 ke 50 Mbps terhadap file asli, dan dari sekitar 20 ke 40–50 Mbps terhadap zstd. Untungnya baru terasa kalau file dibuka sambil diunduh, dan AirOne belum bisa itu.

## Seberapa universal?

| Syarat | Hari ini | Bisa dicapai? |
|---|---|---|
| Spesifikasi cukup untuk menulis pembuka sendiri | Belum. Resep DEFLATE dan JPEG masih didefinisikan oleh kode | Ya, dengan kerja |
| Minimal dua pembuka independen | Tidak | Butuh orang lain |
| Terbuka di Windows, Mac, Linux, dan browser | Desktop ya; browser belum. Salinan inti yang diubah sedikit jalan di Node: 4 file identik, 163 KB setelah dikompres | Ya, tahap 3 |
| 10.000 file asli tanpa salah, tidak membesar >0,1% | Ratusan file, semuanya identik; file kecil membesar ±640 byte | Ya |
| Revisi ≤25% patch biasa | Median 29% di korpus | Sebagian |
| Lebih cepat dari ZIP di 50 Mbps | Tidak, juga kalau disiapkan dulu (hitungan: menang di bawah ±37 Mbps) | Mungkin, dengan grup 8 MB dan file yang disiapkan dulu |
| Uji fuzz terus-menerus, sidik jari wajib | Sidik jari ya, fuzz belum | Ya |
| Tipe file terdaftar, beberapa pengelola dan produk pemakai | Tidak | Butuh orang lain |

Syarat dan ambang ini susunan kami, bukan standar yang diakui.

Semua 52 file tunggal kembali identik. Pada 36 di antaranya, `.air` hanyalah zstd ditambah sekitar 640 byte; sisanya (PDF, Office, ZIP, JPEG) memakai AIR2. Beberapa XLSX justru lebih besar daripada zstd biasa: 62,5% lawan 51,2%.

Akhiran `.air` juga sudah dipakai Adobe AIR ([PRONOM fmt/937](https://pronom.nationalarchives.gov.uk/fmt/937)). AirOne mengenali file dari isinya, jadi ini soal nama, bukan soal format.

## Format yang sudah ada

| | Yang sudah dipunyai | Yang belum |
|---|---|---|
| [T-saur](https://crates.io/crates/tsaur) (1.0.0-rc.1, 2026) | PDF, ZIP, Office, JPEG; banyak file; selisih terhadap arsip lama; tanda tangan | File lama harus berupa arsip `.tsr` (mungkin bisa dibuat penerima sendiri); acuan selisih maksimal 4 MB dan minimal 25% isinya harus cocok |
| [Aqueous](https://lifthrasiir.github.io/aqueous/spec/) (draf, Des 2026) | Spesifikasi terbuka yang mengizinkan patch terhadap isi terbongkar; pembuka ikut di dalam arsip | Menurut manualnya, alatnya baru memakai ulang file yang sama persis |
| [precomp2](https://crates.io/crates/precomp2) (0.4.0) | Bongkar-bangun, dua implementasi, WebAssembly | Patch dan banyak file |

Kami membaca kode dan dokumen ketiganya. T-saur juga kami jalankan; Aqueous dan precomp2 belum.

### Dibandingkan langsung dengan T-saur

T-saur 1.0.0-rc.1 dibangun dari crates.io, lalu file lama dikemas dan file baru dikemas dengan `--ref`. Empat pengaturan dicoba, dan untuk T-saur dipakai yang terkecil per file. Semua 35 file kembali identik.

| Median dari ukuran file baru | Pasang | **AIR2, level 9** | AIR2, level 19 | T-saur terbaik |
|---|---:|---:|---:|---:|
| Semua Office segar | 33 | **12,0%** | 10,5% | 24,6% |
| Word dan ODT | 13 | **14,1%** | 12,9% | 25,4% |
| Excel | 12 | **13,5%** | 11,5% | 43,0% |
| PowerPoint | 8 | 2,3% | 2,2% | **1,3%** |
| 3GPP 22.261, 1,7 MB | 1 | **53 KB** | 45 KB | 298 KB |
| 3GPP 33.501, 7,7 MB | 1 | **93 KB** | 87 KB | 469 KB |

AIR2 lebih kecil di 28 dari 33 pasang. **Jumlah byte ke-33 file justru dimenangkan T-saur,** 1,9 MB lawan 5,7 MB, karena dua file:

- Satu PowerPoint (14988256): 4,2 MB lawan 44 KB. Ini cacat prototipe yang sudah diketahui: byte mentah file lama tidak diindeks. Harus diperbaiki di produk.
- Satu Word berisi gambar EMF besar yang berubah (20689060): 573 KB lawan 387 KB. T-saur mencoba xz dan PPMd di samping zstd. Itu juga sebab dua Excel lain lebih kecil di sana.

Jadi keunggulan AIR2 ada pada dokumen yang benar-benar diedit, dan itu cukup untuk melanjutkan. Tapi satu perubahan di T-saur, yaitu acuan selisih yang lebih besar, bisa menghapusnya. Keduanya masih baru: crate perintah T-saur baru diunduh 12 kali saat dicek.

Untuk situs web yang mengirim versi baru dari alamat yang sama, kamus kompresi HTTP ([RFC 9842](https://www.rfc-editor.org/rfc/rfc9842.html)) lebih cocok. Chrome, Edge, dan Firefox 161 mendukungnya; Safari belum.

**Pelajaran dari pendahulu.** Fedora 40 berhenti memakai Delta RPM: tersedia hanya untuk 25 dari 42 pembaruan pada satu catatan, hematnya rata-rata 8%, dan kegagalan membangun ulang malah membuang kuota. SDCH dicabut dari Chrome karena tidak terstandar dan tidak terurus, walau hematnya nyata. Dropbox menghentikan Lepton setelah laporan celah macet. Kesimpulan kami: risiko terbesarnya bukan rasio kompresi, melainkan versi lama yang tidak ada di penerima, pembuka yang tidak terpasang, dan perawatan jangka panjang.

### Hasil kode jadi

Dua hal berubah dari prototipe di atas:

- **Byte file lama yang masih terkompres ikut dicari.** PowerPoint 14988256 di atas turun dari 4,2 MB ke 20 KB.
- **Perintah ADD** menyimpan selisih kecil terhadap byte lama, seperti bsdiff. Syaratnya ditetapkan sebelum diukur: median hemat ≥ 10% pada sepuluh file besar yang belum pernah dipakai di laporan ini, dan total pasangan segar tidak membesar. Hasilnya median 17% (2–56%). Pada 80 pasangan segar totalnya turun 5%, dari 17,7 ke 16,8 MB, dan tidak satu pun patch membesar. Untuk separuh pasangan tidak ada bedanya.

Terhadap T-saur, pada 33 pasang Office yang sama: lebih kecil di 29 pasang, dan totalnya 1,5 MB lawan 1,9 MB.

| Diukur dengan kode jadi, level 9 | Pasang | Median dari file baru |
|---|---:|---:|
| Word dan ODT | 13 | 14,8% |
| Excel | 12 | 12,7% |
| PowerPoint | 8 | 0,8% |
| PDF | 10 | 16,6% |
| ZIP | 4 | 0,2% |
| Wheel dan sdist Python | 12 | 2,6% |
| npm | 12 | 5,1% |
| NuGet | 3 | 47% |
| Crate Rust | 6 | 94% |

- Dokumen 3GPP di atas menjadi 49 KB (22.261) dan 92 KB (33.501).
- Arsip `opencv-python` 96 MB (`.tar.gz`) menjadi 1,6 MB. Membuatnya butuh 71 detik dan 1,3 GB memori, membukanya 19 detik dan 0,8 GB.
- Memori pada 80 pasangan segar: paling banyak 0,7 GB untuk membuat dan 0,3 GB untuk membuka.
- **File utuh:** kalau zstd biasa mendekati ukuran AIR2, AirOne juga mencoba cara lamanya dan menyimpan yang terkecil. Dari 190 file korpus tahap 1, tidak ada lagi yang lebih besar daripada versi sebelum AIR2 (sebelumnya tujuh, sampai 2%). Mengompres jadi sekitar 15% lebih lama.

### Tinjauan akhir

Empat peninjau baru mencari kesalahan di kode jadi, dan pemeriksa lain mengulang tiap temuan. Yang diperbaiki:

- **Kritis:** mengompres file ke namanya sendiri bisa menyimpan file AIR2-nya sebagai "aslinya". Pada 83 file publik kecil ini terjadi 12 kali. Penyebabnya penjaga ukuran, yang membaca file asal setelah file itu diganti.
- **Penting:** patch bisa lebih besar daripada file utuh untuk log, JSON, dan CSV. Sekarang file utuh selalu ikut dibandingkan, dan berhenti lebih awal kalau sudah kalah.
- **Penting:** deretan nol atau pola berulang yang memanjang membuat pembuatan patch sangat lambat. ZIP 300 KB butuh lebih dari 100 detik, sekarang 0,3 detik.
- **Penting:** folder sementara yang penuh menggagalkan `compress`. Folder itu tidak dipakai lagi.
- **Format:** ukuran jendela zstd, cara menghitung kerja, kedalaman, dan penomoran sekarang tertulis pasti, karena tidak bisa diubah setelah rilis.

Setelah perbaikan, total 80 pasangan segar 16,85 MB. Arsip 96 MB lewat produk butuh 85 detik untuk dibuat (termasuk membandingkan dengan file utuh) dan 18 detik untuk dibuka.

Yang diketahui dan dibiarkan:

- Satu aliran rusak di versi lama bisa membuat patch tidak mungkin, walaupun bagian lain bisa dipakai. File lalu disimpan utuh.
- Begitu juga kalau file baru mengulang versi lama lebih dari 16 kali.
- `--base` berupa folder tidak menyebut file yang cocok ukurannya tapi tidak bisa dibaca.

## Belum diuji

- **Seberapa sering penerima masih punya versi lama yang belum berubah.** Ini angka terpenting, dan hanya pemakaian nyata yang bisa menjawabnya.
- File yang diedit dan disimpan berulang di Word, Excel, atau PowerPoint oleh orang kantoran.
- Aqueous secara langsung.
- Browser sungguhan, ponsel, Windows dan Mac untuk patch, serta internet sungguhan.
- Batas keamanan yang baru dirancang. Yang sudah dicoba hanya serangan terhadap prototipe tanpa batas.

## Data

Di [data/stage2](data/stage2): `finished_patches.tsv` (144 patch jadi), `fresh_sources.tsv` (alamat 80 pasangan segar), `pairs.tsv` (korpus beserta alamat sumber), `distances.tsv` (versi yang lebih tua), `engine_pairs.csv` (46 pasang), `other_files.tsv`, `tsaur.tsv` (perbandingan dengan T-saur), `product_patches.tsv` (kode jadi, tanpa dan dengan ADD), `add_operation.tsv` (sepuluh file besar untuk ADD), `whole_files.tsv` (penjaga ukuran file utuh), dan `transfer_times.txt`.

Kode prototipenya ada di [patch-prototype](patch-prototype).

Catatan `pairs.tsv`: kolom `unw_bytes` memakai cara patch pertama, tanpa pembungkus. Satu baris `.doc` (24.301) tampak hemat hanya karena bsdiff tidak dijalankan pada file mentahnya.
