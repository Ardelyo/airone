# Desain: kirim revisi dengan AIR2 (tahap 2)

*31 Desember 2026. Status: menunggu persetujuan pemilik proyek. Belum ada kode produk.*
Dasar angka: [riset tahap 2](../../research/air2/stage2.md).

## Tujuan

Pemilik proyek mau AIR2 menjadi format yang bagus untuk mengirim dan membagikan file, dan bertanya apakah bisa universal. Data menjawab: kekuatannya ada di **revisi dokumen**. Kalau penerima sudah punya versi lama, yang dikirim cukup perubahannya, dan hasilnya identik bit demi bit dengan file baru.

Yang dirasakan pengguna:

```
$ airone compress laporan-v2.docx --base laporan-v1.docx
  Output       laporan-v2.docx.air
  Original     1,704,779 bytes
  Compressed   52,838 bytes            (angka dari prototipe)
  Needs        laporan-v1.docx (1,698,562 bytes) to open

$ airone decompress laporan-v2.docx.air --base laporan-v1.docx
  Output       laporan-v2.docx         → persis sama

$ airone decompress laporan-v2.docx.air
  Error: This file holds only the changes to an older version. Give that version
  with --base. It has 1,698,562 bytes and the SHA-256 3f9a…
```

Saat membuka, `--base` boleh berupa folder. AirOne mencari di folder itu file dengan ukuran dan sidik jari yang cocok, jadi penerima tidak perlu ingat nama versi lamanya. Saat membuat, `--base` harus satu file.

**Versi lama tidak boleh hilang tanpa disadari.** Versi lama dan baru sering bernama sama, jadi `laporan.docx.air` bisa terbuka tepat di atas file dasarnya. Kalau itu terjadi, AirOne berhenti dan meminta `-o`. Menimpa file dasar hanya boleh kalau pengguna sendiri yang menyebut alamat itu. Saat membuat, keluaran yang sama dengan `--base` selalu ditolak, karena file itulah yang dibutuhkan untuk membuka patch.

### Berhasil kalau

| Syarat lulus | Target | Prototipe |
|---|---|---|
| File baru kembali identik | 100%, atau ada kesalahan | 144 dari 144 patch |
| Median patch, 33 pasang Office segar, mode `standard` | ≤ 13% dari file baru | 12,0% |
| Patch hanya dipakai kalau jelas lebih kecil | ≤ 80% dari file utuh | belum ada aturannya |
| Patch rusak atau versi lama yang salah | ditolak; file yang sudah ada tetap utuh | patch rusak membuat prototipe berhenti mendadak |
| Patch yang sengaja dibuat berat | berhenti di batas kerja | 127 byte membuat prototipe bekerja 23 detik |
| Patch buatan satu sistem terbuka di lima sistem | ya | baru Linux x64 |

Dilaporkan, bukan syarat lulus: waktu membuka (prototipe rata-rata 0,065 detik CPU per MB), waktu membuat (0,31 di level 9), dan memori (prototipe: membuka sampai 205 MB, membuat sampai 1,2 GB di level 9).

### Tidak termasuk

- **Banyak file atau folder dalam satu `.air`.** Untuk folder kode sumber, hasilnya tidak lebih baik dari `tar` + zstd. Untuk folder dokumen yang mirip-mirip ada untungnya, jadi bisa dibahas lagi kalau ada yang meminta.
- Halaman web pembuka file (tahap 3). Ini langkah berikutnya, karena menghapus syarat "penerima harus memasang AirOne".
- Protokol sinkronisasi, melanjutkan unduhan, tanda tangan, dan enkripsi. HTTP, TLS, dan alat lain sudah melakukannya.
- Rantai patch di dalam format. Satu patch menunjuk tepat satu file dasar. Pada satu dokumen uji, empat patch beruntun 152 KB, sedangkan satu patch langsung 62 KB.
- File `.doc` dan `.xls` lama. Patch-nya tetap jauh lebih kecil daripada file utuh, tetapi bisa beberapa kali lebih besar daripada bsdiff (192 KB lawan 29 KB pada satu file 6,4 MB). Perintah 6 di bawah bisa menutup sebagian.
- Grup 8 MiB supaya data keluar lebih cepat. Untungnya baru ada kalau file dibuka sambil diunduh, jadi ini pindah ke tahap 3.
- Pengompres yang dipakai crates.io dan sebagian npm, serta koreksi DEFLATE yang lebih kecil. Itu resep versi 2.
- Menyebut AIR2 "format universal". Sampai ada spesifikasi lengkap dan pembuka kedua, sebutannya "format untuk dokumen dan revisinya".

### Yang akan membuat ini gagal walau kodenya jalan

- Penerima tidak punya versi lama yang persis sama, lalu bingung harus apa. Karena itu pesannya harus menyebut versi mana yang dibutuhkan, dan pengirim harus tahu bahwa file ini hanya berisi perubahan.
- Patch yang hanya bisa dibuka oleh versi AirOne yang membuatnya.
- File lama tertimpa hasil yang ternyata salah.

**Aturan berhenti:** kalau pemakaian nyata menunjukkan versi lama tidak ada atau sudah berubah di lebih dari separuh kasus, patch dipakai untuk *menyimpan* riwayat versi saja, bukan untuk mengirim.

## Pendekatan yang dipertimbangkan

| | Untung | Rugi |
|---|---|---|
| **A. Patch kecil di dalam AIR2. Disarankan.** | Kekuatan yang terbukti; memakai inti yang sudah jadi | Hanya berguna kalau penerima punya versi lama |
| B. Wadah distribusi lengkap: banyak file, potongan bersama, tanda tangan | Lebih dekat ke "pengganti ZIP" | Jauh lebih besar, banyak celah keamanan baru, dan T-saur serta Aqueous sudah di sana |
| C. Memakai T-saur atau Aqueous | Tidak perlu memelihara format sendiri | Masih kandidat rilis dan draf; menurut kodenya T-saur menolak kedua dokumen Word uji |

Pilihan A tidak menutup jalan ke B. Kepala file sudah punya tempat untuk jenis baru.

Untuk cara menunjuk file lama ada dua rancangan, dan keduanya sudah dibuat prototipenya. Yang dipilih: patch mendaftar sendiri bagian file lama yang dipakai. Rancangan satunya (membongkar file lama dengan AirOne penerima) gagal begitu versi AirOne berbeda.

## Cara kerja

```
Pengirim: file lama + file baru                 Penerima: file lama + patch
 1. cari byte yang sama          → SALIN         1. cek ukuran dan SHA-256 file lama
 2. bongkar aliran yang berubah  → isi + resep   2. ambil bagian yang didaftar patch
 3. pilih bagian file lama yang mirip → acuan    3. SALIN langsung, sisanya dibangun ulang
 4. kompres isi dengan acuan itu                 4. cek SHA-256 hasil, baru file ditulis
```

### Tambahan pada format

Aturan [format AIR2](../../format/air2.md) tetap berlaku. Belum ada rilis, jadi versi format tetap 1.

**Kepala.** Byte 5 = 1 berarti patch.

**Blok yang boleh dilewati (jenis 128–255).** Langsung setelah kepala, sebelum apa pun, di file maupun patch. Pembaca memeriksa sidik jari blok lalu melewatinya. Byte 1, kompresi, dan panjang asli diabaikan. Semuanya bersama paling banyak 64 KiB, termasuk kepala bloknya. Belum ada isinya; gunanya supaya keterangan seperti nama file bisa ditambahkan nanti tanpa merusak pembaca lama.

**Blok dasar (jenis 4).** Tepat satu di setiap patch, sebelum grup pertama; tidak boleh ada di jenis 0. Byte 1 = 0, kompresi 0 atau 1.

| Tipe | Arti |
|---|---|
| u64 | ukuran file dasar, minimal 1 |
| 32 byte | SHA-256 file dasar |
| varint | jumlah segmen |
| per segmen | varint kedalaman; per tingkat: selisih posisi (zigzag), lalu `panjang × 2 + PNG`; kemudian posisi awal dan panjang (minimal 1) di dalam isi itu |

- Kedalaman 0 = potongan byte mentah; posisi awalnya selisih zigzag dari akhir segmen mentah sebelumnya. Kedalaman 1–4 = isi aliran DEFLATE, atau aliran di dalam aliran; posisi awalnya varint biasa.
- Selisih posisi dihitung dari akhir aliran sebelumnya **di tingkat yang sama di seluruh daftar**. Nilainya mulai dari 0 dan tidak kembali ke 0 ketika induknya berganti.
- Aliran biasa: panjangnya tanpa kepala zlib dan tanpa Adler-32.
- Aliran PNG: posisinya adalah byte pertama ruas panjang di potongan `IDAT` pertama, dan panjangnya sampai CRC potongan terakhir. Semua potongan di situ harus berjenis `IDAT`. Isi yang disambung = 2 byte zlib, aliran DEFLATE, 4 byte Adler-32. CRC dan Adler-32 tidak diperiksa, karena SHA-256 akhir sudah menangkap kesalahan.
- Zigzag: `n ≥ 0 → 2n`, `n < 0 → −2n − 1`. Posisi negatif, melewati ujung, atau meluap = kesalahan.

**Blok grup patch (jenis 5).** Di patch, satu grup adalah tepat satu blok, menggantikan blok jalur dan resep. Byte 1 = 0, kompresi 0 atau 1.

| Tipe | Arti |
|---|---|
| varint | nomor segmen pertama |
| varint | jumlah segmen; 0 = tanpa jendela |
| 8 × varint | panjang jalur 0–7 |
| varint | panjang resep, minimal 1 |
| sisanya | jalur 0–7 lalu resep, disambung; satu frame zstd untuk kompresi 1 |

Bagian depannya tidak dikompres. Ruas "panjang asli" di kepala blok = jumlah semua jalur dan resep, paling banyak 36 MiB. "Panjang tersimpan" mencakup bagian depan, paling banyak panjang asli + 128. Sidik jari blok dihitung seperti biasa.

Jendela = isi segmen yang disebut, disambung. Frame zstd memakainya sebagai awalan mentah (`refPrefix`), bukan kamus terformat, tanpa nomor kamus. Jendela zstd paling besar 128 MiB. Nomor segmen awal dan akhir tidak pernah mundur dari grup ke grup.

Satu frame per grup dipilih karena itulah yang dipakai prototipe. Kalau tiap blok 4 MiB punya frame sendiri, tabel pencarian untuk jendela 64 MiB harus dibuat ulang setiap kali: terukur 52 detik per blok di level 19.

**Perintah 5: SALIN.** Selisih posisi (zigzag, dari akhir SALIN sebelumnya di grup itu, mulai dari 0), lalu panjang (minimal 1). Byte diambil langsung dari file dasar. Hanya di tingkat teratas dan hanya di patch. Panjangnya boleh berapa saja selama ada di dalam file dasar. SALIN **tidak** dihitung ke batas 64 MiB "Built bytes" atau 65.536 aliran, tetapi dihitung ke 262.144 perintah.

**Aliran DEFLATE yang boleh dijadikan acuan.** Penulis hanya memakai aliran yang kode Huffman-nya diterima `inflate` milik zlib: kode lengkap (kecuali satu kode 1 bit atau tabel jarak kosong), paling banyak 286 dan 30 simbol, tanpa jarak sebelum awal, dan berakhir tepat di panjang yang disebut. Pembaca wajib menolak aliran yang habis sebelum segmennya lengkap; selebihnya boleh longgar. Aturan ini perlu karena beberapa pustaka berbeda sikap pada aliran cacat.

### Batas keamanan

Angka di dalam patch diperiksa sebelum bekerja. Kerja membuka DEFLATE dihitung sambil jalan. Batasnya mengikuti file dasar yang **benar-benar ada**, bukan angka yang ditulis pengirim.

| | Batas |
|---|---:|
| Jendela satu grup | 64 MiB |
| Segmen dalam satu patch | 65.536 |
| Kedalaman segmen | 4 |
| Isi semua aliran induk dari satu segmen, bersama | 64 MiB |
| **Kerja** membaca file dasar untuk seluruh patch | 64 × file dasar + 256 MiB (semula 128 ×; dengan 128, file dasar 10 MB buatan khusus butuh 5,4 detik, di atas target 5 detik) |
| Panjang semua SALIN bersama | 16 × file dasar |
| Jumlah SALIN di seluruh patch | file dasar ÷ 16 + 262.144 |
| Isi satu grup, "Built bytes", dan perintah per grup | seperti sekarang |

**Kerja** dihitung dari daftar segmen, menurut urutannya, supaya semua pembaca mendapat angka yang sama:

- 1 per byte segmen mentah;
- 1 per byte isi aliran dari posisi terakhir sampai akhir segmen, termasuk yang dilewati;
- 1.024 per blok DEFLATE yang dimulai dan per potongan `IDAT`.

Aliran dilanjutkan kalau segmen sebelumnya memakai jalan yang sama dan berakhir di atau sebelum posisi awal segmen ini. Kalau tidak, aliran dihitung lagi dari depan. Isi induk dihitung penuh mulai dari tingkat pertama yang berbeda. Segmen mentah tidak memutus aliran, dan segmen yang tidak dipakai jendela mana pun tidak dihitung. Pembaca boleh bekerja lebih sedikit, tetapi memakai angka ini.

Biaya per blok ada karena blok DEFLATE kosong memakan waktu tanpa menghasilkan byte. Tanpa biaya itu, patch sekitar 200 byte bisa membuat pembaca bekerja berhari-hari.

Pada 46 pasang uji, kebutuhan terbesar 17 × file dasar. GZIP besar butuh lebih banyak: 30–57 ×, dan naik bersama ukurannya, karena melompat mundur di satu aliran berarti mengulang dari depan. Kalau batas terlampaui, penulis membuang dulu segmen yang melompat mundur. Baru kalau itu pun gagal, file disimpan utuh.

**Yang tidak dijanjikan.** Batas ini menahan memori dan kerja membaca file dasar. File jahat masih bisa menghasilkan keluaran sangat besar, karena data nol terkompres sangat kecil. Karena itu, untuk patch AirOne menolak secara bawaan ukuran di atas `16 × file dasar + 1.000 × ukuran patch + 64 MiB`, kecuali pengguna memberi `--max-output`.

Hasil ditulis ke file sementara dan baru menggantikan file tujuan setelah SHA-256 cocok, seperti sekarang.

### Aturan memilih

1. Buat patch pada level mode yang dipilih: `standard` = 9, `small` = 19.
2. Buat juga file utuh seperti `compress` tanpa `--base`, tapi berhenti begitu ukurannya melewati patch ÷ 0,8. Untuk patch kecil, ini berhenti hampir seketika.
3. Pakai patch hanya bila ≤ 80% dari file utuh itu. Rancangan awal langsung memakai patch yang ≤ 20% dari file baru. Itu salah untuk log, CSV, dan JSON: file utuhnya pun di bawah 20%, jadi patch bisa lebih besar daripada file utuh.
4. Kalau file utuh yang dipakai, AirOne mengatakannya: *"The versions differ too much, so the whole file was stored. It opens without the older version."*

File disimpan utuh juga kalau file dasar kosong, kalau salah satu file di atas 512 MiB, atau kalau isi file lama atau baru setelah dibongkar melewati 2 GiB. Penulis memuat kedua file di memori.

Pada 80 pasangan segar, aturan ini menyimpan 13 file secara utuh.

Jenis file apa pun boleh dipakai, karena SALIN dan potongan mentah bekerja untuk semuanya. Pembongkaran hanya terjadi kalau ada DEFLATE.

### Cara memilih acuan

Mengikuti [prototipe](../../research/air2/patch-prototype) yang menghasilkan angka di atas:

1. Cari byte yang sama antara kedua file mentah dengan sidik bergulir 32 byte. Kecocokan ≥ 128 byte menjadi SALIN.
2. Bongkar hanya aliran file baru yang tidak seluruhnya tertutup SALIN. Aliran bersarang yang bentuk terkompresnya sudah ada di file lama tetap terkompres.
3. Potong isi file lama: satu potongan per aliran, atau per 1 MiB kalau isinya di atas 8 MiB. **Byte mentah file lama ikut dipotong dan diindeks** (prototipe tidak melakukannya).
4. Untuk setiap aliran yang berubah, pilih potongan dengan sidik isi yang paling banyak sama, berulang sampai tambahan kecocokannya kecil. Kalau semua potongan yang belum terpakai bersama ≤ 8 MiB, masukkan semuanya.
5. Tambahkan byte mentah di sekitar setiap SALIN, untuk kepala ZIP dan objek PDF yang sedikit berubah.
6. Kelompokkan sampai 28 MiB isi per grup, dan urutkan segmen menurut posisi di file lama.

### Privasi

- Setiap `.air` menyimpan SHA-256 file aslinya, dan patch menambah SHA-256 file dasarnya. Siapa pun yang punya calon filenya bisa memastikan kecocokan. Ini ditulis di dokumentasi: untuk isi rahasia, enkripsi file `.air`-nya.
- AirOne hanya mencari file dasar di tempat yang ditunjuk pengguna. Tidak pernah mencari sendiri, dan tidak pernah memberi tahu pihak lain apakah sebuah file ada.

### Perbaikan untuk file utuh

Beberapa XLSX lebih besar daripada zstd biasa. **Penjaga ukuran:** kalau file paling besar 64 MiB dan zstd-3 mengecilkannya ke bawah 70%, AirOne juga mencoba jalur lama dan menyimpan yang terkecil. Tidak mengubah format.

### Bagian-bagiannya

| Berkas | Tugas |
|---|---|
| `core/src/base.rs` | Baca file dasar: segmen, jendela, batas kerja. Dipakai penulis dan pembaca |
| `core/src/diff.rs` | Cari yang sama dan pilih acuan yang mirip |
| `core/src/pack_patch.rs`, `unpack_patch.rs` | Alur membuat dan membuka patch |
| `container.rs`, `recipe.rs` | Blok dan perintah yang baru |
| `airone/core/air2.py` | Panggil inti, cari file dasar di folder |
| `airone/orchestrator/orchestrator.py` | Pilih patch atau file utuh, penjaga ukuran |
| `airone/cli/commands/` | Opsi `--base` |

## Satu keputusan yang sengaja ditunda sampai ada ukurannya

Metode ala bsdiff ("tambahkan selisih kecil ke byte lama", perintah 6) menghemat 18–43% lagi pada tiga dokumen besar dan 48–49% pada dua file kode. Kelima file itu memang dipilih karena tampak menguntungkan; pada file kecil hasilnya seimbang. Rencana kerja mengukurnya di dalam patch sungguhan **sebelum** format dibekukan. Dipakai kalau median penghematan ≥ 10% pada sepuluh file besar lain dan total pasangan segar tidak memburuk. Kalau tidak, nomor 6 tetap dipesan.

**Hasil: dipakai.** Median penghematan 17% pada sepuluh file itu, dan total pasangan segar turun 5% tanpa satu pun patch yang membesar.

## Pengujian

- Pustaka DEFLATE kita dan `zlib` Python harus sepakat pada kumpulan aliran sah dan cacat.
- Bolak-balik: semua kombinasi jenis file, file identik, file kosong, file dasar yang tidak berhubungan, dan file dasar dari aplikasi lain.
- Dua cacat yang ditemukan: gambar tanpa kompresi yang di versi baru dikompres, dan ZIP `stored` yang dikemas ulang.
- Acuan dicocokkan dengan program Python/zlib terpisah, supaya definisinya tidak bergantung pada kode Rust kita.
- Setiap batas dilanggar satu per satu dengan sidik jari yang dibetulkan; 20.000 mutasi acak pada patch.
- File acuan `.air` patch di `core/tests/golden/`, dibuka di kelima sistem oleh CI.
- Pengukuran ulang pada korpus yang sama, dibandingkan dengan tabel di atas.

## Setelah tahap ini

1. **Tahap 3: halaman web** yang membuka `.air` di browser, sambil diunduh. Percobaan di Node dengan salinan inti yang diubah sedikit: empat file kembali identik, modulnya 163 KB setelah dikompres.
2. **Spesifikasi resep dalam bentuk teks,** supaya orang lain bisa menulis pembuka sendiri. Tanpa ini, kata "universal" tidak jujur.
3. Resep DEFLATE versi 2: koreksi lebih kecil untuk Word, dan dukungan pengompres crates.io dan npm.

## Diserahkan ke pembangun

Struktur data pencari kesamaan, susunan tes, dan kalimat pesan selain yang ditulis di atas.
