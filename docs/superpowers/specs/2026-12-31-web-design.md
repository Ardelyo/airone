# AirOne di browser (Tahap 3)

Disetujui pemilik: "Execute tahap 3, supaya mempermudah, website dll."

## Tujuan

Orang bisa membuka dan membuat file `.air` tanpa memasang apa pun. Penerima tidak perlu
AirOne. Tidak ada file yang dikirim ke server.

## Pendekatan yang dipertimbangkan

| Pendekatan | Untung | Rugi |
|---|---|---|
| **Inti Rust jadi WebAssembly, halaman statis (dipilih)** | Format dan batas keamanannya sama persis dengan aplikasi; tidak ada server | Satu thread, memori browser terbatas |
| Server yang mengolah file | Cepat, tanpa batas memori | File harus diunggah, butuh server dan biaya |
| Tulis ulang pembaca di JavaScript | Kecil | Dua implementasi format yang bisa berbeda |

## Yang dibangun

- `web/core`: pembungkus wasm tipis di atas `airone-core`, tanpa dependensi JavaScript.
- `web/app`: satu kotak untuk menaruh file. File AirOne dibuka, file lain dikecilkan.
  Ada pilihan "kirim hanya perubahannya" dengan versi lama.
- `web/build.py`: menghasilkan `web/dist/site/` (untuk dihosting) dan
  `web/dist/airone.html` (satu file, bisa dibuka langsung dari disk).
- Membuka file lama: AIR2, AIR1 (zstd, Brotli, xz) dan AIRSTREAM. Strategi lain
  diarahkan ke aplikasi.
- Bahasa Indonesia dan Inggris.

## Aturan

- Hasil buka harus identik; file rusak ditolak, tidak menghasilkan unduhan.
- Halaman melarang koneksi keluar lewat Content-Security-Policy.
- Tanpa pustaka, pelacak, atau font dari internet.
- Tidak dipublikasikan ke mana pun tanpa izin pemilik.

## Tidak termasuk

Membuka dari URL sambil diunduh, folder, mode luring lewat service worker.
