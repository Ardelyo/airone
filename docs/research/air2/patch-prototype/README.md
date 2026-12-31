# Prototipe patch (hanya acuan riset)

Kode yang menghasilkan angka patch di [riset tahap 2](../stage2.md). Disimpan supaya cara memilih acuannya tidak hilang. **Bukan kode produk:** tidak punya batas keamanan dan bisa berhenti mendadak pada patch rusak.

- `det.rs`: membuat dan membuka patch. Fungsi `create` dan `apply`.
- `common.rs`: varint, zstd dengan awalan, dan pembagian aliran panjang.

Kode ini tidak bisa langsung dikompilasi dari sini. Ia memakai salinan `core/` yang semua modul dalamnya dibuka untuk umum.
