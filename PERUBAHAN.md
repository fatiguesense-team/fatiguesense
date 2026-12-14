# Perubahan FatigueSense (13 Des 2026): revisi tampilan

| # | Permintaan | Yang diubah |
|---|---|---|
| 1 | UI/UX kurang "AI", referensi dashboard crypto wallet | Tema gelap grafit (default) + satu aksen periwinkle; hijau/kuning/merah hanya untuk status. Font Onest dipaketkan di `static/fonts`. Judul raksasa bergaris gradasi, efek kartu terangkat, animasi fade tiap tab, dan bingkai berwarna dihapus. Navigasi pindah ke rel kiri bergaya dashboard |
| 2 | Pemetaan kolom disembunyikan / diberi bagian sendiri | Bagian **Pemetaan kolom** tersendiri, dipecah per kelompok (Identitas, Volume & kecepatan, Mekanis & jantung, Kepadatan & ACWR, Label, Kolom lapangan). Bagian **Data** hanya menampilkan ringkasan |
| 3 | Pengaturan model (sidebar) diberi bagian sendiri | Bagian **Pengaturan model**: Model, Bobot label sintetis, Ambang status, Format data. Sidebar kini hanya navigasi, sumber data aktif, dan mode gelap |
| 4 | Lapangan & Stamina board tidak perlu scroll, pakai popup | Stamina board, Lapangan, dan Analisis sesi jadi bagian terpisah yang berbagi tanggal & filter. Filter, ekspor, catatan formasi, galeri formasi, tabel, dan detail pemain dibuka lewat popover/dialog. Statistik jadi satu panel empat sel; kartu pemain lebih ringkas (6 per baris). Diuji muat dalam layar 1440 × 900 |

Perbaikan bug yang ditemukan saat revisi: penanda pemain di lapangan sebelumnya ikut berwarna
hijau rumput (skala warna rumput dan status tergabung di Vega-Lite); sekarang warna status
tampil benar.

Catatan teknis: pengaturan tiap bagian tetap tersimpan saat pindah bagian (lihat `keep()` di
`app.py`), dan file yang di-upload tidak hilang saat berpindah bagian.

---

# Perubahan FatigueSense (5 Des 2026) — tindak lanjut review

Angka di bawah dihitung dari `Raw_data.xlsx` (UNIFESP: 5.080 pertandingan, 97 pemain,
Jan 2020 – Des 2024) dengan split berbasis waktu (data uji = pertandingan mulai Des 2023).

## Ringkasan per poin review

| # | Poin review | Yang diubah |
|---|---|---|
| 1 | Istilah jujur, status terlalu kuat | Ditampilkan sebagai **"estimasi stamina berbasis beban sesi"**. Status **ROTASI → EVALUASI** ("beban tinggi, perlu dicek pelatih & tim medis"). Ambang tetap bisa diatur; disarankan ditentukan bersama dr. Ridhoi |
| 2 | Tunjukkan label sintetis melingkar | **Uji ablation** otomatis di tab Training (lihat tabel di bawah) |
| 3 | R² bukan hasil utama | Dengan label sintetis, judul hasil berubah menjadi **"Cek pipeline"** + peringatan "bukan hasil utama" |
| 4 | Prediksi ke depan, target bukan rumus | Tab baru **📅 Pertandingan Berikutnya**: target = % selisih jarak/menit (atau HSR/menit) vs rata-rata pribadi; fitur = beban & jadwal sebelumnya, usia, posisi |
| 5 | Label wellness | Tipe label baru: **skala 1–5** dan **skala 0–10**, dengan pilihan arah skala |
| 6 | ACWR menyesatkan untuk data pertandingan saja | ACWR bisa dimatikan; **otomatis mati** untuk preset UNIFESP |
| 7 | Preset UNIFESP, rentang nilai | **Preset UNIFESP** terdeteksi otomatis dari nama kolom. Batas Player Load dinaikkan 2000 → 3000 (baris 2679 tidak lagi dibuang). Sel teks seperti "left" di `Sprints` dihitung dan diubah menjadi kosong |
| 8 | Disclaimer & anonimitas | Disclaimer di sidebar, Stamina Board, dan PNG. Opsi **Anonimkan ID pemain** (P001, P002, …) menyala secara default |

## Hasil uji ablation (label sintetis, Random Forest)

| Skenario | Jumlah fitur | MAE (poin %) | R² |
|---|---|---|---|
| Semua fitur | 15 | 5,3 | 0,90 |
| Tanpa sumber label langsung | 9 | 5,6 | 0,89 |
| Tanpa sumber label + turunan/proksinya | 2 (durasi, kecepatan maks) | 9,3 | 0,66 |

Membuang sumber label langsung hampir tidak menurunkan R², karena informasinya **bocor**
lewat fitur turunan (mis. jarak/menit × durasi = jarak total). R² baru turun setelah
proksi ikut dibuang. Sisa R² 0,66 datang dari durasi main: label sintetis pada dasarnya
mengukur **volume beban**, bukan kelelahan.

## Hasil prediksi pertandingan berikutnya (target: jarak per menit)

2.950 pertandingan dari 71 pemain yang memenuhi syarat (main ≥ 60 menit dan punya ≥ 3
pertandingan penuh sebelumnya); data uji = pertandingan mulai 20 Jan 2024.

| Model | MAE (poin %) | R² | Korelasi Spearman |
|---|---|---|---|
| Naif: sama dengan rata-rata pribadi | 6,03 | −0,02 | – |
| Random Forest (fitur beban & jadwal) | 5,78 | 0,04 | 0,20 |
| Regresi linear Ridge (fitur beban & jadwal) | 5,82 | 0,03 | 0,17 |

Fitur beban & jadwal dari data GPS **hampir tidak bisa** memprediksi penurunan performa
di pertandingan berikutnya (R² ≈ 0,03, hanya ±4% lebih baik dari tebakan naif).

Jika fitur performa masa lalu (rata-rata pribadi, performa pertandingan lalu) disertakan,
R² naik ke ±0,18. Namun kenaikan ini kemungkinan besar efek statistik *regression to the
mean* (pemain yang rata-ratanya tinggi cenderung turun), bukan sinyal kelelahan. Karena itu
opsi ini **mati secara default**.

**Kesimpulan untuk laporan:** data GPS saja belum cukup untuk membaca kelelahan. Langkah
lanjutan adalah menambah label yang diukur terpisah (RPE, wellness, HRV, CMJ). Sistem
sudah siap menerima label tersebut.
