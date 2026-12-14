# FatigueSense (AI-Fatigue)

Aplikasi web purwarupa yang menghitung **estimasi stamina pemain sepak bola (0–100%)
berbasis beban sesi** dari metrik GPS tracker (mis. Catapult), ditampilkan sebagai
*Stamina Board* ala game sebagai bahan diskusi pelatih fisik dan tim medis.

> ⚠️ Estimasi berbasis beban sesi dari data GPS, belum divalidasi terhadap ukuran
> kelelahan. Bukan alat diagnosis medis; keputusan rotasi tetap di tangan pelatih
> dan tim medis.

## Isi folder

| File | Fungsi |
|---|---|
| `app.py` | Aplikasi web (Streamlit), berisi UI saja |
| `fatiguesense.py` | Seluruh logika ML: preprocessing, label, training, ablation, mode pertandingan berikutnya. Bisa juga dijalankan lewat terminal |
| `Buka FatigueSense.bat` | Klik dua kali untuk membuka aplikasi (Windows + Anaconda) |
| `PERUBAHAN.md` | Ringkasan perbaikan dari hasil review + angka hasil untuk laporan |
| `requirements.txt` | Daftar library |
| `.streamlit/config.toml` | Tema (gelap default), font, batas upload, static serving |
| `static/fonts/` | Font Onest (dipaketkan, tidak perlu internet; lisensi OFL) |

## Menjalankan

**Windows tanpa Anaconda:** install Python 3.12 dari python.org (centang *Add python.exe to
PATH*), lalu klik dua kali `Buka FatigueSense (tanpa Anaconda).bat`. Pertama kali, file ini
membuat folder `.venv` dan menginstall library (butuh internet, beberapa menit).

**Windows + Anaconda:** klik dua kali `Buka FatigueSense.bat`.

**Lewat Anaconda Prompt:**
```bash
conda activate fatiguesense
cd /d "D:\college\Season 5\machine learning\Project\Code\fatiguesense_app"
streamlit run app.py
```

Pertama kali di komputer baru: `conda create -n fatiguesense python=3.12 -y`,
`conda activate fatiguesense`, lalu `pip install -r requirements.txt`.

## Alur pemakaian

Navigasi ada di sidebar kiri. Setiap bagian tampil sendiri dan dirancang muat satu layar;
detail dibuka lewat popover atau dialog.

**Persiapan**
1. **Data**: *Data demo* atau upload export tracker (CSV/Excel).
2. **Pemetaan kolom**: preset dipilih otomatis (Catapult atau UNIFESP); cek kolom per kelompok
   (Identitas, Volume & kecepatan, Mekanis & jantung, Kepadatan & ACWR, Label, Kolom lapangan).
3. **Pengaturan model**: algoritma, bobot label sintetis, ambang status, format data.
4. **Training**: pilih sesi yang ingin diprediksi → *Latih model*. Hasil dibagi ke Ringkasan,
   Fitur berpengaruh, Uji ablation, Log.

**Hasil** (tanggal sesi & filter berlaku sama di ketiga bagian pertama)
5. **Stamina board**: panel status + kartu pemain. *Filter* dan *Ekspor* (tabel, CSV, PNG)
   ada di popover kanan atas.
6. **Lapangan**: formasi atau sumbu stamina; *Galeri* formasi dan *Catatan* susunan dibuka
   sebagai popup.
7. **Analisis sesi**: Sebaran sesi, Beban per pemain, Tren & riwayat.
8. **Pertandingan berikutnya**: uji apakah beban memprediksi penurunan performa di
   pertandingan berikutnya (target diukur dari GPS, bukan rumus).

**Lainnya**: **Model tersimpan** (pakai `.joblib` untuk data baru) dan **Panduan**.

## Label

| Sumber | Keterangan |
|---|---|
| Sintetis (default) | Dari Player Load, Heart Rate band 4–5, Distance, Accel/Decel. Hanya untuk cek pipeline |
| RPE Borg CR-10 (0–10) | Stamina = 100 − RPE × 10 |
| Skala wellness 1–5 | Mis. fatigue di SoccerMon/PmSys; arah skala bisa dipilih |
| Skala kuesioner 0–10 | Arah skala bisa dipilih |
| Stamina 0–100% | Dipakai apa adanya |

## Mode terminal (tanpa UI)

```bash
python fatiguesense.py                                   # demo
python fatiguesense.py --data Raw_data.xlsx              # preset dideteksi otomatis
python fatiguesense.py --data Raw_data.xlsx --next-match # + analisis pertandingan berikutnya
```

## Online gratis (Streamlit Community Cloud)

1. Upload folder ini ke repository GitHub (boleh private).
2. Buka https://share.streamlit.io → **Create app** → pilih repo dan file `app.py`.
3. Klik **Deploy**.

> Data yang di-upload diproses di server Streamlit. Untuk data pemain sungguhan,
> jalankan secara lokal dan biarkan opsi *Anonimkan ID pemain* menyala.

## Batasan

- "Stamina" = estimasi beban sesi relatif, kondisi **setelah sesi**, bukan *live*.
- ACWR hanya bermakna jika data berisi semua sesi (latihan + pertandingan).
- Status **Evaluasi** bukan rekomendasi klinis; ambangnya sebaiknya ditentukan
  bersama dokter tim.
