# 🍌 Banana Vision v7
### Identifikasi Tingkat Kematangan dan Perhitungan Jumlah Pada Satu Sisir Pisang Berbasis Citra Digital

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)
![PySide6](https://img.shields.io/badge/PySide6-GUI-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📖 Deskripsi

**Banana Vision v7** adalah aplikasi berbasis computer vision yang mampu:
- 🔢 **Menghitung jumlah pisang** dalam satu sisir secara otomatis dan real-time
- 🎨 **Mengklasifikasikan tingkat kematangan** setiap buah pisang
- 📊 **Mengekspor hasil** ke file Excel untuk dokumentasi

Sistem menggunakan metode **Dark Tip Detection** untuk mendeteksi ujung gelap pisang, dikombinasikan dengan **HSV Color Segmentation** untuk klasifikasi kematangan.

---

## 🎯 Klasifikasi Kematangan

| Tingkat | Warna | Keterangan |
|---------|-------|------------|
| 🟢 **Mentah** | Hijau | Pisang belum matang |
| 🟡 **Matang** | Kuning | Pisang siap konsumsi |
| 🟤 **Terlalu Matang** | Coklat/Gelap | Pisang terlalu matang |

---

## ✨ Fitur Utama

- **Real-time Detection** — Deteksi langsung dari kamera
- **Dark Tip Detection** — Mendeteksi pisang via ujung gelap
- **DBSCAN Clustering** — Pengelompokan titik deteksi yang akurat
- **Kalman Filter** — Stabilisasi perhitungan jumlah pisang (anti-flicker)
- **Per-Fruit Classification** — Klasifikasi kematangan per buah via Connected Components
- **GPU/OpenCL Support** — Akselerasi pemrosesan dengan GPU
- **Config Save/Load** — Simpan dan muat parameter tuning ke file JSON
- **Debug Mask Overlay** — Visualisasi mask untuk membantu tuning
- **Export Excel** — Export data hasil deteksi ke file `.xlsx`

---

## 🛠️ Teknologi yang Digunakan

- **Python 3.8+**
- **OpenCV** — Pengolahan citra dan computer vision
- **PySide6** — Antarmuka grafis (GUI)
- **NumPy** — Komputasi numerik
- **scikit-learn** — DBSCAN clustering
- **openpyxl** — Export ke Excel

---

## 🚀 Cara Instalasi

### 1. Clone repository
```bash
git clone https://github.com/didisaputra25/IDENTIFIKASI-TINGKAT-KEMATANGAN-DAN-PERHITUNGAN-JUMLAH-PADA-SATU-SISIR-PISANG-BERBASIS-CITRA-DIGITAL.git
cd IDENTIFIKASI-TINGKAT-KEMATANGAN-DAN-PERHITUNGAN-JUMLAH-PADA-SATU-SISIR-PISANG-BERBASIS-CITRA-DIGITAL
```

### 2. Install dependencies
```bash
pip install PySide6 opencv-python numpy scikit-learn openpyxl
```

### 3. Jalankan program
```bash
python banana_fix.py
```

---

## 📁 Struktur Proyek

```
📦 IDENTIFIKASI-TINGKAT-KEMATANGAN-.../
├── 📄 banana_fix.py        # Program utama
├── 📄 README.md            # Dokumentasi
├── 📄 banana_errors.log    # Log error (otomatis dibuat)
└── 📄 banana_tuning.json   # Config tuning (otomatis dibuat)
```

---

## 👥 Tim Pengembang

| Nama | NIM |
|------|-----|
| Maulana Akbar Faishal | 122400041 |
| Rama Saputra | 122400066 |
| Didi Tri Saputra | 122400048 |

**Mata Kuliah:** Pengolahan Citra Digital  
**Dosen:** Aji Pamungkas Tri Nurcahyo, S.T., M.Sc.  
**Institusi:** Institut Teknologi Sumatera (ITERA)

---

## 📝 Changelog

### v7 (Latest)
- ✅ Anti-Blink: frame terakhir di-cache, tanpa flicker
- ✅ CountKalman: MovingAvg + Q=0.08 R=3.0 → super stabil
- ✅ Per-Fruit CC ROI: klasifikasi per-buah via Connected Components
- ✅ Ripeness Scoring: histogram + median hue + saturation + texture
- ✅ Manual Save/Load Config ke file JSON
- ✅ Debug Mask Overlay: toggle ON/OFF untuk bantu tuning
- ✅ Tracker: min_hits=3 max_age=12 → lebih stabil
