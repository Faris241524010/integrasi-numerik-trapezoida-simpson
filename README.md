# Integrasi Numerik Trapezoida & Simpson 1/3

> **Tugas Besar Mata Kuliah Komputasi Numerik — Kelompok 3**  
> Penerapan Kaidah Integrasi Numerik Trapezoida dan Simpson 1/3 untuk Pengukuran Luas Area Daun dan Objek Tak Beraturan Berbasis Citra Digital (*From Scratch*).

![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Topic](https://img.shields.io/badge/Topik-10%20Integrasi%20Numerik-green)

---

## 📌 Deskripsi Proyek

Repositori ini berisi implementasi algoritma **Integrasi Numerik** (Kaidah Trapezoida Komposit dan Kaidah Simpson 1/3 Komposit) yang dibangun secara mandiri (*from scratch*) tanpa fungsi integrasi *black-box* untuk mengukur luas area objek dua dimensi (2D) dengan batas tepi tidak beraturan dari input citra digital.

Fitur utama sistem ini meliputi:
1. **Pra-pemrosesan Citra Mandiri (`src/preprocessing.py`)**: Konversi *grayscale* ITU-R BT.601, indeks warna *Excess Green* & *Excess Blue*, *thresholding* Otsu (*from scratch*), filter mayoritas biner, serta pemisahan komponen terhubung (BFS) dan deteksi batang skala referensi otomatis.
2. **Ekstraksi Kontur Batas (`src/contour_extraction.py`)**: Pemetaan batas atas $y_{\text{atas}}(x)$, batas bawah $y_{\text{bawah}}(x)$, tinggi irisan selubung tunggal $h_{\text{env}}(x)$ dan multi-segmen $h_{\text{seg}}(x)$ untuk objek cekung/berpulau, serta konversi satuan $\text{piksel}^2 \to \text{cm}^2$.
3. **Solver Integrasi Numerik *From Scratch* (`src/numerical_integration.py`)**: Implementasi eksplisit Kaidah Trapezoida Komposit ($O(\Delta x^2)$) dan Simpson 1/3 Komposit ($O(\Delta x^4)$, dengan validasi jumlah pias $n$ genap).
4. **Analisis Konvergensi & Validasi (`src/error_analysis.py`)**: Uji validasi analitik kontinu, variasi pias $n \in \{10, 20, 50, 100, 200, 500\}$, estimasi orde konvergensi empiris (regresi log-log), serta pengukuran waktu komputasi.
5. **Visualisasi Publikasi (`src/visualization.py`)**: Pembuatan diagram alir, overlay pias trapesium & parabola Simpson, dan kurva konvergensi log-log.

---

## 👥 Anggota Kelompok & Pembagian Tugas

| No | Nama Lengkap | NIM | Peran / Modul Utama |
|:--:|:-------------|:----|:--------------------|
| 1 | Dimas Artha Harfianto | 241524009 | Inisialisasi & Pra-pemrosesan Citra (`src/preprocessing.py`, `scripts/generate_test_images.py`) |
| 2 | Faris Ichsan Alyawa | 241524010 | Algoritma Trapezoida & Simpson 1/3 (`src/numerical_integration.py`, `tests/test_integration.py`) |
| 3 | Radhitya Maulana Arrafi | 241524025 | Visualisasi Pias & Grafik (`src/visualization.py`, `results/figures/`) |
| 4 | Roufiel Hadi | 241524028 | Analisis Metode, Konvergensi & Orkestrasi (`src/error_analysis.py`, `main.py`, `results/tables/`) |
| 5 | Zaidan Zulkaisi Setiaji | 241524031 | Ekstraksi Data Kontur & Kalibrasi (`src/contour_extraction.py`, `data/README.md`) |

---

## 🔬 Metode Numerik yang Digunakan

Dengan membagi interval horizontal $[a, b]$ menjadi $n$ pias berlebar $\Delta x = \frac{b - a}{n}$ dan tinggi irisan $h(x)$:

1. **Kaidah Trapezoida Komposit** — Orde Galat $O(\Delta x^2)$:
   $$A_{\text{Trap}} = \frac{\Delta x}{2} \left[ h(x_0) + 2 \sum_{i=1}^{n-1} h(x_i) + h(x_n) \right]$$

2. **Kaidah Simpson 1/3 Komposit** ($n$ genap) — Orde Galat $O(\Delta x^4)$:
   $$A_{\text{Simp}} = \frac{\Delta x}{3} \left[ h(x_0) + 4 \sum_{i=1, 3, \dots}^{n-1} h(x_i) + 2 \sum_{j=2, 4, \dots}^{n-2} h(x_j) + h(x_n) \right]$$

3. **Kalibrasi Metrik ($\text{cm}^2$)**:
   $$\text{Luas}_{\text{cm}^2} = A_{\text{piksel}} \times \left( \frac{\text{Panjang Nyata (cm)}}{\text{Panjang Skala (piksel)}} \right)^2$$

---

## 📂 Struktur Direktori

```text
integrasi-numerik-trapezoida-simpson/
├── README.md
├── .gitignore
├── requirements.txt
├── main.py
├── data/
│   ├── README.md
│   ├── 01_daun_sederhana_skala.png
│   ├── 02_daun_bergerigi_asimetris.png
│   └── 03_danau_cekung_nonkonveks.png
├── scripts/
│   └── generate_test_images.py
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── contour_extraction.py
│   ├── numerical_integration.py
│   ├── error_analysis.py
│   └── visualization.py
├── tests/
│   └── test_integration.py
└── results/
    ├── figures/
    └── tables/
```

---

## 🚀 Cara Menjalankan Program

```bash
# 1. Pasang dependensi
pip install -r requirements.txt

# 2. Jalankan seluruh suite eksperimen, CSV hasil, dan 8 grafik visualisasi
python main.py

# 3. Jalankan unit test verifikasi matematis
python -m unittest discover -s tests -v

# 4. Uji citra custom milik sendiri (misal foto daun dengan penggaris)
python main.py --image path/to/foto_daun.jpg --mode excess_green --scale-cm 10.0 --scale-px 500
```

---

## 📊 Ringkasan Hasil Eksperimen Utama

- **Validasi Kurva Analitik Kontinu**: Orde konvergensi empiris Trapezoida = `2.0009` (teoritis `2.00`), Simpson 1/3 = `4.0168` (teoritis `4.00`).
- **Daun Sederhana (`01_daun_sederhana_skala.png`)**: Ground truth `211,771 px^2` (`84.708 cm^2` pada skala `500 px = 10.0 cm`); pada `n = 500`, galat relatif Trapezoida `0.00475%` dan Simpson 1/3 `0.00379%`.
- **Daun Bergerigi Asimetris (`02_daun_bergerigi_asimetris.png`)**: Ground truth `196,790 px^2`; pada `n = 500`, galat relatif Trapezoida `0.00036%` dan Simpson 1/3 `0.00170%`.
- **Danau Cekung Non-Konveks (`03_danau_cekung_nonkonveks.png`)**: Ground truth `146,377 px^2`; pendekatan *multi-segment* pada `n = 200` menghasilkan `146,371.38 px^2` (galat `0.004%`), jauh lebih akurat dibanding selubung tunggal `237,158.27 px^2` (galat `62.022%`).

---

## 📄 Lisensi

Proyek ini disusun untuk memenuhi Tugas Besar Mata Kuliah Komputasi Numerik — Program Studi Sarjana Terapan Teknik Informatika, Jurusan Teknik Komputer dan Informatika, Politeknik Negeri Bandung (2026).
