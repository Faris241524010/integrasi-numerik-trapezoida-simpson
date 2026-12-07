# Integrasi Numerik Trapezoida & Simpson 1/3

> **Tugas Besar Mata Kuliah Komputasi Numerik**  
> Pengukuran Luas Area Objek Tak Beraturan Berbasis Citra Digital Menggunakan Kaidah Integrasi Numerik Trapezoida dan Simpson 1/3 (*From Scratch*).

![Status](https://img.shields.io/badge/Status-In%20Progress%20%2F%20Setup-yellow)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![Topic](https://img.shields.io/badge/Topik-10%20Integrasi%20Numerik-green)

---

## 📌 Deskripsi Proyek

Repositori ini berisi implementasi algoritma **Integrasi Numerik** (Kaidah Trapezoida Komposit dan Kaidah Simpson 1/3 Komposit) yang dibangun secara mandiri (*from scratch*) untuk mengukur luas area objek dua dimensi (2D) dengan batas tepi yang tidak beraturan dari input citra digital.

Proyek ini bertujuan untuk:
1. Mengekstrak koordinat batas kontur atas $y_{\text{atas}}(x)$ dan kontur bawah $y_{\text{bawah}}(x)$ dari hasil segmentasi biner objek.
2. Mengimplementasikan fungsi integral tentu $A = \int_a^b (y_{\text{atas}}(x) - y_{\text{bawah}}(x)) \, dx$ menggunakan Kaidah Trapesium dan Simpson 1/3 tanpa fungsi integrasi instan (*black-box*).
3. Membandingkan akurasi, nilai galat relatif/absolut, serta laju konvergensi kedua metode terhadap luas piksel eksak (*ground truth*) dengan memvariasikan jumlah partisi pias ($n$).

---

## 👥 Anggota Kelompok

| No | Nama Lengkap | NIM | Peran / Tugas |
|:--:|:-------------|:----|:--------------|
| 1 | Dimas Artha Harfianto | 241524009 | *[Inisialisasi / Pra-pemrosesan Citra]* |
| 2 | Faris Ichsan Alyawa | 241524010 | *[Algoritma Trapezoida & Simpson]* |
| 3 | Radhitya Maulana Arrafi | 241524025 | *[Visualisasi & Analisis Galat]* |
| 4 | Roufiel Hadi | 241524028 | *[Analisi Metoda]* |
| 5 | Zaidan Zulkaisi Setiaji | 241524031 | *[Ekstraksi data]* |
---

## 🔬 Metode Numerik yang Digunakan

Dengan membagi interval horizontal $[a, b]$ menjadi $n$ pias dengan lebar langkah $\Delta x = \frac{b - a}{n}$ dan tinggi irisan $h(x) = y_{\text{atas}}(x) - y_{\text{bawah}}(x)$:

1. **Kaidah Trapezoida Komposit** — Orde Galat $O(\Delta x^2)$:
   $$A_{\text{Trap}} = \frac{\Delta x}{2} \left[ h(x_0) + 2 \sum_{i=1}^{n-1} h(x_i) + h(x_n) \right]$$

2. **Kaidah Simpson 1/3 Komposit** ($n$ genap) — Orde Galat $O(\Delta x^4)$:
   $$A_{\text{Simp}} = \frac{\Delta x}{3} \left[ h(x_0) + 4 \sum_{i=1, 3, \dots}^{n-1} h(x_i) + 2 \sum_{j=2, 4, \dots}^{n-2} h(x_j) + h(x_n) \right]$$

---

## 🧪 Status Pengembangan & Rencana Kerja

Saat ini repositori masih berada pada tahap **inisialisasi awal**.

- [x] Pembuatan repositori dan dokumentasi awal (`README.md`)
- [ ] Penentuan objek uji utama *(Kandidat: Daun / Danau Citra Satelit / Luka Medis)*
- [ ] Perancangan struktur folder dan arsitektur modular kode
- [ ] Implementasi pra-pemrosesan citra & ekstraksi kontur batas objek
- [ ] Implementasi *from scratch* Kaidah Trapezoida & Simpson 1/3
- [ ] Eksperimen variasi jumlah pias ($n \in \{10, 20, 50, 100, 200, 500\}$) & analisis galat
- [ ] Penyusunan visualisasi pias integrasi dan laporan akhir

---

## 🛠️ Rencana Lingkungan Pengembangan & Pustaka

Sesuai ketentuan tugas besar, algoritma numerik inti ditulis menggunakan logika pemrograman dasar:
- **Bahasa:** Python 3.x
- **Pustaka Diizinkan:**
  - `numpy` (hanya untuk struktur array/matriks dasar)
  - `matplotlib` (untuk visualisasi citra, pias integrasi, dan grafik galat)
  - `opencv-python` / `PIL` (hanya untuk pembacaan I/O citra awal)

---

## 📂 Struktur Direktori *(Akan Diperbarui)*

```text
integrasi-numerik-trapezoida-simpson/
├── README.md
└── ... (Struktur kode dan dataset akan ditambahkan setelah arsitektur ditetapkan)
```

---

## 📄 Lisensi

Proyek ini disusun untuk memenuhi Tugas Besar Mata Kuliah Komputasi Numerik — Politeknik Negeri Bandung (2026).
