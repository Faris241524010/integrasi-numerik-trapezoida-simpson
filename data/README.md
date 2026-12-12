# Dataset Citra Uji

Folder ini berisi 3 citra uji terstandardisasi (`1200 x 800` piksel, format PNG) yang dihasilkan secara deterministik oleh `scripts/generate_test_images.py`:

1. `01_daun_sederhana_skala.png`
   - **Deskripsi**: Daun tunggal simetris-halus di atas latar kertas terang beserta batang skala referensi horizontal sepanjang `500 px` yang merepresentasikan `10.0 cm` (`1 cm = 50 px`, `1 cm^2 = 2500 px^2`).
   - **Tujuan Uji**: Validasi utama pengukuran luas dalam $\text{px}^2$ dan konversi satuan metrik $\text{cm}^2$, serta komparasi bentuk pias Trapezoida vs Simpson 1/3.

2. `02_daun_bergerigi_asimetris.png`
   - **Deskripsi**: Citra daun dengan tepi bergerigi (*serrated*) dan sumbu tengah melengkung asimetris.
   - **Tujuan Uji**: Menguji ketahanan metode terhadap osilasi kontur frekuensi tinggi pada batas objek.

3. `03_danau_cekung_nonkonveks.png`
   - **Deskripsi**: Citra bergaya satelit objek perairan/danau berbentuk melengkung tidak beraturan (*non-convex*) dengan semenanjung dan teluk daratan.
   - **Tujuan Uji**: Menguji perbandingan pendekatan ekstraksi tinggi multi-segmen vertikal $h_{\text{seg}}(x)$ terhadap selubung luar tunggal $h_{\text{env}}(x) = y_{\text{bawah}} - y_{\text{atas}}$.
