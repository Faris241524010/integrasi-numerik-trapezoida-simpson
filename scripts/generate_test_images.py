"""
Generator Dataset Citra Uji Reproducible (Daun Sederhana + Skala, Daun Bergerigi, Danau Cekung).

Menghasilkan 3 citra PNG beresolusi 1200 x 800 piksel secara deterministik agar seluruh
eksperimen memiliki ground truth piksel dan skala kalibrasi cm^2 yang terverifikasi.
"""

import os
import numpy as np
from PIL import Image


def generate_all_test_images(data_dir: str) -> dict[str, str]:
    """Membuat 3 citra uji di folder data_dir dan mengembalikan path masing-masing."""
    os.makedirs(data_dir, exist_ok=True)
    rng = np.random.default_rng(2026)
    h_img, w_img = 800, 1200

    # Grid koordinat
    yy, xx = np.mgrid[0:h_img, 0:w_img]

    # ------------------------------------------------------------------
    # 1. Citra Daun Sederhana + Batang Skala Referensi 10.0 cm (500 px)
    # ------------------------------------------------------------------
    a1, b1, h0_1 = 150.0, 1050.0, 360.0
    u1 = np.clip((xx - a1) / (b1 - a1), 0.0, 1.0)
    h1 = h0_1 * (
        np.sin(np.pi * u1) + 0.30 * np.sin(2.0 * np.pi * u1) + 0.08 * np.sin(3.0 * np.pi * u1)
    )
    y_mid1 = 335.0 + 18.0 * np.sin(2.0 * np.pi * u1)
    y_top1 = y_mid1 - 0.55 * h1
    y_bot1 = y_mid1 + 0.45 * h1

    leaf1_mask = (xx >= a1) & (xx <= b1) & (yy >= y_top1) & (yy <= y_bot1) & (h1 > 0.5)

    # Latar kertas putih bernuansa natural + noise ringan
    img1 = np.full((h_img, w_img, 3), 246.0, dtype=np.float64)
    img1[:, :, 0] += rng.normal(0.0, 2.0, (h_img, w_img))
    img1[:, :, 1] += rng.normal(0.0, 2.0, (h_img, w_img))
    img1[:, :, 2] += rng.normal(-4.0, 2.0, (h_img, w_img))

    # Tekstur warna daun hijau + tulang daun tengah (midrib)
    dist_mid1 = np.abs(yy - y_mid1)
    vein1 = np.exp(-((dist_mid1 / 3.5) ** 2))
    shade1 = 1.0 - 0.15 * np.clip(dist_mid1 / np.maximum(h1 * 0.5, 1.0), 0.0, 1.0)
    leaf1_r = (48.0 * shade1 + 38.0 * vein1) + rng.normal(0.0, 3.0, (h_img, w_img))
    leaf1_g = (128.0 * shade1 + 36.0 * vein1) + rng.normal(0.0, 3.0, (h_img, w_img))
    leaf1_b = (42.0 * shade1 + 18.0 * vein1) + rng.normal(0.0, 3.0, (h_img, w_img))

    img1[leaf1_mask, 0] = leaf1_r[leaf1_mask]
    img1[leaf1_mask, 1] = leaf1_g[leaf1_mask]
    img1[leaf1_mask, 2] = leaf1_b[leaf1_mask]

    # Batang skala referensi 10.0 cm = tepat 500 piksel (x: 350..849, y: 700..722)
    scale_mask = (xx >= 350) & (xx < 850) & (yy >= 700) & (yy <= 722)
    img1[scale_mask] = [30.0, 35.0, 42.0]

    path1 = os.path.join(data_dir, "01_daun_sederhana_skala.png")
    Image.fromarray(np.clip(img1, 0, 255).astype(np.uint8)).save(path1)

    # ------------------------------------------------------------------
    # 2. Citra Daun Bergerigi & Asimetris
    # ------------------------------------------------------------------
    a2, b2, h0_2 = 160.0, 1040.0, 340.0
    u2 = np.clip((xx - a2) / (b2 - a2), 0.0, 1.0)
    h2_base = h0_2 * (
        np.sin(np.pi * u2) + 0.28 * np.sin(2.0 * np.pi * u2) + 0.10 * np.sin(3.0 * np.pi * u2)
    )
    serration_top = 14.0 * np.sin(26.0 * np.pi * u2) * (np.sin(np.pi * u2) ** 0.8)
    serration_bot = 12.0 * np.sin(24.0 * np.pi * u2 + 0.7) * (np.sin(np.pi * u2) ** 0.8)
    y_mid2 = 395.0 - 24.0 * np.sin(1.5 * np.pi * u2)
    y_top2 = y_mid2 - 0.52 * h2_base + serration_top
    y_bot2 = y_mid2 + 0.48 * h2_base + serration_bot

    leaf2_mask = (xx >= a2) & (xx <= b2) & (yy >= y_top2) & (yy <= y_bot2) & (y_bot2 > y_top2 + 1.0)

    img2 = np.full((h_img, w_img, 3), 244.0, dtype=np.float64)
    img2 += rng.normal(0.0, 2.5, (h_img, w_img, 3))
    dist_mid2 = np.abs(yy - y_mid2)
    vein2 = np.exp(-((dist_mid2 / 3.2) ** 2))
    img2[leaf2_mask, 0] = 62.0 + 35.0 * vein2[leaf2_mask]
    img2[leaf2_mask, 1] = 136.0 + 32.0 * vein2[leaf2_mask]
    img2[leaf2_mask, 2] = 48.0 + 16.0 * vein2[leaf2_mask]

    path2 = os.path.join(data_dir, "02_daun_bergerigi_asimetris.png")
    Image.fromarray(np.clip(img2, 0, 255).astype(np.uint8)).save(path2)

    # ------------------------------------------------------------------
    # 3. Citra Danau Cekung Non-Konveks (Uji Multi-Segmen Vertikal)
    # ------------------------------------------------------------------
    # Bentuk C-shaped / bulan sabit berlekuk sehingga banyak kolom x melewati 2 segmen air
    cx, cy = 600.0, 405.0
    dx_n = (xx - cx) / 400.0
    dy_n = (yy - cy) / 260.0
    r_outer = np.sqrt(dx_n ** 2 + dy_n ** 2)
    theta = np.arctan2(dy_n, dx_n)

    # Bodi utama danau + gelombang tepi alami
    boundary_r = 0.88 + 0.12 * np.cos(3.0 * theta + 0.4) + 0.06 * np.sin(5.0 * theta)
    in_outer = r_outer <= boundary_r

    # Semenanjung / teluk daratan menjorok dari kanan (x > 520, |y - 405| < 110) membentuk cekungan vertikal
    peninsula = ((xx - 670.0) / 270.0) ** 2 + ((yy - 400.0) / 105.0) ** 2 <= 1.0
    # Tambah lekukan pulau kecil terhubung dari atas pada x ~ 480
    top_bay = ((xx - 455.0) / 85.0) ** 2 + ((yy - 220.0) / 95.0) ** 2 <= 1.0

    lake_mask = in_outer & (~peninsula) & (~top_bay)

    # Latar daratan krem kecokelatan vs air danau biru-teal
    img3 = np.zeros((h_img, w_img, 3), dtype=np.float64)
    img3[:, :, 0] = 224.0 + rng.normal(0.0, 3.0, (h_img, w_img))
    img3[:, :, 1] = 214.0 + rng.normal(0.0, 3.0, (h_img, w_img))
    img3[:, :, 2] = 192.0 + rng.normal(0.0, 3.0, (h_img, w_img))

    depth = np.clip(1.0 - r_outer, 0.0, 1.0)
    img3[lake_mask, 0] = 32.0 + 14.0 * (1.0 - depth[lake_mask])
    img3[lake_mask, 1] = 104.0 + 28.0 * (1.0 - depth[lake_mask])
    img3[lake_mask, 2] = 172.0 + 22.0 * (1.0 - depth[lake_mask])

    path3 = os.path.join(data_dir, "03_danau_cekung_nonkonveks.png")
    Image.fromarray(np.clip(img3, 0, 255).astype(np.uint8)).save(path3)

    return {
        "daun_sederhana": path1,
        "daun_bergerigi": path2,
        "danau_cekung": path3,
    }


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = generate_all_test_images(os.path.join(base, "data"))
    print("Dataset citra berhasil dibuat:", out)
