"""
Modul Ekstraksi Kontur Batas dan Luas Ground Truth Piksel.

Penanggung jawab: Zaidan Zulkaisi Setiaji / Izul (241524031)
Mengekstrak koordinat batas atas y_atas(x), batas bawah y_bawah(x), serta tinggi
irisan vertikal h(x) dari citra biner hasil segmentasi tanpa fungsi instan OpenCV.
"""

import numpy as np


def extract_bounding_interval(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Mencari batas koordinat [x_min, x_max, y_min, y_max] dari mask biner objek."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0 or ys.size == 0:
        raise ValueError("Mask biner kosong; tidak ada piksel objek yang ditemukan.")
    return int(np.min(xs)), int(np.max(xs)), int(np.min(ys)), int(np.max(ys))


def extract_boundary_profiles(mask: np.ndarray) -> dict:
    """Mengekstrak profil batas atas, batas bawah, dan tinggi irisan h(x) per kolom.

    Mengembalikan dua definisi tinggi irisan untuk analisis ketahanan bentuk:
    1. 'h_envelope': selisih batas terluar (y_bawah - y_atas + 1) sesuai model kurva tunggal.
    2. 'h_segments': jumlah piksel foreground per kolom (akurat untuk objek cekung/berlubang).

    Catatan koordinat:
    - Koordinat citra (row index): y=0 di paling atas, bertambah ke bawah.
    - Untuk visualisasi Kartesian pada plot standar, y_atas_cartesian = H - 1 - row_atas,
      sedangkan pada koordinat piksel citra y_atas_row <= y_bawah_row.
    """
    img_h, _ = mask.shape
    x_min, x_max, y_min, y_max = extract_bounding_interval(mask)
    x_coords = np.arange(x_min, x_max + 1, dtype=np.float64)
    n_cols = x_coords.size

    y_top_row = np.full(n_cols, np.nan, dtype=np.float64)
    y_bot_row = np.full(n_cols, np.nan, dtype=np.float64)
    h_envelope = np.zeros(n_cols, dtype=np.float64)
    h_segments = np.zeros(n_cols, dtype=np.float64)
    segment_counts = np.zeros(n_cols, dtype=np.int32)

    for idx, x in enumerate(range(x_min, x_max + 1)):
        col = mask[:, x]
        fg_rows = np.nonzero(col)[0]
        if fg_rows.size == 0:
            continue

        top_r = float(fg_rows[0])
        bot_r = float(fg_rows[-1])
        # Lebar selubung dari tepi atas piksel teratas (top_r - 0.5) hingga tepi bawah (bot_r + 0.5)
        y_top_row[idx] = top_r - 0.5
        y_bot_row[idx] = bot_r + 0.5
        h_envelope[idx] = (bot_r + 0.5) - (top_r - 0.5)
        h_segments[idx] = float(fg_rows.size)

        # Hitung jumlah segmen terputus pada kolom x (deteksi kecekungan vertikal)
        diffs = np.diff(fg_rows)
        segment_counts[idx] = 1 + int(np.sum(diffs > 1))

    # Domain kontinu [a, b] mencakup tepi kiri piksel x_min (-0.5) s.d. tepi kanan x_max (+0.5)
    a = float(x_min) - 0.5
    b = float(x_max) + 0.5

    # Tambahkan titik ujung a dan b pada array sampling untuk interpolasi tepi yang rapi
    x_padded = np.concatenate(([a], x_coords, [b]))
    h_env_padded = np.concatenate(([0.0], h_envelope, [0.0]))
    h_seg_padded = np.concatenate(([0.0], h_segments, [0.0]))

    return {
        "a": a,
        "b": b,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "img_height": img_h,
        "x_cols": x_coords,
        "y_top_edge": y_top_row,
        "y_bot_edge": y_bot_row,
        "h_envelope": h_envelope,
        "h_segments": h_segments,
        "x_padded": x_padded,
        "h_env_padded": h_env_padded,
        "h_seg_padded": h_seg_padded,
        "segment_counts": segment_counts,
        "is_vertically_concave": bool(np.any(segment_counts > 1)),
    }


def compute_exact_pixel_area(mask: np.ndarray) -> int:
    """Menghitung luas piksel eksak (ground truth) sebagai jumlah seluruh piksel objek."""
    return int(np.sum(mask > 0))


def pixel_to_cm2(
    area_px: float, real_length_cm: float, scale_length_px: float
) -> float:
    """Mengonversi luas dalam piksel^2 menjadi cm^2 berdasarkan skala referensi."""
    if real_length_cm <= 0 or scale_length_px <= 0:
        raise ValueError("Panjang nyata dan panjang skala piksel harus > 0.")
    factor = real_length_cm / scale_length_px
    return float(area_px) * (factor ** 2)
