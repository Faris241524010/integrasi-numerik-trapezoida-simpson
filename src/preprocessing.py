"""
Modul Pra-pemrosesan dan Segmentasi Citra Biner (From Scratch).

Penanggung jawab: Dimas Artha Harfianto (241524009)
Catatan: Pustaka Pillow hanya digunakan untuk pembacaan/penulisan file citra (I/O).
Seluruh operasi konversi kanal, thresholding Otsu, filtering, dan pemilihan komponen
terbesar dibangun mandiri menggunakan array NumPy dasar dan logika pemrograman standar.
"""

from collections import deque
from typing import Optional
import numpy as np
from PIL import Image


def load_image_rgb(image_path: str) -> np.ndarray:
    """Membaca citra dari disk dan mengembalikannya sebagai array RGB uint8 (H, W, 3)."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        return np.asarray(rgb_img, dtype=np.uint8)


def rgb_to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Konversi RGB ke grayscale (luminance ITU-R BT.601) secara mandiri."""
    r = rgb[:, :, 0].astype(np.float64)
    g = rgb[:, :, 1].astype(np.float64)
    b = rgb[:, :, 2].astype(np.float64)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def compute_excess_green(rgb: np.ndarray) -> np.ndarray:
    """Menghitung indeks Excess Green (2G - R - B) yang dinormalisasi ke [0, 255]."""
    r = rgb[:, :, 0].astype(np.float64)
    g = rgb[:, :, 1].astype(np.float64)
    b = rgb[:, :, 2].astype(np.float64)
    exg = 2.0 * g - r - b
    min_val = float(np.min(exg))
    max_val = float(np.max(exg))
    if max_val - min_val < 1e-9:
        return np.zeros(rgb.shape[:2], dtype=np.uint8)
    norm = (exg - min_val) / (max_val - min_val) * 255.0
    return np.clip(np.rint(norm), 0, 255).astype(np.uint8)


def compute_excess_blue(rgb: np.ndarray) -> np.ndarray:
    """Menghitung indeks kontras air/biru (2B - R - 0.3G) dinormalisasi ke [0, 255]."""
    r = rgb[:, :, 0].astype(np.float64)
    g = rgb[:, :, 1].astype(np.float64)
    b = rgb[:, :, 2].astype(np.float64)
    exb = 2.0 * b - r - 0.3 * g
    min_val = float(np.min(exb))
    max_val = float(np.max(exb))
    if max_val - min_val < 1e-9:
        return np.zeros(rgb.shape[:2], dtype=np.uint8)
    norm = (exb - min_val) / (max_val - min_val) * 255.0
    return np.clip(np.rint(norm), 0, 255).astype(np.uint8)


def otsu_threshold_from_scratch(
    feature_map: np.ndarray, foreground: str = "auto"
) -> tuple[int, np.ndarray]:
    """Menentukan nilai ambang optimal dengan metode Otsu (maksimasi variansi antar-kelas).

    Parameters
    ----------
    feature_map : np.ndarray
        Citra 2D bernilai 0..255.
    foreground : str
        'dark' (objek lebih gelap dari latar), 'bright' (objek lebih terang), atau 'auto'
        (mendeteksi latar berdasarkan mayoritas piksel tepi citra).
    """
    hist = np.zeros(256, dtype=np.float64)
    flat = feature_map.ravel()
    for val in range(256):
        hist[val] = float(np.sum(flat == val))

    total_pixels = float(flat.size)
    if total_pixels == 0:
        raise ValueError("Citra kosong tidak dapat di-threshold.")

    prob = hist / total_pixels
    intensities = np.arange(256, dtype=np.float64)

    omega_bg = 0.0
    mu_bg_sum = 0.0
    mu_total = float(np.sum(intensities * prob))

    best_threshold = 0
    max_between_var = -1.0

    for t in range(255):
        omega_bg += prob[t]
        mu_bg_sum += t * prob[t]
        omega_fg = 1.0 - omega_bg

        if omega_bg <= 1e-12 or omega_fg <= 1e-12:
            continue

        mu_bg = mu_bg_sum / omega_bg
        mu_fg = (mu_total - mu_bg_sum) / omega_fg
        between_var = omega_bg * omega_fg * (mu_bg - mu_fg) ** 2

        if between_var > max_between_var:
            max_between_var = between_var
            best_threshold = t

    if foreground == "dark":
        mask = (feature_map <= best_threshold).astype(np.uint8)
    elif foreground == "bright":
        mask = (feature_map > best_threshold).astype(np.uint8)
    elif foreground == "auto":
        border_vals = np.concatenate(
            [
                feature_map[0, :],
                feature_map[-1, :],
                feature_map[:, 0],
                feature_map[:, -1],
            ]
        )
        border_median = float(np.median(border_vals))
        if border_median > best_threshold:
            mask = (feature_map <= best_threshold).astype(np.uint8)
        else:
            mask = (feature_map > best_threshold).astype(np.uint8)
    else:
        raise ValueError("Parameter foreground harus 'auto', 'dark', atau 'bright'.")

    return best_threshold, mask


def binary_majority_filter(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Filter pembersih derau biner (majority voting dalam jendela k x k) tanpa OpenCV."""
    if kernel_size % 2 == 0 or kernel_size < 3:
        raise ValueError("kernel_size harus ganjil >= 3.")
    pad = kernel_size // 2
    padded = np.pad(mask.astype(np.int32), pad_width=pad, mode="edge")
    h, w = mask.shape
    acc = np.zeros((h, w), dtype=np.int32)
    for dy in range(kernel_size):
        for dx in range(kernel_size):
            acc += padded[dy : dy + h, dx : dx + w]
    threshold = (kernel_size * kernel_size) // 2 + 1
    return (acc >= threshold).astype(np.uint8)


def _find_connected_components(mask: np.ndarray) -> list[dict]:
    """Mencari seluruh komponen terhubung 4-ketetanggaan (BFS iteratif) dari dasar."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    components: list[dict] = []

    ys, xs = np.nonzero(mask)
    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if visited[start_y, start_x]:
            continue

        queue = deque([(start_y, start_x)])
        visited[start_y, start_x] = True
        pixels: list[tuple[int, int]] = []
        min_y = max_y = start_y
        min_x = max_x = start_x

        while queue:
            cy, cx = queue.popleft()
            pixels.append((cy, cx))
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx

            if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                queue.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                queue.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                queue.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                queue.append((cy, cx + 1))

        components.append(
            {
                "area": len(pixels),
                "bbox": (min_x, min_y, max_x, max_y),
                "pixels": pixels,
            }
        )

    components.sort(key=lambda c: c["area"], reverse=True)
    return components


def extract_largest_component_and_scale(
    mask: np.ndarray, detect_scale_bar: bool = True
) -> tuple[np.ndarray, Optional[int]]:
    """Memisahkan komponen objek utama (terbesar) dan batang skala referensi bila ada.

    Batang skala diasumsikan berupa komponen terpisah berbentuk horizontal memanjang
    di area bawah citra (rasio lebar/tinggi >= 8).
    """
    components = _find_connected_components(mask)
    if not components:
        raise ValueError("Tidak ditemukan objek foreground pada citra biner.")

    h_img, _ = mask.shape
    main_comp = components[0]
    clean_mask = np.zeros_like(mask, dtype=np.uint8)
    for py, px in main_comp["pixels"]:
        clean_mask[py, px] = 1

    scale_length_px: Optional[int] = None
    if detect_scale_bar and len(components) > 1:
        for comp in components[1:]:
            min_x, min_y, max_x, max_y = comp["bbox"]
            comp_w = max_x - min_x + 1
            comp_h = max_y - min_y + 1
            aspect = comp_w / max(comp_h, 1)
            fill_ratio = comp["area"] / max(comp_w * comp_h, 1)
            if aspect >= 8.0 and fill_ratio >= 0.75 and min_y > int(0.75 * h_img):
                scale_length_px = comp_w
                break

    return clean_mask, scale_length_px


def preprocess_image(
    image_path: str,
    feature_mode: str = "grayscale",
    foreground: str = "auto",
    detect_scale_bar: bool = True,
    clean_kernel: int = 3,
) -> dict:
    """Pipeline lengkap pra-pemrosesan dari path citra hingga mask biner bersih."""
    rgb = load_image_rgb(image_path)

    if feature_mode == "grayscale":
        feature_map = rgb_to_grayscale(rgb)
    elif feature_mode == "excess_green":
        feature_map = compute_excess_green(rgb)
        if foreground == "auto":
            foreground = "bright"
    elif feature_mode == "excess_blue":
        feature_map = compute_excess_blue(rgb)
        if foreground == "auto":
            foreground = "bright"
    else:
        raise ValueError(
            "feature_mode harus 'grayscale', 'excess_green', atau 'excess_blue'."
        )

    threshold, raw_mask = otsu_threshold_from_scratch(feature_map, foreground=foreground)
    filtered_mask = binary_majority_filter(raw_mask, kernel_size=clean_kernel)
    object_mask, scale_length_px = extract_largest_component_and_scale(
        filtered_mask, detect_scale_bar=detect_scale_bar
    )

    return {
        "rgb": rgb,
        "feature_map": feature_map,
        "threshold": threshold,
        "raw_mask": raw_mask,
        "filtered_mask": filtered_mask,
        "object_mask": object_mask,
        "scale_length_px": scale_length_px,
    }
