"""
Modul Algoritma Integrasi Numerik From Scratch: Trapezoida Komposit & Simpson 1/3 Komposit.

Penanggung jawab: Faris Ichsan Alyawa (241524010)
Dilarang menggunakan fungsi black-box seperti scipy.integrate atau numpy.trapz/trapezoid.
Seluruh penjumlahan koefisien pias ditulis secara eksplisit dari dasar.
"""

from typing import Callable, Union
import numpy as np


def sample_profile_uniform(
    x_support: np.ndarray,
    h_support: np.ndarray,
    x_eval: np.ndarray,
) -> np.ndarray:
    """Mencuplik nilai fungsi tinggi h(x) pada simpul partisi x_eval secara interpolasi linear manual."""
    if x_support.size < 2:
        raise ValueError("x_support minimal memiliki 2 titik.")

    y_eval = np.zeros(x_eval.size, dtype=np.float64)
    n_sup = x_support.size
    j = 0

    for i in range(x_eval.size):
        xq = float(x_eval[i])
        if xq <= x_support[0]:
            y_eval[i] = float(h_support[0])
            continue
        if xq >= x_support[-1]:
            y_eval[i] = float(h_support[-1])
            continue

        while j + 1 < n_sup and x_support[j + 1] < xq:
            j += 1

        x0 = float(x_support[j])
        x1 = float(x_support[j + 1])
        h0 = float(h_support[j])
        h1 = float(h_support[j + 1])
        denom = x1 - x0
        if denom <= 1e-15:
            y_eval[i] = h0
        else:
            t = (xq - x0) / denom
            y_eval[i] = h0 + t * (h1 - h0)

    return y_eval


def trapezoid_composite(h_vals: np.ndarray, dx: float) -> float:
    """Menghitung integral tentu dengan Kaidah Trapezoida Komposit (orde galat O(dx^2)).

    Rumus:
        A_Trap = (dx / 2) * [ h(x_0) + 2 * sum_{i=1}^{n-1} h(x_i) + h(x_n) ]
    """
    n = len(h_vals) - 1
    if n < 1:
        raise ValueError("Jumlah pias Trapezoida minimal n = 1.")
    if dx <= 0:
        raise ValueError("Lebar pias dx harus bernilai positif.")

    interior_sum = 0.0
    for i in range(1, n):
        interior_sum += float(h_vals[i])

    area = (dx / 2.0) * (float(h_vals[0]) + 2.0 * interior_sum + float(h_vals[n]))
    return float(area)


def simpson_1_3_composite(h_vals: np.ndarray, dx: float) -> float:
    """Menghitung integral tentu dengan Kaidah Simpson 1/3 Komposit (orde galat O(dx^4)).

    Syarat wajib: jumlah pias n = len(h_vals) - 1 harus bilangan genap >= 2.
    Rumus:
        A_Simp = (dx / 3) * [ h(x_0) + 4 * sum_{i ganjil} h(x_i) + 2 * sum_{j genap} h(x_j) + h(x_n) ]
    """
    n = len(h_vals) - 1
    if n < 2:
        raise ValueError("Jumlah pias Simpson 1/3 minimal n = 2.")
    if n % 2 != 0:
        raise ValueError(f"Simpson 1/3 komposit mewajibkan n genap, diterima n={n}.")
    if dx <= 0:
        raise ValueError("Lebar pias dx harus bernilai positif.")

    odd_sum = 0.0
    for i in range(1, n, 2):
        odd_sum += float(h_vals[i])

    even_sum = 0.0
    for j in range(2, n, 2):
        even_sum += float(h_vals[j])

    area = (dx / 3.0) * (
        float(h_vals[0]) + 4.0 * odd_sum + 2.0 * even_sum + float(h_vals[n])
    )
    return float(area)


def integrate_profile(
    a: float,
    b: float,
    n: int,
    method: str,
    height_source: Union[Callable[[np.ndarray], np.ndarray], tuple[np.ndarray, np.ndarray]],
) -> dict:
    """Menjalankan integrasi numerik pada interval [a, b] dengan n pias.

    Parameters
    ----------
    a, b : float
        Batas kiri dan batas kanan integrasi.
    n : int
        Jumlah subinterval / pias (wajib genap jika method == 'simpson').
    method : str
        'trapezoid' atau 'simpson'.
    height_source : Callable atau tuple(x_support, h_support)
        Fungsi analitik h(x) atau pasangan array profil kontur diskrit.
    """
    if b <= a:
        raise ValueError("Batas integrasi harus memenuhi b > a.")
    if n < 1:
        raise ValueError("Jumlah pias n harus >= 1.")

    dx = (b - a) / float(n)
    x_nodes = np.array([a + i * dx for i in range(n + 1)], dtype=np.float64)

    if callable(height_source):
        h_nodes = np.asarray(height_source(x_nodes), dtype=np.float64)
    else:
        x_sup, h_sup = height_source
        h_nodes = sample_profile_uniform(
            np.asarray(x_sup, dtype=np.float64),
            np.asarray(h_sup, dtype=np.float64),
            x_nodes,
        )

    method_key = method.lower().strip()
    if method_key in ("trapezoid", "trapezoida", "trap"):
        area = trapezoid_composite(h_nodes, dx)
    elif method_key in ("simpson", "simpson_1_3", "simp"):
        area = simpson_1_3_composite(h_nodes, dx)
    else:
        raise ValueError("Metode harus 'trapezoid' atau 'simpson'.")

    return {
        "method": method_key,
        "n": n,
        "dx": dx,
        "x_nodes": x_nodes,
        "h_nodes": h_nodes,
        "area": area,
    }
