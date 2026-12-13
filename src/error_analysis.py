"""
Modul Analisis Galat, Validasi Analitik, dan Uji Konvergensi Metode.

Penanggung jawab: Roufiel Hadi (241524028)
Melakukan eksperimen variasi jumlah pias n, menghitung galat absolut & relatif,
memperkirakan orde konvergensi empiris (slope log-log), dan mengukur waktu komputasi.
"""

import time
import numpy as np
from .numerical_integration import integrate_profile
from .contour_extraction import pixel_to_cm2


def analytical_leaf_height(x: np.ndarray, a: float = 150.0, b: float = 1050.0, h0: float = 360.0) -> np.ndarray:
    """Profil tinggi kurva daun kontinu C-inf yang dapat diintegralkan secara analitik.

    h(u) = h0 * [sin(pi*u) + 0.30*sin(2*pi*u) + 0.08*sin(3*pi*u)], dengan u = (x - a)/(b - a).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    u = np.clip((x_arr - a) / (b - a), 0.0, 1.0)
    h = h0 * (
        np.sin(np.pi * u)
        + 0.30 * np.sin(2.0 * np.pi * u)
        + 0.08 * np.sin(3.0 * np.pi * u)
    )
    return np.maximum(h, 0.0)


def analytical_leaf_exact_area(a: float = 150.0, b: float = 1050.0, h0: float = 360.0) -> float:
    """Luas eksak analitik dari fungsi analytical_leaf_height pada [a, b].

    Integral_0^1 sin(k*pi*u) du = 2/(k*pi) untuk k ganjil, dan 0 untuk k genap.
    """
    length = b - a
    integral_unit = (2.0 / np.pi) + 0.08 * (2.0 / (3.0 * np.pi))
    return float(length * h0 * integral_unit)


def compute_error_metrics(approx_area: float, exact_area: float) -> dict:
    """Menghitung galat absolut dan galat relatif (%) terhadap nilai acuan eksak."""
    abs_err = abs(float(approx_area) - float(exact_area))
    if abs(exact_area) <= 1e-15:
        rel_err_pct = 0.0
    else:
        rel_err_pct = (abs_err / abs(float(exact_area))) * 100.0
    return {
        "abs_error": abs_err,
        "rel_error_pct": rel_err_pct,
    }


def estimate_convergence_order(dx_list: list[float], err_list: list[float]) -> float:
    """Mengestimasi orde konvergensi empiris p (Galat ~ C * dx^p) dengan regresi linear log-log."""
    pairs = [(dx, err) for dx, err in zip(dx_list, err_list) if dx > 0 and err > 1e-12]
    if len(pairs) < 2:
        return 0.0

    log_dx = np.array([np.log10(p[0]) for p in pairs], dtype=np.float64)
    log_err = np.array([np.log10(p[1]) for p in pairs], dtype=np.float64)

    # Regresi linear least squares manual: y = m*x + c
    m_pts = float(log_dx.size)
    sum_x = float(np.sum(log_dx))
    sum_y = float(np.sum(log_err))
    sum_xy = float(np.sum(log_dx * log_err))
    sum_x2 = float(np.sum(log_dx * log_dx))

    denom = m_pts * sum_x2 - sum_x * sum_x
    if abs(denom) <= 1e-15:
        return 0.0
    slope = (m_pts * sum_xy - sum_x * sum_y) / denom
    return float(slope)


def _benchmark_integration(
    a: float,
    b: float,
    n: int,
    method: str,
    height_source,
    repeats: int = 25,
) -> tuple[dict, float]:
    """Mengukur hasil integrasi serta rata-rata waktu eksekusi dalam milidetik."""
    result = integrate_profile(a, b, n, method, height_source)
    t_start = time.perf_counter()
    for _ in range(repeats):
        integrate_profile(a, b, n, method, height_source)
    t_end = time.perf_counter()
    avg_ms = ((t_end - t_start) / float(repeats)) * 1000.0
    return result, avg_ms


def run_analytical_validation(
    n_values: list[int],
    a: float = 150.0,
    b: float = 1050.0,
    h0: float = 360.0,
) -> dict:
    """Validasi konvergensi teoritis pada kurva daun kontinu dengan luas analitik eksak."""
    exact_area = analytical_leaf_exact_area(a=a, b=b, h0=h0)
    func = lambda x: analytical_leaf_height(x, a=a, b=b, h0=h0)

    rows: list[dict] = []
    dx_list: list[float] = []
    trap_errs: list[float] = []
    simp_errs: list[float] = []

    for n in n_values:
        res_trap, time_trap_ms = _benchmark_integration(a, b, n, "trapezoid", func, repeats=40)
        res_simp, time_simp_ms = _benchmark_integration(a, b, n, "simpson", func, repeats=40)

        m_trap = compute_error_metrics(res_trap["area"], exact_area)
        m_simp = compute_error_metrics(res_simp["area"], exact_area)

        dx_list.append(res_trap["dx"])
        trap_errs.append(m_trap["abs_error"])
        simp_errs.append(m_simp["abs_error"])

        rows.append(
            {
                "n": n,
                "dx": res_trap["dx"],
                "exact_area": exact_area,
                "trap_area": res_trap["area"],
                "trap_abs_err": m_trap["abs_error"],
                "trap_rel_err_pct": m_trap["rel_error_pct"],
                "trap_time_ms": time_trap_ms,
                "simp_area": res_simp["area"],
                "simp_abs_err": m_simp["abs_error"],
                "simp_rel_err_pct": m_simp["rel_error_pct"],
                "simp_time_ms": time_simp_ms,
            }
        )

    order_trap = estimate_convergence_order(dx_list, trap_errs)
    order_simp = estimate_convergence_order(dx_list, simp_errs)

    return {
        "exact_area": exact_area,
        "rows": rows,
        "order_trapezoid": order_trap,
        "order_simpson": order_simp,
    }


def run_partition_experiment(
    object_name: str,
    profiles: dict,
    exact_pixel_area: int,
    n_values: list[int],
    profile_mode: str = "segments",
    real_length_cm: float | None = None,
    scale_length_px: int | None = None,
) -> dict:
    """Menjalankan eksperimen variasi jumlah pias n pada profil kontur citra digital."""
    a = profiles["a"]
    b = profiles["b"]
    x_sup = profiles["x_padded"]
    h_sup = (
        profiles["h_seg_padded"]
        if profile_mode == "segments"
        else profiles["h_env_padded"]
    )
    height_source = (x_sup, h_sup)

    rows: list[dict] = []
    dx_list: list[float] = []
    trap_errs: list[float] = []
    simp_errs: list[float] = []

    exact_cm2 = (
        pixel_to_cm2(exact_pixel_area, real_length_cm, scale_length_px)
        if (real_length_cm is not None and scale_length_px is not None)
        else None
    )

    for n in n_values:
        res_trap, time_trap_ms = _benchmark_integration(a, b, n, "trapezoid", height_source, repeats=25)
        res_simp, time_simp_ms = _benchmark_integration(a, b, n, "simpson", height_source, repeats=25)

        m_trap = compute_error_metrics(res_trap["area"], float(exact_pixel_area))
        m_simp = compute_error_metrics(res_simp["area"], float(exact_pixel_area))

        dx_list.append(res_trap["dx"])
        trap_errs.append(m_trap["abs_error"])
        simp_errs.append(m_simp["abs_error"])

        trap_cm2 = (
            pixel_to_cm2(res_trap["area"], real_length_cm, scale_length_px)
            if (real_length_cm is not None and scale_length_px is not None)
            else None
        )
        simp_cm2 = (
            pixel_to_cm2(res_simp["area"], real_length_cm, scale_length_px)
            if (real_length_cm is not None and scale_length_px is not None)
            else None
        )

        rows.append(
            {
                "object_name": object_name,
                "profile_mode": profile_mode,
                "n": n,
                "dx": res_trap["dx"],
                "exact_area_px": float(exact_pixel_area),
                "exact_area_cm2": exact_cm2,
                "trap_area_px": res_trap["area"],
                "trap_area_cm2": trap_cm2,
                "trap_abs_err_px": m_trap["abs_error"],
                "trap_rel_err_pct": m_trap["rel_error_pct"],
                "trap_time_ms": time_trap_ms,
                "simp_area_px": res_simp["area"],
                "simp_area_cm2": simp_cm2,
                "simp_abs_err_px": m_simp["abs_error"],
                "simp_rel_err_pct": m_simp["rel_error_pct"],
                "simp_time_ms": time_simp_ms,
            }
        )

    order_trap = estimate_convergence_order(dx_list, trap_errs)
    order_simp = estimate_convergence_order(dx_list, simp_errs)

    return {
        "object_name": object_name,
        "profile_mode": profile_mode,
        "exact_area_px": float(exact_pixel_area),
        "exact_area_cm2": exact_cm2,
        "rows": rows,
        "order_trapezoid": order_trap,
        "order_simpson": order_simp,
    }
