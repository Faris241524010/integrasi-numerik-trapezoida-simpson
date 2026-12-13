"""
Entry Point Utama Eksperimen Pengukuran Luas Objek Tak Beraturan.

Menjalankan seluruh alur:
1. Generasi/pembacaan dataset uji (Daun Sederhana + Skala, Daun Bergerigi, Danau Cekung).
2. Pra-pemrosesan & ekstraksi kontur batas from scratch.
3. Validasi analitik konvergensi O(dx^2) vs O(dx^4).
4. Eksperimen variasi pias n in {10, 20, 50, 100, 200, 500} untuk semua citra uji.
5. Penyimpanan tabel CSV hasil dan 8 grafik visualisasi resolusi tinggi.

Mendukung juga pengujian citra custom via argumen CLI:
    python main.py --image path/to/foto.jpg --scale-cm 10.0 --scale-px 500
"""

import argparse
import csv
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from scripts.generate_test_images import generate_all_test_images
from src.preprocessing import preprocess_image
from src.contour_extraction import extract_boundary_profiles, compute_exact_pixel_area, pixel_to_cm2
from src.numerical_integration import integrate_profile
from src.error_analysis import run_analytical_validation, run_partition_experiment
from src.visualization import generate_all_report_figures


N_VALUES = [10, 20, 50, 100, 200, 500]


def _save_csv(path: str, fieldnames: list[str], rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def run_single_custom_image(image_path: str, mode: str, scale_cm: float | None, scale_px: float | None) -> None:
    """Menjalankan pengukuran cepat pada 1 citra eksternal yang diberikan pengguna."""
    pre_res = preprocess_image(image_path, feature_mode=mode, detect_scale_bar=(scale_px is None))
    profiles = extract_boundary_profiles(pre_res["object_mask"])
    exact_px = compute_exact_pixel_area(pre_res["object_mask"])
    used_scale_px = scale_px if scale_px is not None else pre_res["scale_length_px"]

    exp = run_partition_experiment(
        object_name=os.path.basename(image_path),
        profiles=profiles,
        exact_pixel_area=exact_px,
        n_values=N_VALUES,
        profile_mode="segments",
        real_length_cm=scale_cm,
        scale_length_px=int(used_scale_px) if used_scale_px else None,
    )

    print(f"\n=== Hasil Pengukuran: {image_path} ===")
    print(f"Threshold Otsu  : {pre_res['threshold']}")
    print(f"Cekungan Vertikal: {'Ya (Multi-Segmen)' if profiles['is_vertically_concave'] else 'Tidak (Konveks)'}")
    print(f"Ground Truth     : {exact_px:,} px^2", end="")
    if exp["exact_area_cm2"] is not None:
        print(f" ({exp['exact_area_cm2']:.3f} cm^2, skala = {used_scale_px} px : {scale_cm} cm)")
    else:
        print()

    print("-" * 86)
    print(f"{'n':>5} | {'dx':>7} | {'Trap (px^2)':>13} | {'Galat Trap%':>11} | {'Simp (px^2)':>13} | {'Galat Simp%':>11}")
    print("-" * 86)
    for r in exp["rows"]:
        print(
            f"{r['n']:>5} | {r['dx']:>7.2f} | {r['trap_area_px']:>13,.2f} | {r['trap_rel_err_pct']:>10.4f}% | "
            f"{r['simp_area_px']:>13,.2f} | {r['simp_rel_err_pct']:>10.4f}%"
        )


def run_full_suite() -> None:
    """Menjalankan seluruh pipeline eksperimen dan menghasilkan CSV + gambar."""
    data_dir = os.path.join(BASE_DIR, "data")
    tables_dir = os.path.join(BASE_DIR, "results", "tables")
    fig_dir = os.path.join(BASE_DIR, "results", "figures")

    img_paths = generate_all_test_images(data_dir)

    configs = [
        {
            "key": "daun_sederhana",
            "label": "Daun Sederhana (Skala 10 cm)",
            "path": img_paths["daun_sederhana"],
            "feature_mode": "excess_green",
            "detect_scale": False,  # skala bar dideteksi pada grayscale di bawah
            "real_cm": 10.0,
        },
        {
            "key": "daun_bergerigi",
            "label": "Daun Bergerigi Asimetris",
            "path": img_paths["daun_bergerigi"],
            "feature_mode": "excess_green",
            "detect_scale": False,
            "real_cm": None,
        },
        {
            "key": "danau_cekung",
            "label": "Danau Cekung Non-Konveks",
            "path": img_paths["danau_cekung"],
            "feature_mode": "excess_blue",
            "detect_scale": False,
            "real_cm": None,
        },
    ]

    # Deteksi otomatis panjang batang skala pada citra daun pertama via grayscale Otsu
    scale_probe = preprocess_image(img_paths["daun_sederhana"], feature_mode="grayscale", detect_scale_bar=True)
    detected_scale_px = scale_probe["scale_length_px"] or 500

    obj_records = []
    exp_results = []
    all_rows = []
    summary_rows = []

    for cfg in configs:
        pre_res = preprocess_image(
            cfg["path"],
            feature_mode=cfg["feature_mode"],
            detect_scale_bar=False,
        )
        if cfg["key"] == "daun_sederhana":
            pre_res["scale_length_px"] = detected_scale_px

        profiles = extract_boundary_profiles(pre_res["object_mask"])
        exact_px = compute_exact_pixel_area(pre_res["object_mask"])
        scale_px = detected_scale_px if cfg["real_cm"] is not None else None
        exact_cm2 = (
            pixel_to_cm2(exact_px, cfg["real_cm"], scale_px)
            if (cfg["real_cm"] is not None and scale_px is not None)
            else None
        )

        exp = run_partition_experiment(
            object_name=cfg["label"],
            profiles=profiles,
            exact_pixel_area=exact_px,
            n_values=N_VALUES,
            profile_mode="segments",
            real_length_cm=cfg["real_cm"],
            scale_length_px=scale_px,
        )
        exp_results.append(exp)
        all_rows.extend(exp["rows"])

        obj_records.append(
            {
                "key": cfg["key"],
                "label": cfg["label"],
                "pre_res": pre_res,
                "profiles": profiles,
                "exact_px": exact_px,
                "exact_cm2": exact_cm2,
                "scale_px": scale_px,
            }
        )

        last = exp["rows"][-1]
        summary_rows.append(
            {
                "objek": cfg["label"],
                "exact_px": exact_px,
                "exact_cm2": f"{exact_cm2:.3f}" if exact_cm2 is not None else "-",
                "orde_trap_empiris": f"{exp['order_trapezoid']:.3f}",
                "orde_simp_empiris": f"{exp['order_simpson']:.3f}",
                "galat_trap_n500_pct": f"{last['trap_rel_err_pct']:.5f}",
                "galat_simp_n500_pct": f"{last['simp_rel_err_pct']:.5f}",
            }
        )

    # Uji tambahan khusus Danau Cekung: membandingkan selubung tunggal vs multi-segmen pada n=200
    lake_rec = obj_records[2]
    res_seg_200 = integrate_profile(
        lake_rec["profiles"]["a"],
        lake_rec["profiles"]["b"],
        200,
        "simpson",
        (lake_rec["profiles"]["x_padded"], lake_rec["profiles"]["h_seg_padded"]),
    )
    res_env_200 = integrate_profile(
        lake_rec["profiles"]["a"],
        lake_rec["profiles"]["b"],
        200,
        "simpson",
        (lake_rec["profiles"]["x_padded"], lake_rec["profiles"]["h_env_padded"]),
    )
    lake_env_vs_seg = {
        "exact_px": lake_rec["exact_px"],
        "seg_simp_200": res_seg_200["area"],
        "env_simp_200": res_env_200["area"],
    }

    # Validasi analitik kurva kontinu
    val_res = run_analytical_validation(N_VALUES, a=150.0, b=1050.0, h0=360.0)

    # Simpan CSV
    _save_csv(
        os.path.join(tables_dir, "hasil_validasi_analitik.csv"),
        list(val_res["rows"][0].keys()),
        val_res["rows"],
    )
    _save_csv(
        os.path.join(tables_dir, "hasil_eksperimen_lengkap.csv"),
        list(all_rows[0].keys()),
        all_rows,
    )
    _save_csv(
        os.path.join(tables_dir, "ringkasan_konvergensi.csv"),
        list(summary_rows[0].keys()),
        summary_rows,
    )

    # Generate seluruh gambar
    fig_paths = generate_all_report_figures(fig_dir, obj_records, val_res, exp_results, lake_env_vs_seg)

    print("=== EKSPERIMEN LENGKAP BERHASIL DIJALANKAN ===")
    print(f"Skala terdeteksi pada citra 1 : {detected_scale_px} px = 10.0 cm")
    print(f"Validasi Analitik Orde Trapezoida : {val_res['order_trapezoid']:.4f} (teoritis = 2.0000)")
    print(f"Validasi Analitik Orde Simpson    : {val_res['order_simpson']:.4f} (teoritis = 4.0000)")
    print("\nRingkasan per Objek:")
    for s in summary_rows:
        print(f" - {s['objek']}: Exact={s['exact_px']:,} px^2 (cm2={s['exact_cm2']}), "
              f"Galat Trap(n=500)={s['galat_trap_n500_pct']}%, Galat Simp(n=500)={s['galat_simp_n500_pct']}%")
    print(f"\nDanau Cekung (n=200): Multi-Segmen={lake_env_vs_seg['seg_simp_200']:,.2f} vs "
          f"Selubung Tunggal={lake_env_vs_seg['env_simp_200']:,.2f} (Exact={lake_env_vs_seg['exact_px']:,})")
    print(f"Total gambar tersimpan: {len(fig_paths)} file di {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pengukuran Luas Area Objek 2D dengan Trapezoida & Simpson 1/3")
    parser.add_argument("--image", type=str, default=None, help="Path citra uji custom (opsional)")
    parser.add_argument("--mode", type=str, default="grayscale", choices=["grayscale", "excess_green", "excess_blue"])
    parser.add_argument("--scale-cm", type=float, default=None, help="Panjang objek referensi dalam cm")
    parser.add_argument("--scale-px", type=float, default=None, help="Panjang objek referensi dalam piksel")
    args = parser.parse_args()

    if args.image:
        run_single_custom_image(args.image, args.mode, args.scale_cm, args.scale_px)
    else:
        run_full_suite()


if __name__ == "__main__":
    main()
