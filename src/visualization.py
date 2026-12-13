"""
Modul Visualisasi Hasil Pra-pemrosesan, Pias Integrasi, dan Grafik Konvergensi.

Penanggung jawab: Radhitya Maulana Arrafi (241524025)
Menghasilkan gambar resolusi tinggi (300 DPI) yang informatif untuk laporan dan presentasi.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from .numerical_integration import integrate_profile


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.dpi": 150,
    }
)


def _fit_parabola_3pts(x0: float, x1: float, x2: float, y0: float, y1: float, y2: float, x_dense: np.ndarray) -> np.ndarray:
    """Interpolasi parabola Lagrange 3 titik untuk memvisualisasikan kurva pias Simpson 1/3."""
    l0 = ((x_dense - x1) * (x_dense - x2)) / ((x0 - x1) * (x0 - x2))
    l1 = ((x_dense - x0) * (x_dense - x2)) / ((x1 - x0) * (x1 - x2))
    l2 = ((x_dense - x0) * (x_dense - x1)) / ((x2 - x0) * (x2 - x1))
    return y0 * l0 + y1 * l1 + y2 * l2


def plot_flowchart_pipeline(out_path: str) -> None:
    """Membuat diagram alir metodologi program (Gambar 3.1)."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    boxes = [
        (0.5, 3.7, 2.5, 1.05, "1. Input Citra Digital\n(RGB + Referensi Skala)", "#E8F1FA", "#1B4F72"),
        (3.75, 3.7, 2.5, 1.05, "2. Pra-pemrosesan\n(Grayscale/ExG + Otsu\n+ Filter Mayoritas)", "#EBF5FB", "#1F618D"),
        (7.0, 3.7, 2.5, 1.05, "3. Ekstraksi Kontur\ny_atas(x), y_bawah(x)\n& Profil Tinggi h(x)", "#E8F8F5", "#117864"),
        (7.0, 1.85, 2.5, 1.05, "4. Diskritisasi Pias\nInterval [a, b] -> n Pias\nLebar dx = (b - a)/n", "#FEF9E7", "#9A7D0A"),
        (3.75, 1.85, 2.5, 1.05, "5. Integrasi Numerik\nTrapezoida O(dx^2) &\nSimpson 1/3 O(dx^4)", "#FDEDEC", "#922B21"),
        (0.5, 1.85, 2.5, 1.05, "6. Evaluasi & Output\nLuas px^2 -> cm^2,\nGalat vs Ground Truth", "#F4ECF7", "#6C3483"),
    ]

    for (x, y, w, h, text, fc, ec) in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=9.5, color="#17202A", fontweight="bold")

    arrows = [
        ((3.08, 4.22), (3.67, 4.22)),
        ((6.33, 4.22), (6.92, 4.22)),
        ((8.25, 3.62), (8.25, 2.98)),
        ((6.92, 2.38), (6.33, 2.38)),
        ((3.67, 2.38), (3.08, 2.38)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#2C3E50"))

    # Loop variasi parameter n
    ax.annotate(
        "", xy=(8.25, 1.75), xytext=(1.75, 1.75),
        arrowprops=dict(arrowstyle="-|>", lw=1.4, linestyle="--", color="#566573", connectionstyle="arc3,rad=0.18")
    )
    ax.text(5.0, 0.78, "Iterasi Eksperimen Variasi Jumlah Pias: n = 10, 20, 50, 100, 200, 500",
            ha="center", va="center", fontsize=9.5, style="italic", color="#34495E",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9F9", edgecolor="#BDC3C7"))

    ax.set_title("Alur Sistem Pengukuran Luas Objek Tak Beraturan dengan Integrasi Numerik", pad=10, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_segmentation_pipeline(pre_res: dict, profiles: dict, title_prefix: str, out_path: str) -> None:
    """Visualisasi 4 tahap: Citra Asli, Peta Fitur, Mask Biner Bersih, dan Kontur Atas-Bawah."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))

    axes[0, 0].imshow(pre_res["rgb"])
    axes[0, 0].set_title("(a) Citra Input Asli")
    axes[0, 0].set_xlabel("Koordinat x (piksel)")
    axes[0, 0].set_ylabel("Koordinat y (piksel)")

    axes[0, 1].imshow(pre_res["feature_map"], cmap="gray")
    axes[0, 1].set_title(f"(b) Peta Fitur Grayscale/Indeks (Otsu T = {pre_res['threshold']})")
    axes[0, 1].set_xlabel("Koordinat x (piksel)")
    axes[0, 1].set_ylabel("Koordinat y (piksel)")

    axes[1, 0].imshow(pre_res["object_mask"], cmap="gray")
    axes[1, 0].set_title("(c) Mask Biner Objek Utama (Filter + Komponen Terbesar)")
    axes[1, 0].set_xlabel("Koordinat x (piksel)")
    axes[1, 0].set_ylabel("Koordinat y (piksel)")

    axes[1, 1].imshow(pre_res["rgb"])
    x_cols = profiles["x_cols"]
    axes[1, 1].plot(x_cols, profiles["y_top_edge"], color="#E74C3C", lw=1.8, label="Batas Atas y_atas(x)")
    axes[1, 1].plot(x_cols, profiles["y_bot_edge"], color="#2980B9", lw=1.8, label="Batas Bawah y_bawah(x)")
    axes[1, 1].axvline(profiles["a"], color="#F39C12", ls="--", lw=1.2, label="Interval [a, b]")
    axes[1, 1].axvline(profiles["b"], color="#F39C12", ls="--", lw=1.2)
    axes[1, 1].set_title("(d) Ekstraksi Kontur Batas Atas & Bawah")
    axes[1, 1].set_xlabel("Koordinat x (piksel)")
    axes[1, 1].set_ylabel("Koordinat y (piksel)")
    axes[1, 1].legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    fig.suptitle(f"Tahapan Pra-pemrosesan dan Ekstraksi Kontur — {title_prefix}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_contour_and_height_profile(pre_res: dict, profiles: dict, title_prefix: str, out_path: str) -> None:
    """Visualisasi pemetaan kontur 2D menjadi fungsi tinggi irisan 1D h(x) = y_bawah - y_atas."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})

    ax1.imshow(pre_res["rgb"])
    x_cols = profiles["x_cols"]
    ax1.plot(x_cols, profiles["y_top_edge"], color="#E74C3C", lw=2.0, label="Kontur Atas")
    ax1.plot(x_cols, profiles["y_bot_edge"], color="#2980B9", lw=2.0, label="Kontur Bawah")

    step = max(1, len(x_cols) // 24)
    for idx in range(0, len(x_cols), step):
        ax1.plot([x_cols[idx], x_cols[idx]], [profiles["y_top_edge"][idx], profiles["y_bot_edge"][idx]],
                 color="#F1C40F", alpha=0.75, lw=1.1)
    ax1.set_title(f"Representasi Irisan Vertikal h(x) pada Citra — {title_prefix}")
    ax1.set_ylabel("Posisi Vertikal y (piksel)")
    ax1.legend(loc="upper right", fontsize=9)

    ax2.fill_between(x_cols, 0, profiles["h_segments"], color="#27AE60", alpha=0.25, label="Area di bawah h(x)")
    ax2.plot(x_cols, profiles["h_segments"], color="#1E8449", lw=2.0, label="Tinggi Irisan h(x) (piksel)")
    ax2.set_title("Profil Fungsi Tinggi h(x) yang Diintegralkan pada Interval [a, b]")
    ax2.set_xlabel("Posisi Horizontal x (piksel)")
    ax2.set_ylabel("Tinggi h(x) (piksel)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_strips_comparison(profiles: dict, out_path: str) -> None:
    """Menggambarkan pias-pias Trapezoida (linear) vs Simpson 1/3 (parabola) untuk n=10 dan n=50."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True, sharey=True)
    x_cols = profiles["x_cols"]
    h_true = profiles["h_segments"]
    a, b = profiles["a"], profiles["b"]
    h_src = (profiles["x_padded"], profiles["h_seg_padded"])

    configs = [
        (0, 0, 10, "trapezoid", "Trapezoida Komposit (n = 10 pias)", "#2980B9"),
        (0, 1, 10, "simpson", "Simpson 1/3 Komposit (n = 10 pias, 5 parabola)", "#C0392B"),
        (1, 0, 50, "trapezoid", "Trapezoida Komposit (n = 50 pias)", "#2980B9"),
        (1, 1, 50, "simpson", "Simpson 1/3 Komposit (n = 50 pias, 25 parabola)", "#C0392B"),
    ]

    for r, c, n, method, title, color in configs:
        ax = axes[r, c]
        res = integrate_profile(a, b, n, method, h_src)
        xn = res["x_nodes"]
        hn = res["h_nodes"]

        ax.fill_between(x_cols, 0, h_true, color="#BDC3C7", alpha=0.35, label="Bentuk Eksak h(x)")
        ax.plot(x_cols, h_true, color="#2C3E50", lw=1.2, alpha=0.8)

        if method == "trapezoid":
            for i in range(n):
                xs_poly = [xn[i], xn[i], xn[i + 1], xn[i + 1]]
                ys_poly = [0, hn[i], hn[i + 1], 0]
                ax.fill(xs_poly, ys_poly, facecolor=color, alpha=0.22, edgecolor=color, lw=1.0)
            ax.plot(xn, hn, "o-", color=color, markersize=3.5 if n == 10 else 1.8, lw=1.3, label=f"Aproksimasi Trap = {res['area']:,.1f} px^2")
        else:
            for i in range(0, n, 2):
                x_dense = np.linspace(xn[i], xn[i + 2], 40)
                y_parab = _fit_parabola_3pts(xn[i], xn[i + 1], xn[i + 2], hn[i], hn[i + 1], hn[i + 2], x_dense)
                y_parab = np.maximum(y_parab, 0.0)
                ax.fill_between(x_dense, 0, y_parab, color=color, alpha=0.22)
                ax.plot(x_dense, y_parab, color=color, lw=1.2)
                ax.axvline(xn[i], color=color, alpha=0.35, lw=0.7)
            ax.axvline(xn[-1], color=color, alpha=0.35, lw=0.7)
            ax.plot(xn, hn, "o", color=color, markersize=3.5 if n == 10 else 1.8, label=f"Aproksimasi Simp = {res['area']:,.1f} px^2")

        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.5)
        if r == 1:
            ax.set_xlabel("Koordinat x (piksel)")
        if c == 0:
            ax.set_ylabel("Tinggi Irisan h(x) (piksel)")

    fig.suptitle("Visualisasi Pias Integrasi Numerik: Garis Lurus (Trapezoida) vs Parabola (Simpson 1/3)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_analytical_convergence_loglog(val_res: dict, out_path: str) -> None:
    """Plot kurva galat log-log pada fungsi kontinu analitik untuk membuktikan O(h^2) vs O(h^4)."""
    rows = val_res["rows"]
    ns = np.array([r["n"] for r in rows], dtype=np.float64)
    err_trap = np.array([max(r["trap_abs_err"], 1e-12) for r in rows], dtype=np.float64)
    err_simp = np.array([max(r["simp_abs_err"], 1e-12) for r in rows], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.loglog(ns, err_trap, "o-", color="#2980B9", lw=2.2, markersize=7,
              label=f"Trapezoida Komposit (Orde empiris = {val_res['order_trapezoid']:.2f}, teori = 2.00)")
    ax.loglog(ns, err_simp, "s-", color="#C0392B", lw=2.2, markersize=7,
              label=f"Simpson 1/3 Komposit (Orde empiris = {val_res['order_simpson']:.2f}, teori = 4.00)")

    # Garis referensi kemiringan teoritis O(n^-2) dan O(n^-4)
    ref_n2 = err_trap[0] * (ns[0] / ns) ** 2
    ref_n4 = err_simp[0] * (ns[0] / ns) ** 4
    ax.loglog(ns, ref_n2, "--", color="#5DADE2", alpha=0.8, lw=1.3, label="Referensi Kemiringan O(n^-2)")
    ax.loglog(ns, ref_n4, "--", color="#E6B0AA", alpha=0.9, lw=1.3, label="Referensi Kemiringan O(n^-4)")

    ax.set_title("Validasi Teoritis Laju Konvergensi Galat pada Kurva Daun Kontinu (Skala Log-Log)")
    ax.set_xlabel("Jumlah Pias Integrasi (n)")
    ax.set_ylabel("Galat Absolut |A_numerik - A_analitik| (piksel^2)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_digital_convergence(exp_results: list[dict], out_path: str) -> None:
    """Plot konvergensi galat relatif (%) dan perbandingan luas terhadap ground truth pada citra digital."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4))
    colors = ["#1E8449", "#D35400", "#2874A6"]

    for idx, exp in enumerate(exp_results):
        rows = exp["rows"]
        ns = np.array([r["n"] for r in rows], dtype=np.float64)
        rel_trap = np.array([max(r["trap_rel_err_pct"], 1e-6) for r in rows], dtype=np.float64)
        rel_simp = np.array([max(r["simp_rel_err_pct"], 1e-6) for r in rows], dtype=np.float64)
        col = colors[idx % len(colors)]

        ax1.loglog(ns, rel_trap, "o--", color=col, alpha=0.85, lw=1.7, label=f"{exp['object_name']} (Trap)")
        ax1.loglog(ns, rel_simp, "s-", color=col, lw=2.1, label=f"{exp['object_name']} (Simpson)")

    ax1.set_title("Penurunan Galat Relatif (%) pada Citra Digital (Log-Log)")
    ax1.set_xlabel("Jumlah Pias (n)")
    ax1.set_ylabel("Galat Relatif (%)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8)

    # Panel kanan: konvergensi estimasi luas untuk objek utama
    main_exp = exp_results[0]
    ns_m = [r["n"] for r in main_exp["rows"]]
    trap_areas = [r["trap_area_px"] for r in main_exp["rows"]]
    simp_areas = [r["simp_area_px"] for r in main_exp["rows"]]
    exact_px = main_exp["exact_area_px"]

    ax2.plot(ns_m, trap_areas, "o--", color="#2980B9", lw=2.0, label="Trapezoida")
    ax2.plot(ns_m, simp_areas, "s-", color="#C0392B", lw=2.0, label="Simpson 1/3")
    ax2.axhline(exact_px, color="#1E8449", ls=":", lw=2.2, label=f"Ground Truth = {exact_px:,.0f} px^2")
    ax2.set_xscale("log")
    ax2.set_title(f"Konvergensi Nilai Luas: {main_exp['object_name']}")
    ax2.set_xlabel("Jumlah Pias (n, skala log)")
    ax2.set_ylabel("Estimasi Luas (piksel^2)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_multi_object_comparison(
    obj_records: list[dict], lake_env_vs_seg: dict, out_path: str
) -> None:
    """Visualisasi perbandingan 3 objek uji plus dampak metode multi-segmen pada danau cekung."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))

    for i, rec in enumerate(obj_records[:3]):
        r, c = divmod(i, 2)
        ax = axes[r, c]
        ax.imshow(rec["pre_res"]["rgb"])
        prof = rec["profiles"]
        ax.plot(prof["x_cols"], prof["y_top_edge"], color="#E74C3C", lw=1.6, label="y_atas")
        bot_col = "#F1C40F" if rec.get("key") == "danau_cekung" else "#2980B9"
        ax.plot(prof["x_cols"], prof["y_bot_edge"], color=bot_col, lw=1.6, label="y_bawah")
        area_txt = f"Exact: {rec['exact_px']:,} px^2"
        if rec.get("exact_cm2") is not None:
            area_txt += f" ({rec['exact_cm2']:.2f} cm^2)"
        ax.set_title(f"{rec['label']}\n{area_txt}", fontsize=10.5)
        ax.set_xlabel("x (piksel)")
        ax.set_ylabel("y (piksel)")

    # Panel ke-4: perbandingan error envelope tunggal vs multi-segmen pada danau cekung
    ax4 = axes[1, 1]
    labels = ["Ground Truth\n(Piksel Putih)", "Simpson n=200\n(Multi-Segmen h_seg)", "Simpson n=200\n(Selubung Luar h_env)"]
    vals = [
        lake_env_vs_seg["exact_px"],
        lake_env_vs_seg["seg_simp_200"],
        lake_env_vs_seg["env_simp_200"],
    ]
    bar_colors = ["#1E8449", "#2980B9", "#C0392B"]
    bars = ax4.bar(labels, vals, color=bar_colors, width=0.55, edgecolor="#1B2631")
    for bar, v in zip(bars, vals):
        err_pct = abs(v - lake_env_vs_seg["exact_px"]) / lake_env_vs_seg["exact_px"] * 100.0
        ax4.text(bar.get_x() + bar.get_width() / 2.0, v + max(vals) * 0.02,
                 f"{v:,.0f} px^2\n(Galat {err_pct:.3f}%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax4.set_ylim(0, max(vals) * 1.18)
    ax4.set_title("Penanganan Objek Cekung (Danau): Multi-Segmen vs Selubung Tunggal")
    ax4.set_ylabel("Luas Area (piksel^2)")
    ax4.grid(axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("Evaluasi Multi-Objek dan Keunggulan Ekstraksi Multi-Segmen", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_runtime_vs_accuracy(exp_main: dict, out_path: str) -> None:
    """Plot perbandingan waktu eksekusi (ms) vs galat relatif (%) kedua metode."""
    rows = exp_main["rows"]
    ns = [str(r["n"]) for r in rows]
    x = np.arange(len(ns))
    width = 0.36

    t_trap = [r["trap_time_ms"] for r in rows]
    t_simp = [r["simp_time_ms"] for r in rows]
    e_trap = [r["trap_rel_err_pct"] for r in rows]
    e_simp = [r["simp_rel_err_pct"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    ax1.bar(x - width / 2, t_trap, width, label="Trapezoida", color="#3498DB")
    ax1.bar(x + width / 2, t_simp, width, label="Simpson 1/3", color="#E74C3C")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ns)
    ax1.set_title("Perbandingan Waktu Komputasi Rata-rata")
    ax1.set_xlabel("Jumlah Pias (n)")
    ax1.set_ylabel("Waktu Eksekusi (ms)")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend()

    ax2.plot(ns, e_trap, "o--", color="#2980B9", lw=2.0, label="Galat Relatif Trapezoida (%)")
    ax2.plot(ns, e_simp, "s-", color="#C0392B", lw=2.0, label="Galat Relatif Simpson 1/3 (%)")
    ax2.set_title(f"Perbandingan Galat Relatif (%) — {exp_main['object_name']}")
    ax2.set_xlabel("Jumlah Pias (n)")
    ax2.set_ylabel("Galat Relatif (%)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_report_figures(
    fig_dir: str,
    obj_records: list[dict],
    val_res: dict,
    exp_results: list[dict],
    lake_env_vs_seg: dict,
) -> dict[str, str]:
    """Menghasilkan seluruh 8 gambar laporan dan mengembalikan kamus path file."""
    os.makedirs(fig_dir, exist_ok=True)
    paths = {
        "flowchart": os.path.join(fig_dir, "fig01_flowchart_alur_program.png"),
        "segmentation": os.path.join(fig_dir, "fig02_pipeline_segmentasi_daun.png"),
        "contour": os.path.join(fig_dir, "fig03_ekstraksi_kontur_dan_irisan.png"),
        "strips": os.path.join(fig_dir, "fig04_pias_trapezoida_vs_simpson_n10_n50.png"),
        "analytical_conv": os.path.join(fig_dir, "fig05_validasi_konvergensi_analitik_loglog.png"),
        "digital_conv": os.path.join(fig_dir, "fig06_konvergensi_citra_digital_loglog.png"),
        "multi_obj": os.path.join(fig_dir, "fig07_perbandingan_multi_objek_danau_cekung.png"),
        "runtime": os.path.join(fig_dir, "fig08_waktu_komputasi_dan_akurasi.png"),
    }

    main_rec = obj_records[0]
    plot_flowchart_pipeline(paths["flowchart"])
    plot_segmentation_pipeline(main_rec["pre_res"], main_rec["profiles"], main_rec["label"], paths["segmentation"])
    plot_contour_and_height_profile(main_rec["pre_res"], main_rec["profiles"], main_rec["label"], paths["contour"])
    plot_strips_comparison(main_rec["profiles"], paths["strips"])
    plot_analytical_convergence_loglog(val_res, paths["analytical_conv"])
    plot_digital_convergence(exp_results, paths["digital_conv"])
    plot_multi_object_comparison(obj_records, lake_env_vs_seg, paths["multi_obj"])
    plot_runtime_vs_accuracy(exp_results[0], paths["runtime"])

    return paths
