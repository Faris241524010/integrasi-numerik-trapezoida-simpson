"""Paket utama implementasi integrasi numerik Trapezoida dan Simpson 1/3."""

from .preprocessing import (
    load_image_rgb,
    rgb_to_grayscale,
    compute_excess_green,
    otsu_threshold_from_scratch,
    binary_majority_filter,
    extract_largest_component_and_scale,
    preprocess_image,
)
from .contour_extraction import (
    extract_bounding_interval,
    extract_boundary_profiles,
    compute_exact_pixel_area,
    pixel_to_cm2,
)
from .numerical_integration import (
    trapezoid_composite,
    simpson_1_3_composite,
    sample_profile_uniform,
    integrate_profile,
)
from .error_analysis import (
    compute_error_metrics,
    estimate_convergence_order,
    analytical_leaf_height,
    analytical_leaf_exact_area,
    run_analytical_validation,
    run_partition_experiment,
)
from .visualization import generate_all_report_figures

__all__ = [
    "load_image_rgb",
    "rgb_to_grayscale",
    "compute_excess_green",
    "otsu_threshold_from_scratch",
    "binary_majority_filter",
    "extract_largest_component_and_scale",
    "preprocess_image",
    "extract_bounding_interval",
    "extract_boundary_profiles",
    "compute_exact_pixel_area",
    "pixel_to_cm2",
    "trapezoid_composite",
    "simpson_1_3_composite",
    "sample_profile_uniform",
    "integrate_profile",
    "compute_error_metrics",
    "estimate_convergence_order",
    "analytical_leaf_height",
    "analytical_leaf_exact_area",
    "run_analytical_validation",
    "run_partition_experiment",
    "generate_all_report_figures",
]
