"""Pengujian unit untuk memverifikasi kebenaran matematis algoritma from scratch."""

import os
import sys
import unittest
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.numerical_integration import trapezoid_composite, simpson_1_3_composite, integrate_profile
from src.contour_extraction import pixel_to_cm2, compute_exact_pixel_area
from src.error_analysis import analytical_leaf_exact_area, analytical_leaf_height


class TestNumericalIntegration(unittest.TestCase):
    def test_trapezoid_exact_for_linear_function(self):
        # f(x) = 3x + 2 pada [0, 4] -> integral eksak = [1.5x^2 + 2x]_0^4 = 32.0
        res = integrate_profile(0.0, 4.0, n=4, method="trapezoid", height_source=lambda x: 3.0 * x + 2.0)
        self.assertAlmostEqual(res["area"], 32.0, places=10)

    def test_simpson_exact_for_cubic_polynomial(self):
        # f(x) = x^3 - 2x^2 + 5 pada [0, 3] -> integral = [x^4/4 - 2x^3/3 + 5x]_0^3 = 20.25 - 18 + 15 = 17.25
        res = integrate_profile(0.0, 3.0, n=4, method="simpson", height_source=lambda x: x**3 - 2.0 * x**2 + 5.0)
        self.assertAlmostEqual(res["area"], 17.25, places=10)

    def test_simpson_rejects_odd_n(self):
        h = np.array([0.0, 1.0, 2.0, 1.0])  # n = 3 (ganjil)
        with self.assertRaises(ValueError):
            simpson_1_3_composite(h, dx=1.0)

    def test_trapezoid_rejects_zero_dx(self):
        with self.assertRaises(ValueError):
            trapezoid_composite(np.array([1.0, 2.0]), dx=0.0)

    def test_analytical_leaf_convergence(self):
        exact = analytical_leaf_exact_area(0.0, 100.0, 50.0)
        fn = lambda x: analytical_leaf_height(x, 0.0, 100.0, 50.0)
        r_trap = integrate_profile(0.0, 100.0, 100, "trapezoid", fn)["area"]
        r_simp = integrate_profile(0.0, 100.0, 100, "simpson", fn)["area"]
        self.assertLess(abs(r_simp - exact), abs(r_trap - exact))
        self.assertLess(abs(r_simp - exact) / exact, 1e-6)

    def test_pixel_to_cm2_and_exact_area(self):
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[2:7, 1:5] = 1  # 5 * 4 = 20 px
        area_px = compute_exact_pixel_area(mask)
        self.assertEqual(area_px, 20)
        # 50 px = 1 cm -> 1 px^2 = (1/50)^2 cm^2 = 0.0004 cm^2 -> 20 px = 0.008 cm^2
        self.assertAlmostEqual(pixel_to_cm2(area_px, 1.0, 50.0), 0.008, places=10)


if __name__ == "__main__":
    unittest.main()
