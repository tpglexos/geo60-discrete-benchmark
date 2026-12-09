#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_visual_demo.py
===================
Automated IP anti-leak audit and validation of the self-contained HTML5 demo
(demo.html / index.html) and English v2 SVG charts in geo60_public_bench/.
"""

from __future__ import annotations

import base64
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

STAGING_DIR = Path(__file__).resolve().parent
ASSETS_DIR = STAGING_DIR / "assets"

_FORBIDDEN_TOKENS_B64 = (
    "bGV4aWNvbl9jb3Jl",
    "bWNwX3NhbmRib3g=",
    "b3JxX3N5c3RlbQ==",
    "YnJhaWxsZV9zdHVkaW9fYnJpZGdl",
    "cHR5X2JsaXR6ZXI=",
    "YmxpdHplcg==",
    "ejI0MF9hdngyX2JsaXR6ZXI=",
    "bGF5ZXJfel9kZWNvbXBvc2Vy",
    "cHJlcHJlc3NfdmVjdG9yX2luZ2VzdA==",
    "c3FsaXRlX3N0b3Jl",
    "L2hvbWUvdG9t",
    "b3JxX0dQVQ==",
)
FORBIDDEN_TOKENS = [base64.b64decode(tok).decode("utf-8") for tok in _FORBIDDEN_TOKENS_B64]


class TestGeo60VisualStagingV2(unittest.TestCase):
    def test_a_svg_charts_are_valid_xml_with_positive_dimensions(self) -> None:
        expected_metrics = {
            "cache_wall_n3_n6.svg": ["559", "272,791", "32 KiB", "512 KiB", "4.64 MB", "29.84 MB"],
            "l1_lut_speedup.svg": ["810", "4,943", "1.06 ms", "2.22 ms", "0.93 ms", "3.45 ms", "24.4 MiB", "941 QPS", "N=200k"],
            "invariance_comparison.svg": ["94.4", "87.5", "100.0", "98.3", "92.5", "93.1", "sq_solid"],
            "mpeg7_benchmark.svg": ["MPEG-7", "66.0%", "91.1%", "71.4%", "38.9%", "0.9936", "1.14%"],
            "occlusion_curve.svg": ["56.9%", "29.9%", "14.6%", "18.8%", "Fourier 2D i8", "TIE vs FMC"],
            "pareto_frontier.svg": ["Pareto Frontier", "F2D i8 (64 B)", "Geo60 K16", "17.1 ns/cmp", "0.975 Flat-NN@16"],
            "z240_circle_comparison.svg": ["Z_240", "240 bins", "256 bins", "30° = 20", "45° = 30", "72° = 48"],
        }
        for fname, markers in expected_metrics.items():
            svg_path = ASSETS_DIR / fname
            self.assertTrue(svg_path.is_file(), f"Missing SVG chart: {svg_path}")
            content = svg_path.read_text(encoding="utf-8")
            root = ET.fromstring(content)
            self.assertTrue(root.tag.endswith("svg"), f"Invalid XML root in {fname}")
            self.assertGreater(float(root.attrib.get("width", "0")), 0.0)
            self.assertGreater(float(root.attrib.get("height", "0")), 0.0)
            for marker in markers:
                self.assertIn(marker, content, f"Missing metric '{marker}' in {fname}")

    def test_b_demo_html_v8_live_l1_verifier_real_pca_dft_and_rival_512b(self) -> None:
        html_path = STAGING_DIR / "demo.html"
        index_path = STAGING_DIR / "index.html"
        self.assertTrue(html_path.is_file(), "Missing demo.html")
        self.assertTrue(index_path.is_file(), "Missing root index.html")
        html = html_path.read_text(encoding="utf-8")
        index_html = index_path.read_text(encoding="utf-8")
        self.assertEqual(html, index_html, "index.html must match demo.html byte-for-byte")

        for marker in (
            "Tomás Perez Gorojovsky",
            "https://doi.org/10.5281/zenodo.24899324",
            # Real Base64 payloads + live Z_240 circular L1 verifier in JS
            "GEO60_REAL_NPZ_B64",
            "evalCatalogB64",
            "heldoutCatalogB64",
            "decodeBase64ToUint8",
            "function z240CircularL1Dist(",
            "function runLiveL1Verifier(",
            "liveQuerySelect",
            "liveRankBody",
            # Real JS math (1D DFT + 2x2 PCA)
            "function computeRealContourDFT(",
            "function computeRealPCAFromMask(",
            "LIVE JS COMPUTATION",
            "IMPORTED SUITE METRIC",
            # Strong baseline Fourier Multi-Contour (512 B) + Geo60 v3 Dual-Plane + Held-Out Organic (24 shapes)
            "Fourier Multi-Contour + Holes (512 B)",
            "liveSearchMode",
            "plane0Canvas",
            "plane1Canvas",
            "dualPlaneFunnelStatus",
            "0.8222",
            "0.8333",
            "0.9444",
            "0.9833",
            "1,125 QPS",
            "24.42 MiB",
            "Held-Out Organic",
            "24 shapes",
            # Explicit linear interpolation label on morphological probe
            "Linearly interpolated across 4 audited suite checkpoints (k = 9, 25, 45, 75 px)",
            # Topological and angular controls 17°/23°/30°/72° + honest DRAM cards
            'value="disk"',
            'value="annulus_1hole"',
            'value="plate_2holes"',
            'value="plate_3holes"',
            'value="star_5_solid"',
            "setAnglePreset(17)",
            "setAnglePreset(23)",
            "setAnglePreset(30)",
            "setAnglePreset(72)",
            "morphSlider",
            "48.83 MiB",
            "195.31 MiB",
            "38.4 ns",
            "50.9 ns",
            "1.90 ms",
            "6.80 ms",
            # Tab 2 (C12 zero drift + Spectre edge-to-edge tiling)
            "driftChartCanvas",
            "spectreCanvas",
            "buildExactSpectreHierarchy",
            "6.231e-8",
        ):
            self.assertIn(marker, html, f"Missing marker '{marker}' in demo.html")

        # Legacy empty/stale strings absent
        self.assertNotIn("Huecos: 0.0000 R@1 · 0.5000 AUC", html)
        self.assertNotIn("Calculando...", html)

        # Immediate boot guaranteed on DOMContentLoaded -> runLiveL1Verifier()
        dom_match = re.search(
            r"addEventListener\(\s*['\"]DOMContentLoaded['\"]\s*,\s*\(\)\s*=>\s*\{([^}]+)\}\s*\)",
            html,
            flags=re.S,
        )
        self.assertIsNotNone(dom_match, "Missing DOMContentLoaded listener in demo.html")
        self.assertIn("runLiveL1Verifier()", dom_match.group(1), "DOMContentLoaded must invoke runLiveL1Verifier()")

        # Zero external scripts/stylesheets, zero CDNs (only explicit Zenodo DOI link)
        self.assertIsNone(re.search(r"<script[^>]+src\s*=", html, flags=re.IGNORECASE))
        self.assertIsNone(re.search(r"<link[^>]+href\s*=", html, flags=re.IGNORECASE))
        self.assertNotIn("http://", html.lower())
        self.assertNotIn("//cdn", html.lower())
        https_urls = re.findall(r"https://[^\s\"'<>]+", html, flags=re.IGNORECASE)
        self.assertEqual(https_urls, ["https://doi.org/10.5281/zenodo.24899324"])

    def test_c_zero_private_module_or_path_leaks_across_staging_dir(self) -> None:
        scanned = 0
        leaks = []
        for path in sorted(STAGING_DIR.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
            scanned += 1
            for token in FORBIDDEN_TOKENS:
                if token.lower() in text:
                    leaks.append((str(path.relative_to(STAGING_DIR)), token))
        self.assertGreaterEqual(scanned, 7)
        self.assertEqual(leaks, [], f"Private IP leaks detected: {leaks}")


if __name__ == "__main__":
    unittest.main()
