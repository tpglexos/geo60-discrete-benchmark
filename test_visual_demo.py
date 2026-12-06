#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_visual_demo.py
===================
Auditoría automatizada anti-fuga de IP y validación de la demo visual V2
autocontenida y gráficos SVG en geo60_visual_staging/.
"""

from __future__ import annotations

import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

STAGING_DIR = Path(__file__).resolve().parent
ASSETS_DIR = STAGING_DIR / "assets"

_FORBIDDEN_PARTS = [
    ("lexicon", "_core"),
    ("mcp", "_sandbox"),
    ("orq", "_system"),
    ("braille_studio", "_bridge"),
    ("pty", "_blitzer"),
    ("layer_z", "_decomposer"),
    ("prepress_vector", "_ingest"),
    ("sqlite", "_store"),
    ("/home", "/tom"),
    ("orq", "_GPU"),
]
FORBIDDEN_TOKENS = [a + b for a, b in _FORBIDDEN_PARTS]


class TestGeo60VisualStagingV2(unittest.TestCase):
    def test_a_svg_charts_are_valid_xml_with_positive_dimensions(self) -> None:
        expected_metrics = {
            "cache_wall_n3_n6.svg": ["559", "272,791", "32 KiB", "512 KiB", "4.64 MB", "29.84 MB"],
            "l1_lut_speedup.svg": ["810", "4,943", "76.8 ms", "15.1 ms", "48.8 MB", "195.3 MB"],
            "invariance_comparison.svg": ["98.4%", "29.7%", "100.0%", "73.3%", "23.3%"],
        }
        for fname, markers in expected_metrics.items():
            svg_path = ASSETS_DIR / fname
            self.assertTrue(svg_path.is_file(), f"Falta gráfico SVG: {svg_path}")
            content = svg_path.read_text(encoding="utf-8")
            root = ET.fromstring(content)
            self.assertTrue(root.tag.endswith("svg"), f"Raíz XML inválida en {fname}")
            self.assertGreater(float(root.attrib.get("width", "0")), 0.0)
            self.assertGreater(float(root.attrib.get("height", "0")), 0.0)
            for marker in markers:
                self.assertIn(marker, content, f"Falta métrica '{marker}' en {fname}")

    def test_b_demo_html_v2_self_contained_duel_and_interlocking_spectre(self) -> None:
        html_path = STAGING_DIR / "demo.html"
        self.assertTrue(html_path.is_file(), "Falta demo.html")
        html = html_path.read_text(encoding="utf-8")

        for marker in (
            "Tomás Perez Gorojovsky",
            "opencvCanvas",
            "numpyCanvas",
            "geo60Canvas",
            "radialCanvas",
            "driftChartCanvas",
            "spectreCanvas",
            "buildExactSpectreHierarchy",
            "6.231e-8",
            "23.3%",
            "32.8%",
            "29.7%",
            "+13.47",
        ):
            self.assertIn(marker, html, f"Falta marcador V2 '{marker}' en demo.html")

        # Cero dependencias externas, cero CDN, cero <script src=...>
        self.assertIsNone(re.search(r"<script[^>]+src\s*=", html, flags=re.IGNORECASE))
        self.assertIsNone(re.search(r"<link[^>]+href\s*=", html, flags=re.IGNORECASE))
        self.assertNotIn("http://", html.lower())
        self.assertNotIn("https://", html.lower())
        self.assertNotIn("//cdn", html.lower())

    def test_c_zero_private_module_or_path_leaks_across_staging_dir(self) -> None:
        scanned = 0
        leaks = []
        for path in sorted(STAGING_DIR.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            scanned += 1
            for token in FORBIDDEN_TOKENS:
                if token in text:
                    leaks.append((str(path.relative_to(STAGING_DIR)), token))
        self.assertGreaterEqual(scanned, 6)
        self.assertEqual(leaks, [], f"Se detectaron fugas de IP privada: {leaks}")


if __name__ == "__main__":
    unittest.main()
