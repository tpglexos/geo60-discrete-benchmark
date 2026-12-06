#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_visual_demo.py
===================
Auditoría automatizada anti-fuga de IP y validación de la demo visual V2
autocontenida y gráficos SVG en geo60_visual_staging/.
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
            "l1_lut_speedup.svg": ["810", "4,943", "12.69 ms", "6.80 ms", "2.55 ms", "1.90 ms", "48.8 MiB", "195.3 MiB", "38.4 ns"],
            "invariance_comparison.svg": ["88.1%", "75.0%", "91.7%", "79.4%", "0.0%", "87.8%", "12.2%"],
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

    def test_b_demo_html_v8_live_l1_verifier_real_pca_dft_and_rival_512b(self) -> None:
        html_path = STAGING_DIR / "demo.html"
        index_path = STAGING_DIR / "index.html"
        self.assertTrue(html_path.is_file(), "Falta demo.html")
        self.assertTrue(index_path.is_file(), "Falta index.html en la raíz")
        html = html_path.read_text(encoding="utf-8")
        index_html = index_path.read_text(encoding="utf-8")
        self.assertEqual(html, index_html, "index.html debe estar sincronizado byte a byte con demo.html")

        for marker in (
            "Tomás Perez Gorojovsky",
            "https://doi.org/10.5281/zenodo.24899324",
            # Payloads reales Base64 + verificador L1 circular Z_240 en vivo en JS
            "GEO60_REAL_NPZ_B64",
            "evalCatalogB64",
            "heldoutCatalogB64",
            "decodeBase64ToUint8",
            "function z240CircularL1Dist(",
            "function runLiveL1Verifier(",
            "liveQuerySelect",
            "liveRankBody",
            # Cálculos matemáticos reales en JS (DFT 1D + PCA 2x2)
            "function computeRealContourDFT(",
            "function computeRealPCAFromMask(",
            "CÁLCULO LIVE EN JS",
            "MÉTRICA IMPORTADA DE SUITE",
            # Rival fuerte Fourier Multi-Contour (512 B) + Held-Out Organic (24 formas)
            "Fourier Multi-Contour + Holes (512 B)",
            "0.8222",
            "0.9444",
            "0.9833",
            "Held-Out Organic",
            "24 formas",
            # Etiqueta explícita de interpolación lineal en sonda morfológica
            "Curva interpolada linealmente entre 4 checkpoints medidos en suite (k = 9, 25, 45, 75 px)",
            # Controles topológicos y angulares 17°/23°/30°/72° + tarjetas DRAM honestas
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
            # Pestaña 2 (C12 deriva cero + Spectre encastrado)
            "driftChartCanvas",
            "spectreCanvas",
            "buildExactSpectreHierarchy",
            "6.231e-8",
        ):
            self.assertIn(marker, html, f"Falta marcador V8 '{marker}' en demo.html")

        # Titular legacy y estado vacío inicial eliminados
        self.assertNotIn("Huecos: 0.0000 R@1 · 0.5000 AUC", html)
        self.assertNotIn("Calculando...", html)

        # Arranque inmediato garantizado en DOMContentLoaded -> runLiveL1Verifier()
        dom_match = re.search(
            r"addEventListener\(\s*['\"]DOMContentLoaded['\"]\s*,\s*\(\)\s*=>\s*\{([^}]+)\}\s*\)",
            html,
            flags=re.S,
        )
        self.assertIsNotNone(dom_match, "Falta listener DOMContentLoaded en demo.html")
        self.assertIn("runLiveL1Verifier()", dom_match.group(1), "DOMContentLoaded debe invocar runLiveL1Verifier()")

        # Cero scripts/hojas de estilo externas, cero CDN (solo enlace explícito al DOI Zenodo)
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
        self.assertEqual(leaks, [], f"Se detectaron fugas de IP privada: {leaks}")


if __name__ == "__main__":
    unittest.main()
