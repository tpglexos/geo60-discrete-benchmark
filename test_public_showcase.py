#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_public_showcase.py
=======================
Auditoría automática anti-fuga de propiedad intelectual, portabilidad sin
dependencias privadas y verificación numérica del paquete público Geo60.
"""

from __future__ import annotations

import ast
import base64
import math
import sys
import unittest
import zipfile
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

import run_reproducible_bench as bench

PUBLIC_ROOT = Path(__file__).resolve().parent

# Patrones privados prohibidos codificados en Base64 para evitar auto-coincidencias literales
_FORBIDDEN_TOKENS_B64: Tuple[str, ...] = (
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

_ALLOWED_THIRD_PARTY = {"numpy", "cv2"}
_ALLOWED_LOCAL = {"run_reproducible_bench", "test_public_showcase", "generate_distractors_50k"}


def _decode_forbidden_tokens() -> List[str]:
    return [base64.b64decode(tok).decode("utf-8") for tok in _FORBIDDEN_TOKENS_B64]


def _iter_public_files() -> List[Path]:
    files: List[Path] = []
    for p in sorted(PUBLIC_ROOT.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        files.append(p)
    return files


def _check_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Valor no finito {obj!r} en {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")


class TestPublicShowcaseAntiLeakAndPortability(unittest.TestCase):
    """Verifica 0 fugas de IP (AST + texto), estructura minimalista y ejecución aislada."""

    def test_required_minimal_structure_and_authorship(self) -> None:
        required = {
            "LICENSE",
            "README.md",
            "NOTICE.md",
            "requirements.txt",
            "run_reproducible_bench.py",
            "avx2_bandwidth_bench.c",
            "VERIFIED_GEO60_AUDIT.md",
            "test_public_showcase.py",
            "demo.html",
            "index.html",
            "geo60_eval_signatures.npz",
            "geo60_heldout_signatures.npz",
        }
        present = {p.name for p in _iter_public_files()}
        self.assertTrue(required.issubset(present), f"Faltan archivos: {required - present}")

        readme = (PUBLIC_ROOT / "README.md").read_text(encoding="utf-8")
        notice = (PUBLIC_ROOT / "NOTICE.md").read_text(encoding="utf-8")
        audit = (PUBLIC_ROOT / "VERIFIED_GEO60_AUDIT.md").read_text(encoding="utf-8")
        lic = (PUBLIC_ROOT / "LICENSE").read_text(encoding="utf-8")
        bench_src = (PUBLIC_ROOT / "run_reproducible_bench.py").read_text(encoding="utf-8")

        self.assertIn("Tomás Perez Gorojovsky", readme)
        self.assertIn("Tomás Perez Gorojovsky", notice)
        self.assertIn("MIT License", lic)
        self.assertIn("be942efb79617ce972eb4f0f7d9ebbc45577f2ca59a1f002cadf2ef745aec454", audit)
        self.assertNotIn("audited_geo60_ref", bench_src, "No debe existir diccionario fijo audited_geo60_ref")

    def test_ast_imports_strictly_self_contained(self) -> None:
        stdlib_names = set(getattr(sys, "stdlib_module_names", set())) | set(sys.builtin_module_names)
        forbidden = [t.lower() for t in _decode_forbidden_tokens()]

        for py_file in _iter_public_files():
            if py_file.suffix != ".py":
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                imported: List[str] = []
                if isinstance(node, ast.Import):
                    imported = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imported = [node.module]
                for mod in imported:
                    root_mod = mod.split(".", 1)[0]
                    for bad in forbidden:
                        self.assertNotIn(
                            bad,
                            mod.lower(),
                            f"Import privado prohibido '{mod}' en {py_file.name}",
                        )
                    self.assertIn(
                        root_mod,
                        stdlib_names | _ALLOWED_THIRD_PARTY | _ALLOWED_LOCAL,
                        f"Dependencia externa no permitida '{mod}' en {py_file.name}",
                    )

    def test_full_text_anti_leak_zero_matches(self) -> None:
        forbidden = _decode_forbidden_tokens()
        hits: List[Tuple[str, str]] = []
        for fpath in _iter_public_files():
            if fpath.suffix == ".npz":
                with zipfile.ZipFile(fpath, "r") as zf:
                    for member in zf.namelist():
                        raw_member = member.lower() + "\n" + zf.read(member).decode("latin-1", errors="ignore").lower()
                        for tok in forbidden:
                            if tok.lower() in raw_member:
                                hits.append((f"{fpath.name}:{member}", tok))
                continue
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            low = text.lower()
            for tok in forbidden:
                if tok.lower() in low:
                    hits.append((fpath.name, tok))
        self.assertEqual(hits, [], f"Fugas de IP o rutas locales detectadas: {hits}")

    def test_mpeg7_npz_integrity(self) -> None:
        mpeg7_path = PUBLIC_ROOT / "data" / "mpeg7_geo60_v3.npz"
        self.assertTrue(mpeg7_path.is_file(), f"Missing MPEG-7 pre-encoded archive: {mpeg7_path}")
        with np.load(mpeg7_path, allow_pickle=False) as z:
            self.assertEqual(set(z.files), {"descriptors", "labels", "class_names", "filenames"})
            descs = z["descriptors"]
            labels = z["labels"]
            class_names = z["class_names"]
            filenames = z["filenames"]
        self.assertEqual(descs.shape, (1400, 1024))
        self.assertEqual(descs.dtype, np.uint8)
        self.assertGreaterEqual(int(descs.min()), 0)
        self.assertLessEqual(int(descs.max()), 239)
        self.assertEqual(labels.shape, (1400,))
        self.assertEqual(len(class_names), 70)
        self.assertEqual(len(filenames), 1400)
        uniq, cnts = np.unique(labels, return_counts=True)
        self.assertEqual(len(uniq), 70)
        self.assertTrue(np.all(cnts == 20), "Each of the 70 MPEG-7 classes must have exactly 20 instances")

    def test_kimia_npz_integrity(self) -> None:
        kimia_path = PUBLIC_ROOT / "data" / "kimia_geo60_v4.npz"
        self.assertTrue(kimia_path.is_file(), f"Missing Kimia-99 zero-shot archive: {kimia_path}")
        with np.load(kimia_path, allow_pickle=False) as z:
            self.assertEqual(set(z.files), {"descriptors", "labels", "class_names", "filenames"})
            descs = z["descriptors"]
            labels = z["labels"]
            class_names = z["class_names"]
            filenames = z["filenames"]
        self.assertEqual(descs.shape, (99, 512))
        self.assertEqual(descs.dtype, np.uint8)
        self.assertGreaterEqual(int(descs.min()), 0)
        self.assertLessEqual(int(descs.max()), 239)
        self.assertEqual(labels.shape, (99,))
        self.assertEqual(len(class_names), 9)
        self.assertEqual(len(filenames), 99)
        uniq, cnts = np.unique(labels, return_counts=True)
        self.assertEqual(len(uniq), 9)
        self.assertTrue(np.all(cnts == 11), "Each of the 9 Kimia-99 classes must have exactly 11 instances")

    def test_z12_exact_closure_and_lut256_equivalence(self) -> None:
        # Cierre exacto de Tile(1,1) en Z[zeta_12]
        acc = bench.Z12Point(0, 0, 0, 0)
        for d in bench.TILE_1_1_DIRS:
            acc = acc + bench.Z12_UNITS[d]
        self.assertEqual(acc, bench.Z12Point(0, 0, 0, 0))

        # Equivalencia exhaustiva bit a bit LUT[256] vs branchless vs % m en Z_60 y Z_240
        self.assertEqual(bench.LUT_MOD_60.nbytes, 256)
        self.assertEqual(bench.LUT_MOD_240.nbytes, 256)
        self.assertEqual(bench.LUT_Z240_SCORE_U8.nbytes, 256)
        for m in (60, 240):
            ga, gb = np.meshgrid(np.arange(m, dtype=np.uint8), np.arange(m, dtype=np.uint8), indexing="ij")
            af, bf = ga.ravel(), gb.ravel()
            r_div = bench.mod_add_div(af, bf, m)
            self.assertTrue(np.array_equal(r_div, bench.mod_add_branchless(af, bf, m)))
            self.assertTrue(np.array_equal(r_div, bench.mod_add_lut256(af, bf, m, use_cv2=True)))
            self.assertTrue(np.array_equal(r_div, bench.mod_add_lut256(af, bf, m, use_cv2=False)))

        # Equivalencia exacta de búsqueda en Z_240
        rng = np.random.default_rng(42)
        cat = rng.integers(0, 240, size=(256, 1024), dtype=np.uint8)
        q = rng.integers(0, 240, size=(1024,), dtype=np.uint8)
        ci, qi = cat.astype(np.int32), q.astype(np.int32)
        ref = np.sum(60 - np.minimum((ci - qi) % 240, (qi - ci) % 240), axis=1, dtype=np.int32)
        self.assertTrue(np.array_equal(ref, bench.search_z240_lut256(cat, q, chunk=64)))
        self.assertTrue(np.array_equal(ref, bench.search_z240_branchless_u8(cat, q, chunk=64)))

    def test_reproducible_benchmark_end_to_end_isolated(self) -> None:
        res = bench.run_all(
            seed=42,
            n_drift_steps=12_000,
            generations=(3, 4, 5),
            n_mod_ops=100_000,
            catalog_n=2_000,
        )
        _check_finite(res)

        t1 = res["test_1_zero_drift_and_topology"]
        self.assertEqual(t1["rotation_chain"]["Z12_exact"]["residual_l2"], 0.0)
        self.assertEqual(t1["closed_walk"]["Z12_exact"]["residual_l2"], 0.0)
        self.assertGreater(t1["rotation_chain"]["float32"]["residual_l2"], 0.0)
        self.assertGreater(t1["rotation_chain"]["float64"]["residual_l2"], 0.0)
        self.assertEqual([r["tile_count"] for r in t1["spectre_scaling"]], [559, 4401, 34649])

        t2 = res["test_2_l1_cache_and_search"]
        self.assertEqual(t2["lut_bytes"], 256)
        self.assertEqual(t2["search_50k"]["z240_lut256_l1d"]["ram_savings_vs_f32"], 4.0)
        self.assertIn("dense_int8_1024b_quantized", t2["search_50k"])
        self.assertEqual(
            t2["search_50k"]["dense_int8_1024b_quantized"]["ram_mb"],
            t2["search_50k"]["z240_lut256_l1d"]["ram_mb"],
        )
        self.assertEqual(t2["search_50k"]["dense_int8_1024b_quantized"]["ram_savings_vs_f32"], 4.0)

        t3 = res["test_3_public_baselines"]
        self.assertEqual(t3["catalog_size"], 36)
        self.assertEqual(t3["ci_method"], "cluster_bootstrap_1000")
        self.assertEqual(t3["signatures_source"], "data/geo60_eval_signatures.npz")
        for rkey in ("scale_extreme", "rot_arbitrary", "hard_negatives"):
            self.assertIn(rkey, t3["regimes"])
            self.assertEqual(t3["regimes"][rkey]["query_count"], 360)
            methods = t3["regimes"][rkey]["methods"]
            self.assertIn("Geo60 (Z_240 u8, 1024 B)", methods)
            self.assertIn("Fourier Multi-Contour + Holes (512 B)", methods)
            self.assertIn("Dense 32x32 int8 (1024 B)", methods)
            self.assertIn("Fourier 2D Contour (256 B)", methods)
            self.assertIn("PCA-32x32 f32 (4096 B)", methods)
            for st in methods.values():
                self.assertEqual(st["ci_method"], "cluster_bootstrap_1000")
                self.assertGreaterEqual(st["roc_auc"], 0.0)
                self.assertLessEqual(st["roc_auc"], 1.0)
                self.assertLessEqual(st["ci95_low"], st["recall_at_1"])
                self.assertLessEqual(st["recall_at_1"], st["ci95_high"])
        hn_subs = t3["regimes"]["hard_negatives"]["sub_regimes"]
        self.assertIn("star_vs_polygon", hn_subs)
        self.assertIn("hole_topology", hn_subs)
        self.assertEqual(hn_subs["hole_topology"]["methods"]["Fourier 2D Contour (256 B)"]["recall_at_1"], 0.0)
        self.assertGreater(hn_subs["hole_topology"]["methods"]["Fourier Multi-Contour + Holes (512 B)"]["recall_at_1"], 0.70)
        self.assertGreater(hn_subs["hole_topology"]["methods"]["Geo60 (Z_240 u8, 1024 B)"]["recall_at_1"], 0.70)

        t4 = res["test_4_off_grid_angular_stress"]
        self.assertEqual(t4["z240_angular_step_deg"], 1.5)
        self.assertLessEqual(t4["continuous_sweep_36k_max_err_deg"], 0.75)
        self.assertEqual(t4["combined_stress_query_count"], 360)
        q_angles = t4["key_angle_quantization"]
        self.assertEqual(q_angles["72deg"]["z240_step"], 48)
        self.assertEqual(q_angles["72deg"]["abs_err_deg"], 0.0)
        self.assertTrue(q_angles["72deg"]["exact_phase"])
        self.assertLessEqual(q_angles["17deg"]["abs_err_deg"], 0.75)
        self.assertLessEqual(q_angles["23deg"]["abs_err_deg"], 0.75)
        self.assertEqual(t4["raster_phase_checks"]["star5_c5_72deg_exact_48_steps"]["z240_steps_for_72deg"], 48)
        self.assertGreater(t4["raster_phase_checks"]["star5_c5_72deg_exact_48_steps"]["corr_at_shift_48"], 0.99)
        self.assertIn("Geo60 (Z_240 u8, 1024 B)", t4["combined_stress_methods"])
        self.assertIn("Fourier Multi-Contour + Holes (512 B)", t4["combined_stress_methods"])
        self.assertIn("Dense 32x32 int8 (1024 B)", t4["combined_stress_methods"])
        for st in t4["combined_stress_methods"].values():
            self.assertEqual(st["ci_method"], "cluster_bootstrap_1000")
            self.assertGreaterEqual(st["roc_auc"], 0.0)
            self.assertLessEqual(st["roc_auc"], 1.0)
            self.assertLessEqual(st["ci95_low"], st["recall_at_1"])
            self.assertLessEqual(st["recall_at_1"], st["ci95_high"])
        probe = t4["morphological_hole_closure_probe"]
        self.assertEqual([r["kernel_px"] for r in probe], [9, 25, 45, 75])
        self.assertEqual(probe[0]["geo60_recall_at_1"], 1.0)
        self.assertLess(probe[-1]["geo60_recall_at_1"], 1.0)

        t5 = res["test_5_heldout_organic"]
        self.assertEqual(t5["seed"], 1337)
        self.assertEqual(t5["catalog_size"], 24)
        self.assertEqual(t5["query_count"], 120)
        self.assertEqual(t5["ci_method"], "cluster_bootstrap_1000")
        self.assertEqual(t5["signatures_source"], "data/geo60_heldout_signatures.npz")
        self.assertIn("Geo60 (Z_240 u8, 1024 B)", t5["methods"])
        self.assertIn("Fourier Multi-Contour + Holes (512 B)", t5["methods"])
        self.assertEqual(t5["methods"]["Geo60 (Z_240 u8, 1024 B)"]["n_clusters"], 24)
        self.assertGreaterEqual(t5["methods"]["Geo60 (Z_240 u8, 1024 B)"]["recall_at_1"], 0.95)
        # Verificar tamaño fijo exacto <= 512 B de Fourier Multi-Contour
        sample_mask = bench._build_public_archetypes(256)[1]["mask"]
        self.assertLessEqual(bench._fourier_multicontour_vec(sample_mask).nbytes, 512)

    def test_v41_hardening_hole_free_512b_controls_holm_and_reports(self) -> None:
        """Verifica controles informativos 512 B, Holm-Bonferroni, distractores hole-free y reportes v4.1."""
        import json as _json
        import generate_distractors_50k as gd

        # 1. Controles 512 B exactos (int8, 512 bytes, finitos y deterministas)
        sample_mask = bench._build_public_archetypes(256)[3]["mask"]
        for fn in (
            bench._zernike_512b_int8_vec,
            bench._fourier_ms_weighted_512b_int8_vec,
            bench._fourier_2d_512b_naive_int8_vec,
            bench._fourier_mc_512b_naive_int8_vec,
        ):
            v1 = fn(sample_mask)
            v2 = fn(sample_mask)
            self.assertEqual(v1.shape, (512,))
            self.assertEqual(v1.dtype, np.int8)
            self.assertEqual(v1.nbytes, 512)
            self.assertTrue(np.array_equal(v1, v2))

        # 2. Distractores estrictamente hole-free (euler_number == 1, 0 agujeros internos)
        hf_masks = list(gd.iter_distractor_masks(40, seed=2026, hole_free=True))
        self.assertEqual(len(hf_masks), 40)
        for idx, m in enumerate(hf_masks):
            n_ext, n_holes = gd.count_holes_and_components(m)
            self.assertEqual((n_ext, n_holes), (1, 0), f"Distractor hole-free #{idx} falló euler==1")

        # 3. Corrección paso-descendente Holm-Bonferroni
        hb = bench.holm_bonferroni_adjust([0.001, 0.02, 0.03, 0.20], alpha=0.05)
        self.assertAlmostEqual(hb[0]["p_holm"], 0.004, places=6)
        self.assertTrue(hb[0]["significant_holm"])
        self.assertAlmostEqual(hb[1]["p_holm"], 0.06, places=6)
        self.assertFalse(hb[1]["significant_holm"])
        self.assertAlmostEqual(hb[2]["p_holm"], 0.06, places=6)
        self.assertFalse(hb[2]["significant_holm"])
        self.assertAlmostEqual(hb[3]["p_holm"], 0.20, places=6)

        # 4. Integridad de los reportes reales v4.1 en data/
        p50 = _json.loads((PUBLIC_ROOT / "data" / "pareto_50k_v41_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(p50["release"], "v4.1")
        self.assertIn("standard", p50["conditions"])
        self.assertIn("hole_free", p50["conditions"])
        self.assertEqual(p50["conditions"]["hole_free"]["distractors_with_holes"], 0)
        self.assertEqual(p50["conditions"]["hole_free"]["distractors_euler1"], 48600)

        seal = _json.loads((PUBLIC_ROOT / "data" / "encoder_latency_and_seal_v41.json").read_text(encoding="utf-8"))
        self.assertEqual(seal["release"], "v4.1")
        self.assertEqual(len(seal["frozen_blackbox_encoder_seal"]["primary_module_sha256"]), 64)
        self.assertGreater(
            seal["encoding_latency_256x256_mpeg7_1400"]["Geo60-512 (frozen blackbox encoder, 512 B u8)"]["median_ms"],
            0.0,
        )
        self.assertTrue((PUBLIC_ROOT / "data" / "mpeg7_v41_holm_audit.json").is_file())
        self.assertTrue((PUBLIC_ROOT / "data" / "kimia_v41_holm_audit.json").is_file())
        self.assertTrue((PUBLIC_ROOT / "data" / "pareto_50k_v41_comparison.csv").is_file())


if __name__ == "__main__":
    unittest.main()
