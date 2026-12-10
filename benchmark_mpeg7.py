#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmark_mpeg7.py
==================
Public, self-contained evaluation script for MPEG-7 CE-Shape-1 Part B
(70 classes x 20 instances = 1,400 binary silhouettes).

Official dataset download (Temple University, Longin Jan Latecki):
  https://dabi.temple.edu/external/shape/MPEG7/MPEG7dataset.zip
  (Unzip locally and pass `--mpeg7-dir /path/to/original` to evaluate live
   baselines against the pre-encoded Geo60 v3 vectors in data/mpeg7_geo60_v3.npz.)

Evaluates pre-encoded opaque Geo60 v3 (1024 B uint8 in Z_240, Dual-Plane
512 B + 512 B) from data/mpeg7_geo60_v3.npz against public CPU baselines
computed live on the exact same 1,400 standardized 256x256 masks:
  - Hu Moments (stabilized eps=1e-10, 56 B f64)
  - Fourier Multi-Contour + Holes (512 B f32)
  - Fourier 2D Contour (256 B f32)
  - PCA-32x32 (4096 B f32)

Reports:
  1. Standard MPEG-7 Bullseye Score (Recall@40, self-included, out of 20/class)
  2. Top-1 Leave-One-Out (LOO, self-excluded)
  3. Dual-Plane Funnel Selectivity at N=1,400 (K=16, 40, 64, 128)
  4. Paired Class-Cluster Bootstrap (70 clusters, 1,000 resamples, 95% CI)

Author: Tomás Perez Gorojovsky
License: MIT (see LICENSE)
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from run_reproducible_bench import (
    _fourier_2d_512b_naive_int8_vec,
    _fourier_2d_int8_vec,
    _fourier_2d_vec,
    _fourier_mc_512b_naive_int8_vec,
    _fourier_mc_int8_vec,
    _fourier_ms_weighted_512b_int8_vec,
    _fourier_multicontour_vec,
    _hu_vec,
    _pca_dense_vec,
    _zernike_512b_int8_vec,
    paired_cluster_bootstrap_family_holm,
)

DEFAULT_NPZ = Path(__file__).resolve().parent / "data" / "mpeg7_geo60_v3.npz"


def standardize_mask_256(arr_gray: np.ndarray, size: int = 256, inner: int = 200) -> np.ndarray:
    """Standardize a binary silhouette into a centered 256x256 uint8 mask ({0, 255})."""
    arr = arr_gray.copy()
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if float(np.mean(border > 127)) > 0.5:
        arr = 255 - arr
    b = (arr > 127).astype(np.uint8) * 255
    ys, xs = np.nonzero(b)
    if ys.size == 0:
        return np.zeros((size, size), dtype=np.uint8)
    crop = b[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    h, w = crop.shape[:2]
    scale = float(inner) / float(max(h, w))
    nh, nw = max(2, int(round(h * scale))), max(2, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    rs = (cv2.resize(crop, (nw, nh), interpolation=interp) > 127).astype(np.uint8) * 255
    canvas = np.zeros((size, size), dtype=np.uint8)
    oy = (size - nh) // 2
    ox = (size - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = rs
    return canvas


def load_masks_from_packed(packed_npz: Path) -> np.ndarray:
    with np.load(packed_npz, allow_pickle=False) as z:
        packed = z["masks_packed"]
    return (np.unpackbits(packed, axis=2) * 255).astype(np.uint8)


def load_masks_from_dir(mpeg7_dir: Path, expected_filenames: Sequence[str]) -> np.ndarray:
    masks = np.empty((len(expected_filenames), 256, 256), dtype=np.uint8)
    for i, fn in enumerate(expected_filenames):
        p = mpeg7_dir / fn
        arr = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            cap = cv2.VideoCapture(str(p))
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                raise IOError(f"Unable to read silhouette image: {p}")
            arr = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        masks[i] = standardize_mask_256(arr)
    return masks


def z240_pairwise_l1(mat_u8: np.ndarray, chunk: int = 128) -> np.ndarray:
    """Exact pairwise circular L1 distance matrix in Z_240 (N x N, int32)."""
    n = mat_u8.shape[0]
    dist = np.empty((n, n), dtype=np.int32)
    m_i16 = mat_u8.astype(np.int16)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        diff = np.abs(m_i16[s:e, None, :] - m_i16[None, :, :])
        dist[s:e] = np.minimum(diff, 240 - diff).sum(axis=2, dtype=np.int32)
    return dist


def eval_from_dist_matrix(dist: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-query Bullseye (Recall@40, self-included) and Top-1 LOO (self-excluded)."""
    n = dist.shape[0]
    bullseye_q = np.empty(n, dtype=np.float64)
    loo_top1_q = np.empty(n, dtype=np.float64)
    for i in range(n):
        row = dist[i]
        # Top-40 with self included (standard MPEG-7 Bullseye protocol)
        top40 = np.argpartition(row, 39)[:40]
        bullseye_q[i] = float(np.sum(labels[top40] == labels[i])) / 20.0
        # Top-1 leave-one-out (exclude self)
        row_loo = row.copy()
        row_loo[i] = np.inf if np.issubdtype(row_loo.dtype, np.floating) else np.iinfo(row_loo.dtype).max
        nn = int(np.argmin(row_loo))
        loo_top1_q[i] = 1.0 if labels[nn] == labels[i] else 0.0
    return bullseye_q, loo_top1_q


def paired_class_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    labels: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    classes = np.unique(labels)
    k = len(classes)
    ca = np.array([float(np.mean(scores_a[labels == c])) for c in classes], dtype=np.float64)
    cb = np.array([float(np.mean(scores_b[labels == c])) for c in classes], dtype=np.float64)
    delta_pt = float(np.mean(ca - cb))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot_d = np.mean(ca[idx] - cb[idx], axis=1)
    lo, hi = np.percentile(boot_d, [2.5, 97.5])
    lo_r, hi_r = round(float(lo), 4), round(float(hi), 4)
    return {
        "delta": round(delta_pt, 4),
        "ci95_low": lo_r,
        "ci95_high": hi_r,
        "significant": bool(lo_r > 0.0 or hi_r < 0.0),
    }


def class_bootstrap_ci(scores: np.ndarray, labels: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    classes = np.unique(labels)
    k = len(classes)
    ca = np.array([float(np.mean(scores[labels == c])) for c in classes], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot = np.mean(ca[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="MPEG-7 CE-Shape-1 Part B Benchmark (Geo60 v4.1 vs. CPU Baselines)")
    parser.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    parser.add_argument("--mpeg7-dir", type=Path, default=None)
    parser.add_argument("--masks-cache", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    with np.load(args.npz, allow_pickle=False) as z:
        descs = z["descriptors"]
        labels = z["labels"].astype(np.int32)
        class_names = [str(x) for x in z["class_names"].tolist()]
        filenames = [str(x) for x in z["filenames"].tolist()]

    n = descs.shape[0]
    assert n == 1400 and descs.shape == (1400, 1024) and descs.dtype == np.uint8 and int(descs.max()) < 240
    assert len(class_names) == 70

    if args.masks_cache is not None:
        masks = load_masks_from_packed(args.masks_cache)
    elif args.mpeg7_dir is not None:
        masks = load_masks_from_dir(args.mpeg7_dir, filenames)
    else:
        raise ValueError("Provide either --mpeg7-dir or --masks-cache to evaluate public baselines")

    print(f"=== MPEG-7 CE-Shape-1 Part B Benchmark (N={n}, 70 classes x 20 instances) ===")

    # 1. Geo60-512 (Plane 0 Only, 512 B = v4 primary), opaque size-sweep sub-views (256 B / 128 B),
    #    and Geo60 v3 Flat (1024 B ablation ref) — all computed live from data/mpeg7_geo60_v3.npz.
    d0_mat = z240_pairwise_l1(descs[:, :512])
    d1_mat = z240_pairwise_l1(descs[:, 512:])
    d_flat = d0_mat + d1_mat
    d_256 = z240_pairwise_l1(descs[:, 0:512:2])
    d_128 = z240_pairwise_l1(descs[:, 0:512:4])
    g60_512_bull, g60_512_loo = eval_from_dist_matrix(d0_mat, labels)
    g60_256_bull, g60_256_loo = eval_from_dist_matrix(d_256, labels)
    g60_128_bull, g60_128_loo = eval_from_dist_matrix(d_128, labels)
    g60_flat_bull, g60_flat_loo = eval_from_dist_matrix(d_flat, labels)

    # 2. Dual-Plane Funnel Selectivity at N = 1,400 (K = 16, 40, 64, 128)
    print("\n[Dual-Plane Funnel Selectivity on MPEG-7 (N=1,400)]")
    flat_bull_mean = float(np.mean(g60_flat_bull))
    flat_loo_mean = float(np.mean(g60_flat_loo))
    for K in (16, 40, 64, 128):
        p0_has_nn_loo = 0
        p0_same_class_recall = 0.0
        tiered_loo_hits = 0
        tiered_bull_sum = 0.0
        for i in range(n):
            # LOO Plane 0 candidates (exclude self for LOO Top-1)
            r0_loo = d0_mat[i].copy()
            r0_loo[i] = np.iinfo(np.int32).max
            flat_nn = int(np.argmin(np.where(np.arange(n) == i, np.iinfo(np.int32).max, d_flat[i])))
            cand_loo = np.argpartition(r0_loo, K - 1)[:K]
            if flat_nn in cand_loo:
                p0_has_nn_loo += 1
            best_c = cand_loo[int(np.argmin(d_flat[i, cand_loo]))]
            if labels[best_c] == labels[i]:
                tiered_loo_hits += 1

            # Bullseye Plane 0 candidates (self-included, standard protocol)
            r0_all = d0_mat[i]
            cand_all = np.argpartition(r0_all, K - 1)[:K]
            p0_same_class_recall += float(np.sum(labels[cand_all] == labels[i])) / 20.0
            if K >= 40:
                order_c = cand_all[np.argsort(d_flat[i, cand_all])]
                top40_t = order_c[:40]
                tiered_bull_sum += float(np.sum(labels[top40_t] == labels[i])) / 20.0
            else:
                tiered_bull_sum += float(np.sum(labels[cand_all] == labels[i])) / 20.0

        p0_nn_rate = p0_has_nn_loo / n
        p0_cls_rec = p0_same_class_recall / n
        t_loo = tiered_loo_hits / n
        t_bull = tiered_bull_sum / n
        cov_pct = (K / n) * 100.0
        bull_note = f"{t_bull:.4f} (d={t_bull - flat_bull_mean:+.4f})" if K >= 40 else f"{t_bull:.4f} (cap@K={K})"
        print(
            f"  K={K:3d} ({cov_pct:5.2f}% of N): P0 Flat-NN Recall@K={p0_nn_rate:.4f} | "
            f"P0 Class-Recall@K={p0_cls_rec:.4f} | "
            f"Tiered Top-1 LOO={t_loo:.4f} (d={t_loo - flat_loo_mean:+.4f}) | "
            f"Tiered Bullseye={bull_note}"
        )

    # 3. Public CPU Baselines on exact same 1,400 masks
    hu_mat = np.vstack([_hu_vec(m) for m in masks])
    fmc_mat = np.vstack([_fourier_multicontour_vec(m) for m in masks])
    fmc_i8_mat = np.vstack([_fourier_mc_int8_vec(m) for m in masks])
    fmc_512_naive_mat = np.vstack([_fourier_mc_512b_naive_int8_vec(m) for m in masks])
    f2d_mat = np.vstack([_fourier_2d_vec(m) for m in masks])
    f2d_i8_mat = np.vstack([_fourier_2d_int8_vec(m) for m in masks])
    f2d_512_naive_mat = np.vstack([_fourier_2d_512b_naive_int8_vec(m) for m in masks])
    fms_512_mat = np.vstack([_fourier_ms_weighted_512b_int8_vec(m) for m in masks])
    zern_512_mat = np.vstack([_zernike_512b_int8_vec(m) for m in masks])
    pca_mat = np.vstack([_pca_dense_vec(m) for m in masks])

    def _i8_cos_dist(mat_i8: np.ndarray) -> np.ndarray:
        mf = mat_i8.astype(np.float32)
        mu = mf / np.maximum(1e-8, np.linalg.norm(mf, axis=1, keepdims=True))
        return 1.0 - (mu @ mu.T).astype(np.float64)

    def _i8_l1_dist(mat_i8: np.ndarray, chunk: int = 128) -> np.ndarray:
        nn = mat_i8.shape[0]
        dist = np.empty((nn, nn), dtype=np.int32)
        m16 = mat_i8.astype(np.int16)
        for s in range(0, nn, chunk):
            e = min(nn, s + chunk)
            dist[s:e] = np.abs(m16[s:e, None, :] - m16[None, :, :]).sum(axis=2, dtype=np.int32)
        return dist

    hu_dist = np.linalg.norm(hu_mat[:, None, :] - hu_mat[None, :, :], axis=2)
    fmc_dist = 1.0 - (fmc_mat @ fmc_mat.T).astype(np.float64)
    fmc_i8_dist = _i8_cos_dist(fmc_i8_mat)
    fmc_512_naive_dist = _i8_cos_dist(fmc_512_naive_mat)
    f2d_dist = 1.0 - (f2d_mat @ f2d_mat.T).astype(np.float64)
    f2d_i8_dist = _i8_cos_dist(f2d_i8_mat)
    f2d_512_naive_dist = _i8_cos_dist(f2d_512_naive_mat)
    fms_512_l1_dist = _i8_l1_dist(fms_512_mat)
    zern_512_l1_dist = _i8_l1_dist(zern_512_mat)
    pca_dist = 1.0 - (pca_mat @ pca_mat.T).astype(np.float64)

    results: List[Tuple[str, int, np.ndarray, np.ndarray]] = [
        ("Geo60-512 (v4 primary, 512 B u8)", 512, g60_512_bull, g60_512_loo),
        ("Geo60-256 (strided ::2, 256 B u8)", 256, g60_256_bull, g60_256_loo),
        ("Geo60-128 (strided ::4, 128 B u8)", 128, g60_128_bull, g60_128_loo),
        ("Geo60 v3 Flat (1024 B u8, ablation)", 1024, g60_flat_bull, g60_flat_loo),
    ]
    for name, nbytes, dm in (
        ("Zernike Multi-Scale int8 L1 (512 B, inf.)", 512, zern_512_l1_dist),
        ("Fourier MS-Weighted int8 L1 (512 B, inf.)", 512, fms_512_l1_dist),
        ("Fourier 2D int8 (64 B i8)", 64, f2d_i8_dist),
        ("Fourier 2D int8 (512 B naive ctrl)", 512, f2d_512_naive_dist),
        ("Fourier MC int8 (128 B i8)", 128, fmc_i8_dist),
        ("Fourier MC int8 (512 B naive ctrl)", 512, fmc_512_naive_dist),
        ("Fourier MC + Holes (512 B f32)", 512, fmc_dist),
        ("Fourier 2D Contour (256 B f32)", 256, f2d_dist),
        ("PCA-32x32 (4096 B f32)", 4096, pca_dist),
        ("Hu Moments stabilized (56 B f64)", 56, hu_dist),
    ):
        b, l = eval_from_dist_matrix(dm, labels)
        results.append((name, nbytes, b, l))

    contender_bull = {name: b for name, _, b, _ in results[1:]}
    contender_loo = {name: l for name, _, _, l in results[1:]}
    holm_bull = paired_cluster_bootstrap_family_holm(g60_512_bull, contender_bull, labels, n_boot=10000, seed=42)
    holm_loo = paired_cluster_bootstrap_family_holm(g60_512_loo, contender_loo, labels, n_boot=10000, seed=42)

    print("\n[MPEG-7 CE-Shape-1 Part B Retrieval Results (70-Class Paired Bootstrap + Holm-Bonferroni vs Geo60-512)]")
    out_rows = []
    for name, nbytes, b, l in results:
        b_lo, b_hi = class_bootstrap_ci(b, labels)
        l_lo, l_hi = class_bootstrap_ci(l, labels)
        row_obj: Dict[str, Any] = {
            "method": name,
            "bytes": nbytes,
            "bullseye_r40": round(float(np.mean(b)), 4),
            "bullseye_ci95": [b_lo, b_hi],
            "top1_loo": round(float(np.mean(l)), 4),
            "top1_loo_ci95": [l_lo, l_hi],
        }
        if name.startswith("Geo60-512"):
            print(
                f"  * {name:42s} | Bullseye={np.mean(b):.4f} [{b_lo:.4f},{b_hi:.4f}] | "
                f"Top-1 LOO={np.mean(l):.4f} [{l_lo:.4f},{l_hi:.4f}]  (primary)"
            )
        else:
            pb = holm_bull[name]
            pl = holm_loo[name]
            row_obj["paired_bullseye_vs_geo60_512"] = pb
            row_obj["paired_loo_vs_geo60_512"] = pl
            print(
                f"  * {name:42s} | Bull={np.mean(b):.4f} "
                f"(d={pb['delta']:+.4f} p_h={pb['p_holm']:.4f} {pb['verdict']}) | "
                f"LOO={np.mean(l):.4f} "
                f"(d={pl['delta']:+.4f} p_h={pl['p_holm']:.4f} {pl['verdict']})"
            )
        out_rows.append(row_obj)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                {
                    "schema_version": "geo60_mpeg7_v41_holm_audit",
                    "release": "v4.1",
                    "catalog_size": n,
                    "n_classes": len(class_names),
                    "n_boot": 10000,
                    "multiple_comparison_correction": "Holm-Bonferroni step-down (alpha=0.05)",
                    "contenders": out_rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved JSON report to {args.out_json}")

    print(f"\nCompleted in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
