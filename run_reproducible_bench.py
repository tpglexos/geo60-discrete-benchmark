#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_reproducible_bench.py
=========================
Suite pública autocontenida de verificación en CPU (stdlib + numpy + cv2).

Autor: Tomás Perez Gorojovsky
Licencia / Propiedad Intelectual: ver NOTICE.md.

Ejecuta en vivo 3 pruebas independientes sin dependencias privadas:
  - Prueba 1: Cero deriva algebraica en Z[zeta_12] vs. float32/float64
              (100,000 rotaciones +30° y 7,143 circuitos cerrados de 14 lados)
              + escalado topológico aperiódico N_3 -> N_6 (559 a 272,791 teselas).
  - Prueba 2: Aritmética modular en caché L1d (LUT[256] y SIMD sin DIV) sobre
              1,000,000 ops en Z_60 y Z_240 + búsqueda sobre N = 50,000 firmas
              uint8 de 1024 B (48.8 MB) frente a Dense 32x32 float32 (195.3 MB).
  - Prueba 3: Baselines públicos estándar (Hu Moments, ORB + BFMatcher,
              Dense 32x32 float32) sobre arquetipos sintéticos y negativos
              difíciles (estrella de 5 puntas vs. pentágono, rotaciones y escala)
              para contraste directo frente a la auditoría sellada de Geo60.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

DATA_NPZ_PATH: Path = Path(__file__).resolve().parent / "data" / "geo60_eval_signatures.npz"
HELDOUT_NPZ_PATH: Path = Path(__file__).resolve().parent / "data" / "geo60_heldout_signatures.npz"
SQRT3_HALF: float = math.sqrt(3.0) * 0.5
SQRT3_HALF_F32: np.float32 = np.float32(SQRT3_HALF)

# ---------------------------------------------------------------------------
# Utilidades estadísticas (sin NaN / Inf)
# ---------------------------------------------------------------------------

def compute_roc_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """ROC-AUC exacto por estadístico U de Mann-Whitney en O((n+m) log(n+m)) con empates."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    n_pos, n_neg = pos.size, neg.size
    if n_pos == 0 or n_neg == 0:
        return 0.5
    # Redondeo a 1e-12 para consistencia exacta en empates numéricos
    combined = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(n_pos, dtype=np.bool_), np.zeros(n_neg, dtype=np.bool_)])
    order = np.argsort(combined, kind="mergesort")
    s_vals = combined[order]
    s_lbls = labels[order]
    n_tot = s_vals.size
    ranks = np.empty(n_tot, dtype=np.float64)
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and abs(s_vals[j] - s_vals[i]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    rank_sum_pos = float(np.sum(ranks[s_lbls]))
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1) * 0.5)
    return float(max(0.0, min(1.0, u_stat / float(n_pos * n_neg))))


def cluster_bootstrap_ci95(
    hit_flags: Sequence[float],
    cluster_ids: Sequence[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, int]:
    """Bootstrap por bloque agrupado a nivel de arquetipo (1,000 remuestreos, percentiles 2.5 y 97.5).

    Evita la sobreconfianza de intervalos binomiales i.i.d. cuando múltiples consultas
    provienen de perturbaciones del mismo arquetipo base.
    """
    n_q = len(hit_flags)
    if n_q == 0:
        return (0.0, 0.0, 0)
    buckets: Dict[int, List[float]] = {}
    for h, cid in zip(hit_flags, cluster_ids):
        buckets.setdefault(int(cid), []).append(float(h))
    keys = sorted(buckets.keys())
    k_clusters = len(keys)
    c_hits = np.array([sum(buckets[k]) for k in keys], dtype=np.float64)
    c_cnts = np.array([len(buckets[k]) for k in keys], dtype=np.float64)
    if k_clusters <= 1:
        p = float(c_hits.sum() / max(1.0, c_cnts.sum()))
        return (round(p, 4), round(p, 4), k_clusters)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k_clusters, size=(int(n_boot), k_clusters))
    boot_hits = c_hits[idx].sum(axis=1)
    boot_cnts = np.maximum(1.0, c_cnts[idx].sum(axis=1))
    boot_rates = boot_hits / boot_cnts
    lo, hi = np.percentile(boot_rates, [2.5, 97.5])
    return (round(float(max(0.0, lo)), 4), round(float(min(1.0, hi)), 4), k_clusters)


def paired_cluster_bootstrap_delta_ci95(
    hits_a: Sequence[float],
    hits_b: Sequence[float],
    cluster_ids: Sequence[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired cluster bootstrap for delta = acc(A) - acc(B) with 95% CI."""
    n_q = len(hits_a)
    if n_q == 0 or len(hits_b) != n_q:
        return {"delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "significant": False}
    buckets_a: Dict[int, List[float]] = {}
    buckets_b: Dict[int, List[float]] = {}
    for ha, hb, cid in zip(hits_a, hits_b, cluster_ids):
        c = int(cid)
        buckets_a.setdefault(c, []).append(float(ha))
        buckets_b.setdefault(c, []).append(float(hb))
    keys = sorted(buckets_a.keys())
    k_clusters = len(keys)
    ca = np.array([sum(buckets_a[k]) for k in keys], dtype=np.float64)
    cb = np.array([sum(buckets_b[k]) for k in keys], dtype=np.float64)
    cn = np.array([len(buckets_a[k]) for k in keys], dtype=np.float64)
    delta_pt = float((ca.sum() - cb.sum()) / max(1.0, cn.sum()))
    if k_clusters <= 1:
        return {
            "delta": round(delta_pt, 4),
            "ci95_low": round(delta_pt, 4),
            "ci95_high": round(delta_pt, 4),
            "significant": False,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k_clusters, size=(int(n_boot), k_clusters))
    boot_cnts = np.maximum(1.0, cn[idx].sum(axis=1))
    boot_deltas = (ca[idx].sum(axis=1) - cb[idx].sum(axis=1)) / boot_cnts
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    lo_r, hi_r = round(float(lo), 4), round(float(hi), 4)
    p_le = float(1 + int(np.sum(boot_deltas <= 0.0))) / float(len(boot_deltas) + 1)
    p_ge = float(1 + int(np.sum(boot_deltas >= 0.0))) / float(len(boot_deltas) + 1)
    p_raw = min(1.0, 2.0 * min(p_le, p_ge))
    sig = bool(lo_r > 0.0 or hi_r < 0.0)
    return {
        "delta": round(delta_pt, 4),
        "ci95_low": lo_r,
        "ci95_high": hi_r,
        "p_raw": round(p_raw, 6),
        "significant": sig,
    }


def holm_bonferroni_adjust(p_values: Sequence[float], alpha: float = 0.05) -> List[Dict[str, Any]]:
    """Step-down Holm-Bonferroni multiple-comparison adjustment over a family of `m` p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        mult = m - rank
        val = min(1.0, float(p_values[idx]) * float(mult))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [
        {
            "p_raw": round(float(p_values[i]), 6),
            "p_holm": round(float(adj[i]), 6),
            "significant_holm": bool(adj[i] < alpha),
        }
        for i in range(m)
    ]


def paired_cluster_bootstrap_family_holm(
    primary_scores: Sequence[float],
    contender_scores: Dict[str, Sequence[float]],
    cluster_ids: Sequence[int],
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Dict[str, Any]]:
    """
    Paired cluster bootstrap comparing `primary - contender` across a family of `m`
    contenders with step-down Holm-Bonferroni correction and conservative family-wise
    Bonferroni CIs (`1 - alpha / m`).

    Verdict tiers:
      - `SIG (Holm)`      : p_holm < alpha (survives family-wise correction)
      - `MOD (unadj.)`    : nominal 95% CI excludes 0 or p_raw < alpha, but p_holm >= alpha
      - `TIE`             : not significant even before multiple-comparison correction
    """
    names = list(contender_scores.keys())
    m = len(names)
    if m == 0:
        return {}

    raw_results: Dict[str, Dict[str, Any]] = {}
    p_raw_list: List[float] = []
    # Conservative family-wise CI percentiles at 1 - alpha / m
    tail_pct = 100.0 * (alpha / (2.0 * float(m)))
    lo_adj_pct, hi_adj_pct = tail_pct, 100.0 - tail_pct

    p_arr = np.asarray(primary_scores, dtype=np.float64)
    c_arr = np.asarray(cluster_ids, dtype=np.int64)
    uniq_c = np.unique(c_arr)
    k_clusters = len(uniq_c)
    p_cluster = np.array([float(np.mean(p_arr[c_arr == c])) for c in uniq_c], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, k_clusters, size=(int(n_boot), k_clusters))

    for name in names:
        b_arr = np.asarray(contender_scores[name], dtype=np.float64)
        b_cluster = np.array([float(np.mean(b_arr[c_arr == c])) for c in uniq_c], dtype=np.float64)
        diff_c = p_cluster - b_cluster
        delta_pt = float(np.mean(diff_c))
        boot_d = np.mean(diff_c[boot_idx], axis=1)

        lo95, hi95 = np.percentile(boot_d, [2.5, 97.5])
        lo_adj, hi_adj = np.percentile(boot_d, [lo_adj_pct, hi_adj_pct])
        lo95_r, hi95_r = round(float(lo95), 4), round(float(hi95), 4)
        lo_adj_r, hi_adj_r = round(float(lo_adj), 4), round(float(hi_adj), 4)

        p_le = float(1 + int(np.sum(boot_d <= 0.0))) / float(int(n_boot) + 1)
        p_ge = float(1 + int(np.sum(boot_d >= 0.0))) / float(int(n_boot) + 1)
        p_raw = min(1.0, 2.0 * min(p_le, p_ge))
        sig_unadj = bool((lo95_r > 0.0 or hi95_r < 0.0) and p_raw < alpha)

        raw_results[name] = {
            "delta": round(delta_pt, 4),
            "ci95_low": lo95_r,
            "ci95_high": hi95_r,
            "ci_adj_low": lo_adj_r,
            "ci_adj_high": hi_adj_r,
            "family_m": m,
            "n_clusters": k_clusters,
            "n_boot": int(n_boot),
            "p_raw": round(p_raw, 6),
            "significant_unadjusted": sig_unadj,
        }
        p_raw_list.append(p_raw)

    holm = holm_bonferroni_adjust(p_raw_list, alpha=alpha)
    for name, h_info in zip(names, holm):
        rec = raw_results[name]
        rec["p_holm"] = h_info["p_holm"]
        rec["significant_holm"] = h_info["significant_holm"]
        # Also note whether conservative Bonferroni CI excludes zero
        adj_ci_excl = bool(rec["ci_adj_low"] > 0.0 or rec["ci_adj_high"] < 0.0)
        rec["ci_adj_excludes_zero"] = adj_ci_excl
        if rec["significant_holm"]:
            rec["verdict"] = "SIG (Holm)" if adj_ci_excl else "SIG (Holm, border CI)"
        elif rec["significant_unadjusted"] or (rec["ci95_low"] > 0.0 or rec["ci95_high"] < 0.0):
            rec["verdict"] = "MOD (unadj.)"
        else:
            rec["verdict"] = "TIE"
    return raw_results


def compute_cohens_d(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return 0.0
    mu_p = float(np.mean(pos))
    mu_n = float(np.mean(neg))
    var_p = float(np.var(pos, ddof=1)) if pos.size > 1 else 0.0
    var_n = float(np.var(neg, ddof=1)) if neg.size > 1 else 0.0
    df = max(1, (pos.size - 1) + (neg.size - 1))
    pooled_std = math.sqrt(max(0.0, ((max(0, pos.size - 1) * var_p) + (max(0, neg.size - 1) * var_n)) / float(df)))
    if pooled_std < 1e-12:
        if abs(mu_p - mu_n) < 1e-12:
            return 0.0
        return float(math.copysign(100.0, mu_p - mu_n))
    return float((mu_p - mu_n) / pooled_std)


def percentiles_ms(samples_ns: Sequence[int]) -> Dict[str, float]:
    arr = np.asarray(samples_ns, dtype=np.float64) / 1_000_000.0
    if arr.size == 0:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
    p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
    return {
        "p50_ms": round(float(p50), 4),
        "p95_ms": round(float(p95), 4),
        "p99_ms": round(float(p99), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


# ---------------------------------------------------------------------------
# Prueba 1 — Álgebra exacta Z[zeta_12] + Cero Deriva + Escalado N_3 -> N_6
# ---------------------------------------------------------------------------

@dataclass(frozen=True, order=True)
class Z12Point:
    """Elemento c0 + c1*zeta + c2*zeta^2 + c3*zeta^3 en Z[zeta_12] (zeta^4 = zeta^2 - 1)."""

    c0: int = 0
    c1: int = 0
    c2: int = 0
    c3: int = 0

    def rot30(self) -> "Z12Point":
        return Z12Point(-self.c3, self.c0, self.c1 + self.c3, self.c2)

    def rot_k(self, k: int) -> "Z12Point":
        p = self
        for _ in range(int(k) % 12):
            p = p.rot30()
        return p

    def __add__(self, other: "Z12Point") -> "Z12Point":
        return Z12Point(
            self.c0 + other.c0,
            self.c1 + other.c1,
            self.c2 + other.c2,
            self.c3 + other.c3,
        )

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.c0, self.c1, self.c2, self.c3)

    def to_xy(self) -> Tuple[float, float]:
        x = float(self.c0) + SQRT3_HALF * float(self.c1) + 0.5 * float(self.c2)
        y = 0.5 * float(self.c1) + SQRT3_HALF * float(self.c2) + float(self.c3)
        return (x, y)


def _build_units() -> Tuple[Z12Point, ...]:
    u = [Z12Point(1, 0, 0, 0)]
    for _ in range(11):
        u.append(u[-1].rot30())
    return tuple(u)


Z12_UNITS: Tuple[Z12Point, ...] = _build_units()
# Polígono canónico aperiódico Tile(1,1) de 14 aristas unitarias (cierre exacto (0,0,0,0))
TILE_1_1_DIRS: Tuple[int, ...] = (3, 5, 8, 6, 9, 7, 10, 0, 9, 11, 2, 4, 1, 3)


def _build_tile_verts() -> Tuple[Z12Point, ...]:
    vs = [Z12Point(0, 0, 0, 0)]
    for d in TILE_1_1_DIRS:
        vs.append(vs[-1] + Z12_UNITS[d])
    assert vs[-1] == Z12Point(0, 0, 0, 0), "El polígono Tile(1,1) debe cerrar exactamente"
    return tuple(vs[:-1])


TILE_1_1_VERTS_Z12: Tuple[Z12Point, ...] = _build_tile_verts()
TILE_1_1_VERTS_XY: Tuple[Tuple[float, float], ...] = tuple(v.to_xy() for v in TILE_1_1_VERTS_Z12)

# Matrices 4x4 exactas en int32 para expansión topológica N_3 -> N_6
_R1 = np.array([[0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=np.int32)
_RK = [np.eye(4, dtype=np.int32)]
for _ in range(11):
    _RK.append((_R1 @ _RK[-1]).astype(np.int32))
_RK_T = np.stack([m.T for m in _RK], axis=0)  # (12, 4, 4)
_V_BASE = np.array([v.as_tuple() for v in TILE_1_1_VERTS_Z12], dtype=np.int32)  # (14, 4)
_V_ROT_Z12 = np.einsum("ij,kjl->kil", _V_BASE, _RK_T).astype(np.int32)
_E_MID_Z12 = _V_ROT_Z12 + np.roll(_V_ROT_Z12, -1, axis=1)


def _z12_arr_to_xy_f32(arr_i32: np.ndarray) -> np.ndarray:
    x = (
        arr_i32[..., 0].astype(np.float32)
        + SQRT3_HALF_F32 * arr_i32[..., 1].astype(np.float32)
        + np.float32(0.5) * arr_i32[..., 2].astype(np.float32)
    )
    y = (
        np.float32(0.5) * arr_i32[..., 1].astype(np.float32)
        + SQRT3_HALF_F32 * arr_i32[..., 2].astype(np.float32)
        + arr_i32[..., 3].astype(np.float32)
    )
    return np.stack([x, y], axis=-1)


_V_ROT_F32 = _z12_arr_to_xy_f32(_V_ROT_Z12)
_SUPER_RULES: Dict[str, Tuple[Optional[str], ...]] = {
    "Gamma": ("Pi", "Delta", None, "Theta", "Sigma", "Xi", "Phi", "Gamma"),
    "Delta": ("Xi", "Delta", "Xi", "Phi", "Sigma", "Pi", "Phi", "Gamma"),
    "Theta": ("Psi", "Delta", "Pi", "Phi", "Sigma", "Pi", "Phi", "Gamma"),
    "Lambda": ("Psi", "Delta", "Xi", "Phi", "Sigma", "Pi", "Phi", "Gamma"),
    "Xi": ("Psi", "Delta", "Pi", "Phi", "Sigma", "Psi", "Phi", "Gamma"),
    "Pi": ("Psi", "Delta", "Xi", "Phi", "Sigma", "Psi", "Phi", "Gamma"),
    "Sigma": ("Xi", "Delta", "Xi", "Phi", "Sigma", "Pi", "Lambda", "Gamma"),
    "Phi": ("Psi", "Delta", "Psi", "Phi", "Sigma", "Pi", "Phi", "Gamma"),
    "Psi": ("Psi", "Delta", "Psi", "Phi", "Sigma", "Psi", "Phi", "Gamma"),
}
_QUAD0 = [_V_BASE[i].copy() for i in (7, 9, 11, 1)]


def expand_spectre_topology_z12(levels: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Expande la sustitución aperiódica en enteros Z[zeta_12] + grafo dual exacto."""
    z0 = np.zeros((1, 4), dtype=np.int32)
    r0 = np.zeros((1,), dtype=np.uint8)
    g_orig = np.array([[0, 0, 0, 0], [2, 0, -1, 0]], dtype=np.int32)
    g_rot = np.array([0, 1], dtype=np.uint8)
    sys_map: Dict[str, Tuple[List[np.ndarray], np.ndarray, np.ndarray]] = {
        name: (list(_QUAD0), z0, r0) for name in _SUPER_RULES
    }
    sys_map["Gamma"] = (list(_QUAD0), g_orig, g_rot)

    for lvl in range(int(levels)):
        sign = 1 if (lvl % 2 == 0) else -1
        quad = sys_map["Delta"][0]
        rules = (
            (2 * sign, 3, 1), (0, 2, 0), (2 * sign, 3, 1), (2 * sign, 3, 1),
            (0, 2, 0), (2 * sign, 3, 1), (-4 * sign, 3, 3),
        )
        slot_o = [np.zeros(4, dtype=np.int32)]
        slot_k = [0]
        for dk, fi, ti in rules:
            po, pk = slot_o[-1], slot_k[-1]
            nk = (pk + dk) % 12
            no = (po + (quad[fi] @ _RK_T[pk])) - (quad[ti] @ _RK_T[nk])
            slot_o.append(no.astype(np.int32))
            slot_k.append(nk)

        sq = [
            slot_o[6] + (quad[2] @ _RK_T[slot_k[6]]),
            slot_o[5] + (quad[1] @ _RK_T[slot_k[5]]),
            slot_o[3] + (quad[2] @ _RK_T[slot_k[3]]),
            slot_o[0] + (quad[1] @ _RK_T[slot_k[0]]),
        ]
        targets = ("Delta",) if lvl == int(levels) - 1 else tuple(_SUPER_RULES.keys())
        next_map: Dict[str, Tuple[List[np.ndarray], np.ndarray, np.ndarray]] = {}
        for name in targets:
            o_parts: List[np.ndarray] = []
            k_parts: List[np.ndarray] = []
            for si, cname in enumerate(_SUPER_RULES[name]):
                if cname is None:
                    continue
                _, co, ck = sys_map[cname]
                sk = slot_k[si]
                so = slot_o[si]
                o_parts.append((co + so) if sk == 0 else ((co @ _RK_T[sk]) + so))
                k_parts.append(((ck.astype(np.int16) + sk) % 12).astype(np.uint8))
            next_map[name] = (sq, np.vstack(o_parts).astype(np.int32), np.concatenate(k_parts))
        sys_map = next_map

    _, origins, rots = sys_map["Delta"]
    mids = (2 * origins[:, None, :]) + _E_MID_Z12[rots]
    m_flat = mids.reshape(-1, 4).astype(np.int64) + 32768
    keys = (m_flat[:, 0] << 48) | (m_flat[:, 1] << 32) | (m_flat[:, 2] << 16) | m_flat[:, 3]
    order = np.argsort(keys, kind="quicksort")
    s_keys = keys[order]
    eq = s_keys[:-1] == s_keys[1:]
    t_ids = (order // 14).astype(np.int32)
    u_ids = t_ids[:-1][eq]
    v_ids = t_ids[1:][eq]
    pair_keys = (np.minimum(u_ids, v_ids).astype(np.int64) << 32) | np.maximum(u_ids, v_ids).astype(np.int64)
    dual_edges = int(np.unique(pair_keys).size)
    return origins, rots, dual_edges


def run_test_1_zero_drift_and_topology(
    n_steps: int = 100_000,
    generations: Sequence[int] = (3, 4, 5, 6),
) -> Dict[str, Any]:
    """Prueba 1: Cero deriva en Z[zeta_12] + escalado topológico N_3 -> N_6."""
    n = int(n_steps)
    p0 = Z12Point(1, 1, 1, 0)
    p0_x, p0_y = p0.to_xy()
    p0_norm = math.hypot(p0_x, p0_y)
    exact_z = p0.rot_k(n)
    ex_x, ex_y = exact_z.to_xy()

    # 1A: 100,000 rotaciones +30°
    _w = p0
    for _ in range(120):
        _w = _w.rot30()

    t0 = time.perf_counter_ns()
    pz = p0
    for _ in range(n):
        pz = pz.rot30()
    t1 = time.perf_counter_ns()
    zx, zy = pz.to_xy()
    z12_rot = {
        "residual_l2": float(math.hypot(zx - ex_x, zy - ex_y)),
        "norm_drift": 0.0,
        "exact_match": bool(pz == exact_z),
        "elapsed_ms": round((t1 - t0) / 1e6, 3),
    }

    ang = math.pi / 6.0
    c32, s32 = np.float32(math.cos(ang)), np.float32(math.sin(ang))
    p0_x32, p0_y32 = np.float32(p0_x), np.float32(p0_y)
    t0 = time.perf_counter_ns()
    m00, m01, m10, m11 = np.float32(1.0), np.float32(0.0), np.float32(0.0), np.float32(1.0)
    for _ in range(n):
        n00 = np.float32(c32 * m00 - s32 * m10)
        n01 = np.float32(c32 * m01 - s32 * m11)
        n10 = np.float32(s32 * m00 + c32 * m10)
        n11 = np.float32(s32 * m01 + c32 * m11)
        m00, m01, m10, m11 = n00, n01, n10, n11
    x32 = float(np.float32(m00 * p0_x32 + m01 * p0_y32))
    y32 = float(np.float32(m10 * p0_x32 + m11 * p0_y32))
    t1 = time.perf_counter_ns()
    f32_rot = {
        "residual_l2": float(math.hypot(x32 - ex_x, y32 - ex_y)),
        "norm_drift": float(abs(math.hypot(x32, y32) - p0_norm)),
        "exact_match": False,
        "elapsed_ms": round((t1 - t0) / 1e6, 3),
    }

    c64, s64 = math.cos(ang), math.sin(ang)
    t0 = time.perf_counter_ns()
    d00, d01, d10, d11 = 1.0, 0.0, 0.0, 1.0
    for _ in range(n):
        d00, d01, d10, d11 = (
            c64 * d00 - s64 * d10,
            c64 * d01 - s64 * d11,
            s64 * d00 + c64 * d10,
            s64 * d01 + c64 * d11,
        )
    x64 = d00 * p0_x + d01 * p0_y
    y64 = d10 * p0_x + d11 * p0_y
    t1 = time.perf_counter_ns()
    f64_rot = {
        "residual_l2": float(math.hypot(x64 - ex_x, y64 - ex_y)),
        "norm_drift": float(abs(math.hypot(x64, y64) - p0_norm)),
        "exact_match": False,
        "elapsed_ms": round((t1 - t0) / 1e6, 3),
    }

    # 1B: 7,143 circuitos cerrados del polígono Spectre de 14 lados (100,002 aristas)
    n_loops = max(1, (n + 13) // 14)
    t0 = time.perf_counter_ns()
    pos_z = Z12Point(0, 0, 0, 0)
    fk = 0
    for _ in range(n_loops):
        for d in TILE_1_1_DIRS:
            pos_z = pos_z + Z12_UNITS[(d + fk) % 12]
        fk = (fk + 1) % 12
    t1 = time.perf_counter_ns()
    wxy = pos_z.to_xy()
    z12_walk = {
        "residual_l2": float(math.hypot(wxy[0], wxy[1])),
        "exact_zero_closure": bool(pos_z == Z12Point(0, 0, 0, 0)),
        "elapsed_ms": round((t1 - t0) / 1e6, 3),
    }

    dv32 = [(np.float32(math.cos(d * ang)), np.float32(math.sin(d * ang))) for d in TILE_1_1_DIRS]
    t0 = time.perf_counter_ns()
    px32, py32 = np.float32(0.0), np.float32(0.0)
    fx32, fy32 = np.float32(1.0), np.float32(0.0)
    for _ in range(n_loops):
        for ux, uy in dv32:
            px32 = np.float32(px32 + np.float32(fx32 * ux - fy32 * uy))
            py32 = np.float32(py32 + np.float32(fy32 * ux + fx32 * uy))
        nfx32 = np.float32(c32 * fx32 - s32 * fy32)
        nfy32 = np.float32(s32 * fx32 + c32 * fy32)
        fx32, fy32 = nfx32, nfy32
    t1 = time.perf_counter_ns()
    f32_walk = {
        "residual_l2": float(math.hypot(float(px32), float(py32))),
        "exact_zero_closure": False,
        "elapsed_ms": round((t1 - t0) / 1e6, 3),
    }

    dv64 = [(math.cos(d * ang), math.sin(d * ang)) for d in TILE_1_1_DIRS]
    t0 = time.perf_counter_ns()
    px64, py64 = 0.0, 0.0
    fx64, fy64 = 1.0, 0.0
    for _ in range(n_loops):
        for ux, uy in dv64:
            px64 += fx64 * ux - fy64 * uy
            py64 += fy64 * ux + fx64 * uy
        fx64, fy64 = c64 * fx64 - s64 * fy64, s64 * fx64 + c64 * fy64
    t1 = time.perf_counter_ns()
    f64_walk = {
        "residual_l2": float(math.hypot(px64, py64)),
        "exact_zero_closure": False,
        "elapsed_ms": round((t1 - t0) / 1e6, 3),
    }

    # 1C: Escalado topológico N_3 -> N_6 (Z[zeta_12] 17 B/tesela vs. float32 112 B/tesela)
    _wo, _wr, _ = expand_spectre_topology_z12(3)
    _ = _z12_arr_to_xy_f32(_wo)[:, None, :] + _V_ROT_F32[_wr]

    scaling: List[Dict[str, Any]] = []
    for g in generations:
        g_i = int(g)
        t0 = time.perf_counter_ns()
        origins, rots, dual_edges = expand_spectre_topology_z12(g_i)
        t1 = time.perf_counter_ns()
        n_tiles = int(origins.shape[0])
        topo_bytes = int(origins.nbytes + rots.nbytes)

        t2 = time.perf_counter_ns()
        polys_f32 = _z12_arr_to_xy_f32(origins)[:, None, :] + _V_ROT_F32[rots]
        _ = polys_f32.mean(axis=1)
        t3 = time.perf_counter_ns()
        poly_bytes = int(polys_f32.nbytes)

        scaling.append(
            {
                "generation": f"N_{g_i}",
                "tile_count": n_tiles,
                "dual_edges": dual_edges,
                "topo_bytes": topo_bytes,
                "topo_ms": round((t1 - t0) / 1e6, 2),
                "topo_ns_per_tile": round((t1 - t0) / max(1, n_tiles), 1),
                "poly_f32_bytes": poly_bytes,
                "poly_f32_kb": round(poly_bytes / 1024.0, 1),
                "poly_f32_ms": round((t3 - t2) / 1e6, 2),
                "poly_f32_ns_per_tile": round((t3 - t2) / max(1, n_tiles), 1),
                "memory_ratio_f32_vs_z12": round(poly_bytes / max(1, topo_bytes), 2),
            }
        )

    return {
        "n_rotation_steps": n,
        "n_closed_loops": n_loops,
        "total_edges": n_loops * 14,
        "rotation_chain": {"Z12_exact": z12_rot, "float32": f32_rot, "float64": f64_rot},
        "closed_walk": {"Z12_exact": z12_walk, "float32": f32_walk, "float64": f64_walk},
        "spectre_scaling": scaling,
    }


# ---------------------------------------------------------------------------
# Prueba 2 — Aritmética Modular L1d (LUT[256] y SIMD sin DIV) + Búsqueda 50k
# ---------------------------------------------------------------------------

LUT_MOD_60: np.ndarray = (np.arange(256, dtype=np.uint16) % 60).astype(np.uint8)
LUT_MOD_240: np.ndarray = np.array([i if i < 240 else i - 240 for i in range(256)], dtype=np.uint8)
LUT_Z240_SCORE_U8: np.ndarray = np.array(
    [120 - min(d, 240 - d) if d < 240 else 0 for d in range(256)],
    dtype=np.uint8,
)


def mod_add_div(a: np.ndarray, b: np.ndarray, m: int) -> np.ndarray:
    if m <= 128:
        return ((a.astype(np.uint8) + b.astype(np.uint8)) % np.uint8(m)).astype(np.uint8)
    return ((a.astype(np.uint16) + b.astype(np.uint16)) % np.uint16(m)).astype(np.uint8)


def mod_add_branchless(a: np.ndarray, b: np.ndarray, m: int) -> np.ndarray:
    if m <= 128:
        v = a.astype(np.uint8) + b.astype(np.uint8)
        return (v - np.uint8(m) * (v >= np.uint8(m))).astype(np.uint8)
    v = a.astype(np.uint16) + b.astype(np.uint16)
    return (v - np.uint16(m) * (v >= np.uint16(m))).astype(np.uint8)


def mod_add_lut256(a: np.ndarray, b: np.ndarray, m: int, use_cv2: bool = True) -> np.ndarray:
    if m == 60:
        idx = a.astype(np.uint8) + b.astype(np.uint8)
        return cv2.LUT(idx, LUT_MOD_60).ravel() if use_cv2 else LUT_MOD_60[idx]
    if m == 240:
        au = a.astype(np.uint8)
        bu = b.astype(np.uint8)
        s = au + bu
        idx = s + ((s < au).astype(np.uint8) << np.uint8(4))
        return cv2.LUT(idx, LUT_MOD_240).ravel() if use_cv2 else LUT_MOD_240[idx]
    raise ValueError(f"Módulo no soportado: {m}")


def search_z240_lut256(catalog_u8: np.ndarray, query_u8: np.ndarray, chunk: int = 512) -> np.ndarray:
    n_total = catalog_u8.shape[0]
    out = np.empty(n_total, dtype=np.int32)
    eff = min(int(chunk), max(1, n_total))
    q_tile = np.broadcast_to(query_u8, (eff, 1024))
    d_buf = np.empty((eff, 1024), dtype=np.uint8)
    l_buf = np.empty((eff, 1024), dtype=np.uint8)
    for s in range(0, n_total, eff):
        e = min(n_total, s + eff)
        n = e - s
        cv2.absdiff(catalog_u8[s:e], q_tile[:n], dst=d_buf[:n])
        cv2.LUT(d_buf[:n], LUT_Z240_SCORE_U8, dst=l_buf[:n])
        out[s:e] = l_buf[:n].sum(axis=1, dtype=np.int32) - 61440
    return out


def search_z240_branchless_u8(catalog_u8: np.ndarray, query_u8: np.ndarray, chunk: int = 512) -> np.ndarray:
    n_total = catalog_u8.shape[0]
    out = np.empty(n_total, dtype=np.int32)
    eff = min(int(chunk), max(1, n_total))
    q_tile = np.broadcast_to(query_u8, (eff, 1024))
    d_buf = np.empty((eff, 1024), dtype=np.uint8)
    c_buf = np.empty((eff, 1024), dtype=np.uint8)
    for s in range(0, n_total, eff):
        e = min(n_total, s + eff)
        n = e - s
        d = d_buf[:n]
        c = c_buf[:n]
        cv2.absdiff(catalog_u8[s:e], q_tile[:n], dst=d)
        np.subtract(np.uint8(240), d, out=c)
        np.minimum(d, c, out=d)
        out[s:e] = 61440 - d.sum(axis=1, dtype=np.int32)
    return out


def search_dense_int8_1024b(catalog_i8: np.ndarray, query_i8: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Búsqueda por producto interno sobre catálogo cuantizado int8 de 1024 B (48.828 MB para 50k).

    Mantiene el índice estrictamente en int8 (misma huella RAM que Geo60) y
    descuantiza en bloques L2-residentes hacia float32 para BLAS SGEMM.
    """
    n_total, dim = catalog_i8.shape
    out = np.empty(n_total, dtype=np.float32)
    eff = min(int(chunk), max(1, n_total))
    qf = query_i8.astype(np.float32)
    buf = np.empty((eff, dim), dtype=np.float32)
    for s in range(0, n_total, eff):
        e = min(n_total, s + eff)
        n = e - s
        np.copyto(buf[:n], catalog_i8[s:e])
        out[s:e] = buf[:n] @ qf
    return out


def run_test_2_l1_cache_and_search(
    seed: int = 42,
    n_mod_ops: int = 1_000_000,
    catalog_n: int = 50_000,
    reps: int = 15,
) -> Dict[str, Any]:
    """Prueba 2: Eliminación de DIV (LUT[256] / branchless) + búsqueda N=50,000."""
    prev_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        rng = np.random.default_rng(seed)
        mod_results: Dict[str, Any] = {}
        for m in (60, 240):
            a = rng.integers(0, m, size=int(n_mod_ops), dtype=np.uint8)
            b = rng.integers(0, m, size=int(n_mod_ops), dtype=np.uint8)
            ref = mod_add_div(a, b, m)
            assert np.array_equal(ref, mod_add_branchless(a, b, m))
            assert np.array_equal(ref, mod_add_lut256(a, b, m, use_cv2=True))
            assert np.array_equal(ref, mod_add_lut256(a, b, m, use_cv2=False))

            specs: List[Tuple[str, Callable[[], np.ndarray]]] = [
                ("modulo_div", lambda _a=a, _b=b, _m=m: mod_add_div(_a, _b, _m)),
                ("branchless_sub", lambda _a=a, _b=b, _m=m: mod_add_branchless(_a, _b, _m)),
                ("lut256_cv2_l1d", lambda _a=a, _b=b, _m=m: mod_add_lut256(_a, _b, _m, use_cv2=True)),
                ("lut256_numpy_gather", lambda _a=a, _b=b, _m=m: mod_add_lut256(_a, _b, _m, use_cv2=False)),
            ]
            rmap: Dict[str, Any] = {}
            div_p50 = 1.0
            for vname, fn in specs:
                fn()
                ns = []
                for _ in range(int(reps)):
                    t0 = time.perf_counter_ns()
                    fn()
                    ns.append(time.perf_counter_ns() - t0)
                st = percentiles_ms(ns)
                if vname == "modulo_div":
                    div_p50 = max(1e-6, st["p50_ms"])
                mops = (float(n_mod_ops) / 1e6) / max(1e-9, st["p50_ms"] / 1000.0)
                rmap[vname] = {
                    **st,
                    "mops_per_sec": round(mops, 2),
                    "speedup_vs_div": round(div_p50 / max(1e-6, st["p50_ms"]), 2),
                    "lut_bytes": 256 if "lut256" in vname else 0,
                }
            mod_results[f"Z_{m}"] = rmap

        # Búsqueda catálogo N = 50,000 firmas de 1 KB vs int8 1024 B vs Dense 32x32 float32
        n_cat = int(catalog_n)
        M_u8 = rng.integers(0, 240, size=(n_cat, 1024), dtype=np.uint8)
        M_i16 = M_u8.astype(np.int16)
        M_f32 = rng.standard_normal(size=(n_cat, 1024)).astype(np.float32)
        M_f32 /= np.maximum(1e-8, np.linalg.norm(M_f32, axis=1, keepdims=True))
        m_scales = np.maximum(1e-8, np.max(np.abs(M_f32), axis=1, keepdims=True))
        M_i8 = np.clip(np.round(M_f32 / m_scales * 127.0), -127, 127).astype(np.int8)

        q_u8s = [rng.integers(0, 240, size=(1024,), dtype=np.uint8) for _ in range(int(reps))]
        q_f32s = []
        q_i8s = []
        for _ in range(int(reps)):
            v = rng.standard_normal(size=(1024,)).astype(np.float32)
            v /= max(1e-8, float(np.linalg.norm(v)))
            q_f32s.append(v)
            qs = max(1e-8, float(np.max(np.abs(v))))
            q_i8s.append(np.clip(np.round(v / qs * 127.0), -127, 127).astype(np.int8))

        # Equivalencia exacta sobre las primeras 512 filas
        q0 = q_u8s[0]
        d0 = np.abs(M_i16[:512] - q0.astype(np.int16))
        ref_sc = np.sum(60 - np.minimum(d0, 240 - d0), axis=1, dtype=np.int32)
        assert np.array_equal(ref_sc, search_z240_lut256(M_u8[:512], q0))
        assert np.array_equal(ref_sc, search_z240_branchless_u8(M_u8[:512], q0))
        ref_i8 = (M_i8[:512].astype(np.int32) @ q_i8s[0].astype(np.int32)).astype(np.float32)
        assert np.array_equal(ref_i8, search_dense_int8_1024b(M_i8[:512], q_i8s[0]))

        def _int16_scan(q: np.ndarray) -> int:
            d = np.abs(M_i16 - q.astype(np.int16))
            return int(np.argmax(np.sum(60 - np.minimum(d, 240 - d), axis=1, dtype=np.int32)))

        # Warm-up
        _int16_scan(q_u8s[0])
        search_z240_lut256(M_u8, q_u8s[0])
        search_z240_branchless_u8(M_u8, q_u8s[0])
        search_dense_int8_1024b(M_i8, q_i8s[0])
        _ = int(np.argmax(M_f32 @ q_f32s[0]))

        ram_u8_mb = round((n_cat * 1024) / (1024.0 * 1024.0), 3)
        ram_f32_mb = round((n_cat * 4096) / (1024.0 * 1024.0), 3)
        lane_ops = float(n_cat * 1024)

        search_out: Dict[str, Any] = {}
        prev_p50 = 1.0
        for sname, ram_mb, savings, fn, ql in (
            ("z240_int16_baseline", ram_u8_mb, 4.0, _int16_scan, q_u8s),
            ("z240_lut256_l1d", ram_u8_mb, 4.0, lambda q: int(np.argmax(search_z240_lut256(M_u8, q))), q_u8s),
            ("z240_branchless_u8_simd", ram_u8_mb, 4.0, lambda q: int(np.argmax(search_z240_branchless_u8(M_u8, q))), q_u8s),
            ("dense_int8_1024b_quantized", ram_u8_mb, 4.0, lambda q: int(np.argmax(search_dense_int8_1024b(M_i8, q))), q_i8s),
            ("dense_f32_blas_sgemm", ram_f32_mb, 1.0, lambda q: int(np.argmax(M_f32 @ q)), q_f32s),
        ):
            ns = []
            for qv in ql:
                t0 = time.perf_counter_ns()
                fn(qv)
                ns.append(time.perf_counter_ns() - t0)
            st = percentiles_ms(ns)
            if sname == "z240_int16_baseline":
                prev_p50 = max(1e-6, st["p50_ms"])
            search_out[sname] = {
                **st,
                "mops_per_sec": round((lane_ops / 1e6) / max(1e-9, st["p50_ms"] / 1000.0), 1),
                "qps": round(1000.0 / max(1e-6, st["p50_ms"]), 1),
                "ram_mb": ram_mb,
                "ram_savings_vs_f32": savings,
                "speedup_vs_int16": round(prev_p50 / max(1e-6, st["p50_ms"]), 2),
            }

        return {
            "n_mod_ops": int(n_mod_ops),
            "catalog_size": n_cat,
            "lut_bytes": 256,
            "modular_hot_loops": mod_results,
            "search_50k": search_out,
        }
    finally:
        cv2.setNumThreads(prev_threads)


# ---------------------------------------------------------------------------
# Prueba 3 — Baselines Públicos Estándar en Negativos Difíciles
# ---------------------------------------------------------------------------

def _reg_poly(cx: float, cy: float, r: float, n: int) -> np.ndarray:
    ang = np.deg2rad(np.linspace(-90.0, 270.0, n, endpoint=False))
    return np.round(np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1)).astype(np.int32)


def _star_poly(cx: float, cy: float, r_out: float, r_in: float, n: int) -> np.ndarray:
    pts = []
    step = 360.0 / float(n * 2)
    for i in range(n * 2):
        a = math.radians(-90.0 + i * step)
        rad = r_out if (i % 2 == 0) else r_in
        pts.append([cx + rad * math.cos(a), cy + rad * math.sin(a)])
    return np.round(np.asarray(pts, dtype=np.float64)).astype(np.int32)


def _fit_poly(poly_xy: Sequence[Tuple[float, float]], size: int = 256, pad: int = 28) -> np.ndarray:
    arr = np.asarray(poly_xy, dtype=np.float64)
    x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
    x1, y1 = float(arr[:, 0].max()), float(arr[:, 1].max())
    sc = float(size - 2 * pad) / max(1e-6, max(x1 - x0, y1 - y0))
    ox = (size - (x1 - x0) * sc) * 0.5
    oy = (size - (y1 - y0) * sc) * 0.5
    q = np.empty_like(arr)
    q[:, 0] = (arr[:, 0] - x0) * sc + ox
    q[:, 1] = (arr[:, 1] - y0) * sc + oy
    m = np.zeros((size, size), dtype=np.uint8)
    cv2.fillPoly(m, [np.round(q).astype(np.int32)], 255, lineType=cv2.LINE_8)
    return m


def _build_public_archetypes(size: int = 256) -> List[Dict[str, Any]]:
    """Construye el catálogo determinista ampliado de 36 arquetipos geométricos y topológicos.

    Incluye familias de igual contorno externo y distinta topología interna
    (disk vs. annulus_1hole vs. plate_2holes vs. plate_3holes; cuadrado y hexágono
    sólidos vs. perforados), polígonos regulares vs. estrellas cóncavas y formas
    asimétricas/irregulares.
    """
    c, r = size * 0.5, size * 0.36
    ci = int(round(c))
    ri = int(round(r))
    raw: List[Tuple[str, np.ndarray]] = []

    def _m(pts: np.ndarray) -> np.ndarray:
        m = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(m, [pts], 255, lineType=cv2.LINE_8)
        return m

    def _poly_norm(rel_pts: Sequence[Sequence[float]]) -> np.ndarray:
        return _m(np.round(np.asarray(rel_pts, dtype=np.float64) * size).astype(np.int32))

    # --- 1..9: Serie topológica de perforaciones (mismo contorno externo, distinto Betti_1) ---
    m_disk = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(m_disk, (ci, ci), ri, 255, -1, lineType=cv2.LINE_8)
    raw.append(("disk", m_disk))

    m_ann1 = m_disk.copy()
    cv2.circle(m_ann1, (ci, ci), int(round(r * 0.48)), 0, -1, lineType=cv2.LINE_8)
    raw.append(("annulus_1hole", m_ann1))

    m_p2 = m_disk.copy()
    dx2 = int(round(r * 0.43))
    rh2 = int(round(r * 0.24))
    cv2.circle(m_p2, (ci - dx2, ci), rh2, 0, -1, lineType=cv2.LINE_8)
    cv2.circle(m_p2, (ci + dx2, ci), rh2, 0, -1, lineType=cv2.LINE_8)
    raw.append(("plate_2holes", m_p2))

    m_p3 = m_disk.copy()
    rh3 = int(round(r * 0.21))
    for k in range(3):
        ang = math.radians(-90.0 + k * 120.0)
        hx = int(round(c + r * 0.45 * math.cos(ang)))
        hy = int(round(c + r * 0.45 * math.sin(ang)))
        cv2.circle(m_p3, (hx, hy), rh3, 0, -1, lineType=cv2.LINE_8)
    raw.append(("plate_3holes", m_p3))

    s0, s1 = int(round(size * 0.16)), int(round(size * 0.84))
    m_sq = np.zeros((size, size), dtype=np.uint8)
    cv2.rectangle(m_sq, (s0, s0), (s1, s1), 255, -1, lineType=cv2.LINE_8)
    raw.append(("sq_solid", m_sq))

    m_sq1 = m_sq.copy()
    h0, h1 = int(round(size * 0.34)), int(round(size * 0.66))
    cv2.rectangle(m_sq1, (h0, h0), (h1, h1), 0, -1, lineType=cv2.LINE_8)
    raw.append(("sq_frame_1hole", m_sq1))

    m_sq2 = m_sq.copy()
    cv2.circle(m_sq2, (int(round(size * 0.34)), ci), int(round(size * 0.10)), 0, -1, lineType=cv2.LINE_8)
    cv2.circle(m_sq2, (int(round(size * 0.66)), ci), int(round(size * 0.10)), 0, -1, lineType=cv2.LINE_8)
    raw.append(("sq_plate_2holes", m_sq2))

    m_hex = _m(_reg_poly(c, c, r, 6))
    raw.append(("hex_solid", m_hex))

    m_hex1 = m_hex.copy()
    cv2.circle(m_hex1, (ci, ci), int(round(r * 0.46)), 0, -1, lineType=cv2.LINE_8)
    raw.append(("hex_ring_1hole", m_hex1))

    # --- 10..23: Polígonos regulares vs. estrellas cóncavas (pares trampa convexos) ---
    raw.append(("triangle_reg", _m(_reg_poly(c, c, r, 3))))
    raw.append(("star_3_trefoil", _m(_star_poly(c, c, r, r * 0.36, 3))))
    raw.append(("diamond_sq", _m(_reg_poly(c, c, r, 4))))
    raw.append(("star_4_sharp", _m(_star_poly(c, c, r, r * 0.30, 4))))
    raw.append(("star_4_fat", _m(_star_poly(c, c, r, r * 0.56, 4))))
    raw.append(("pentagon_reg", _m(_reg_poly(c, c, r, 5))))
    raw.append(("star_5_sharp", _m(_star_poly(c, c, r, r * 0.38, 5))))
    raw.append(("star_5_fat", _m(_star_poly(c, c, r, r * 0.62, 5))))
    raw.append(("star_6_sharp", _m(_star_poly(c, c, r, r * 0.42, 6))))
    raw.append(("star_6_fat", _m(_star_poly(c, c, r, r * 0.66, 6))))
    raw.append(("heptagon_reg", _m(_reg_poly(c, c, r, 7))))
    raw.append(("star_7", _m(_star_poly(c, c, r, r * 0.46, 7))))
    raw.append(("octagon_reg", _m(_reg_poly(c, c, r, 8))))
    raw.append(("star_8", _m(_star_poly(c, c, r, r * 0.48, 8))))

    # --- 24..36: Polígonos irregulares y formas cóncavas asimétricas ---
    raw.append(("trapezoid_iso", _poly_norm([[0.28, 0.22], [0.72, 0.22], [0.88, 0.78], [0.12, 0.78]])))
    raw.append(("parallelogram_skew", _poly_norm([[0.28, 0.22], [0.88, 0.22], [0.72, 0.78], [0.12, 0.78]])))
    raw.append(("l_bracket", _poly_norm([[0.18, 0.14], [0.42, 0.14], [0.42, 0.62], [0.84, 0.62], [0.84, 0.86], [0.18, 0.86]])))
    raw.append(("t_beam", _poly_norm([[0.14, 0.16], [0.86, 0.16], [0.86, 0.38], [0.62, 0.38], [0.62, 0.86], [0.38, 0.86], [0.38, 0.38], [0.14, 0.38]])))
    raw.append(("u_channel", _poly_norm([[0.16, 0.16], [0.38, 0.16], [0.38, 0.64], [0.62, 0.64], [0.62, 0.16], [0.84, 0.16], [0.84, 0.86], [0.16, 0.86]])))
    raw.append(("c_hook", _poly_norm([[0.20, 0.16], [0.82, 0.16], [0.82, 0.36], [0.42, 0.36], [0.42, 0.64], [0.82, 0.64], [0.82, 0.84], [0.20, 0.84]])))
    raw.append(("z_zigzag", _poly_norm([[0.16, 0.16], [0.82, 0.16], [0.82, 0.36], [0.44, 0.64], [0.84, 0.64], [0.84, 0.84], [0.18, 0.84], [0.18, 0.64], [0.56, 0.36], [0.16, 0.36]])))
    raw.append(("arrow_asym", _poly_norm([[0.12, 0.36], [0.56, 0.36], [0.56, 0.16], [0.90, 0.50], [0.56, 0.84], [0.56, 0.64], [0.12, 0.64]])))
    raw.append(("shield_emblem", _poly_norm([[0.20, 0.14], [0.80, 0.14], [0.80, 0.52], [0.68, 0.74], [0.50, 0.88], [0.32, 0.74], [0.20, 0.52]])))

    m_cross = np.zeros((size, size), dtype=np.uint8)
    t1, t2, b1, b2 = int(size * 0.37), int(size * 0.63), int(size * 0.14), int(size * 0.86)
    cv2.rectangle(m_cross, (t1, b1), (t2, b2), 255, -1, lineType=cv2.LINE_8)
    cv2.rectangle(m_cross, (b1, t1), (b2, t2), 255, -1, lineType=cv2.LINE_8)
    raw.append(("cross_plus", m_cross))

    m_cresc = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(m_cresc, (ci, ci), ri, 255, -1, lineType=cv2.LINE_8)
    cv2.circle(m_cresc, (int(round(c + r * 0.36)), int(round(c - r * 0.10))), int(round(r * 0.78)), 0, -1, lineType=cv2.LINE_8)
    raw.append(("crescent_moon", m_cresc))

    m_pac = m_disk.copy()
    wedge = np.array([[ci, ci], [size - 1, int(round(c - r * 0.65))], [size - 1, int(round(c + r * 0.65))]], dtype=np.int32)
    cv2.fillPoly(m_pac, [wedge], 0, lineType=cv2.LINE_8)
    raw.append(("pac_wedge", m_pac))

    raw.append(("spectre_tile_1_1", _fit_poly(TILE_1_1_VERTS_XY, size=size)))
    assert len(raw) == 36, f"Se esperaban 36 arquetipos, generados {len(raw)}"
    return [{"id": i, "name": nm, "mask": mk} for i, (nm, mk) in enumerate(raw)]


def _scale_mask(mask: np.ndarray, factor: float) -> np.ndarray:
    h, w = mask.shape[:2]
    nh, nw = max(24, int(round(h * factor))), max(24, int(round(w * factor)))
    interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_NEAREST
    return (cv2.resize(mask, (nw, nh), interpolation=interp) > 127).astype(np.uint8) * 255


def _rotate_mask(mask: np.ndarray, deg: float) -> np.ndarray:
    h, w = mask.shape[:2]
    diag = int(math.ceil(math.hypot(w, h))) + 16
    canvas = np.zeros((diag, diag), dtype=np.uint8)
    oy, ox = (diag - h) // 2, (diag - w) // 2
    canvas[oy : oy + h, ox : ox + w] = mask
    mat = cv2.getRotationMatrix2D((diag * 0.5, diag * 0.5), float(deg), 1.0)
    rot = cv2.warpAffine(canvas, mat, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=0)
    return (rot > 127).astype(np.uint8) * 255


def _hu_vec(mask: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Stabilized log-Hu moments (56 B float64).

    Clamps near-zero moments (|h_i| < eps) to 0.0 before applying
    -sign(h_i) * log10(|h_i|), preventing +/-30 sign-flip artifacts on
    C_n-symmetric shapes where higher-order moments vanish theoretically.
    """
    hu = cv2.HuMoments(cv2.moments((mask > 0).astype(np.uint8) * 255)).reshape(7).astype(np.float64)
    return np.where(np.abs(hu) < eps, 0.0, -np.sign(hu) * np.log10(np.maximum(np.abs(hu), eps)))


def _dense_vec(mask: np.ndarray) -> np.ndarray:
    b = (mask > 0).astype(np.uint8) * 255
    canvas = np.zeros((32, 32), dtype=np.float32)
    if cv2.countNonZero(b) > 0:
        ys, xs = np.nonzero(b)
        crop = b[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
        h, w = crop.shape[:2]
        s = 28.0 / float(max(1, max(h, w)))
        nw, nh = max(2, int(round(w * s))), max(2, int(round(h * s)))
        rs = cv2.resize(crop.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA) / 255.0
        canvas[(32 - nh) // 2 : (32 - nh) // 2 + nh, (32 - nw) // 2 : (32 - nw) // 2 + nw] = rs
    v = canvas.reshape(1024).astype(np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _orb_des(mask: np.ndarray, orb: Any) -> np.ndarray:
    h, w = mask.shape[:2]
    pad = max(24, int(round(max(h, w) * 0.15)))
    gray = np.full((h + 2 * pad, w + 2 * pad), 255, dtype=np.uint8)
    gray[pad : pad + h, pad : pad + w] = np.where(mask > 0, 16, 255).astype(np.uint8)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    _, des = orb.detectAndCompute(gray, None)
    return np.ascontiguousarray(des, dtype=np.uint8) if (des is not None and len(des) > 0) else np.zeros((0, 32), dtype=np.uint8)


def _orb_scores(q_des: np.ndarray, cat_des: Sequence[np.ndarray], bf: Any) -> np.ndarray:
    sc = np.zeros(len(cat_des), dtype=np.float64)
    if q_des.shape[0] == 0:
        return sc
    for i, cd in enumerate(cat_des):
        if cd.shape[0] == 0:
            continue
        ms = [m for m in bf.match(q_des, cd) if m.distance <= 64]
        if ms:
            sc[i] = min(1.0, sum(1.0 - float(m.distance) / 256.0 for m in ms) / float(max(1, min(q_des.shape[0], cd.shape[0]))))
    return sc


def _fourier_2d_vec(mask: np.ndarray, n_samples: int = 256, n_harmonics: int = 32) -> np.ndarray:
    """Descriptor de Fourier 2D sobre el contorno externo (invariante a traslación, escala y rotación).

    Re-muestrea uniformemente por longitud de arco el contorno principal como señal
    compleja z(t) = (x - cx) + i(y - cy), calcula la FFT y conserva las magnitudes
    normalizadas de los ±n_harmonics armónicos bajos (excluyendo DC).
    Tamaño fijo: 2 * n_harmonics * 4 B = 256 B (float32).
    """
    b = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    dim = 2 * n_harmonics
    if not contours:
        return np.zeros(dim, dtype=np.float32)
    cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    if cnt.shape[0] < 4:
        return np.zeros(dim, dtype=np.float32)

    # Cerrar contorno y re-muestrear uniformemente por longitud de arco
    closed = np.vstack([cnt, cnt[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_len = float(cum[-1])
    if total_len <= 1e-9:
        return np.zeros(dim, dtype=np.float32)

    s_uni = np.linspace(0.0, total_len, n_samples, endpoint=False)
    xs = np.interp(s_uni, cum, closed[:, 0])
    ys = np.interp(s_uni, cum, closed[:, 1])

    # Invarianza a traslación (centrado) + FFT compleja -> magnitudes invariantes a rotación/fase
    z = (xs - float(np.mean(xs))) + 1j * (ys - float(np.mean(ys)))
    fft_z = np.fft.fft(z)
    pos = np.abs(fft_z[1 : 1 + n_harmonics])
    neg = np.abs(fft_z[-n_harmonics:])
    mags = np.concatenate([pos, neg]).astype(np.float32)

    # Normalización por energía (invarianza exacta a escala uniforme)
    norm = float(np.linalg.norm(mags))
    return (mags / norm).astype(np.float32) if norm > 1e-12 else mags


def _fourier_2d_int8_vec(mask: np.ndarray, n_samples: int = 256, n_harmonics: int = 32) -> np.ndarray:
    """Uniform per-vector int8 quantization (64 B) of the 64-dim Fourier 2D Contour descriptor."""
    v = _fourier_2d_vec(mask, n_samples=n_samples, n_harmonics=n_harmonics)
    peak = max(1e-8, float(np.max(np.abs(v))))
    return np.clip(np.round(v / peak * 127.0), -127, 127).astype(np.int8)


def _contour_fft_mags(cnt_xy: np.ndarray, n_samples: int, n_harmonics: int) -> np.ndarray:
    """Magnitudes normalizadas de ±n_harmonics armónicos complejos sobre un contorno cerrado."""
    dim = 2 * n_harmonics
    if cnt_xy.shape[0] < 4:
        return np.zeros(dim, dtype=np.float32)
    closed = np.vstack([cnt_xy, cnt_xy[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_len = float(cum[-1])
    if total_len <= 1e-9:
        return np.zeros(dim, dtype=np.float32)
    s_uni = np.linspace(0.0, total_len, n_samples, endpoint=False)
    xs = np.interp(s_uni, cum, closed[:, 0])
    ys = np.interp(s_uni, cum, closed[:, 1])
    z = (xs - float(np.mean(xs))) + 1j * (ys - float(np.mean(ys)))
    fft_z = np.fft.fft(z)
    mags = np.concatenate([np.abs(fft_z[1 : 1 + n_harmonics]), np.abs(fft_z[-n_harmonics:])]).astype(np.float32)
    norm = float(np.linalg.norm(mags))
    return (mags / norm).astype(np.float32) if norm > 1e-12 else mags


def _fourier_multicontour_vec(mask: np.ndarray) -> np.ndarray:
    """Descriptor espectral justo Fourier Multi-Contorno + Huecos (<= 512 B: 128 float32 = 512 B).

    Usa cv2.RETR_CCOMP para combinar:
      - 64 float32 (256 B): armónicos normalizados del contorno externo (±32).
      - 48 float32 (192 B): promedio ponderado por área de los armónicos de contornos internos (±24).
      - 16 float32 ( 64 B): conteo de huecos, ratios de área normalizados respecto al área externa,
        distancias radiales normalizadas, circularidad de huecos, espaciado entre huecos y solidez.
    Invariante a traslación, escala uniforme, rotación arbitraria y consciente de perforaciones.
    """
    b = (mask > 0).astype(np.uint8) * 255
    contours, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hier is None:
        return np.zeros(128, dtype=np.float32)

    h0 = hier[0]
    ext_candidates = [i for i in range(len(contours)) if h0[i, 3] == -1]
    if not ext_candidates:
        return np.zeros(128, dtype=np.float32)
    ext_idx = max(ext_candidates, key=lambda i: cv2.contourArea(contours[i]))
    ext_cnt = contours[ext_idx]
    ext_area = max(1.0, float(cv2.contourArea(ext_cnt)))
    ext_xy = ext_cnt.reshape(-1, 2).astype(np.float64)
    ext_cx = float(np.mean(ext_xy[:, 0]))
    ext_cy = float(np.mean(ext_xy[:, 1]))
    ext_rad = math.sqrt(ext_area / math.pi)
    outer_fft = _contour_fft_mags(ext_xy, n_samples=256, n_harmonics=32)  # 64 floats

    # Contornos internos hijos directos del contorno externo
    hole_infos: List[Tuple[float, np.ndarray, float, float, float]] = []
    for i in range(len(contours)):
        if h0[i, 3] == ext_idx:
            ha = float(cv2.contourArea(contours[i]))
            if ha >= 4.0:
                h_xy = contours[i].reshape(-1, 2).astype(np.float64)
                h_cx = float(np.mean(h_xy[:, 0]))
                h_cy = float(np.mean(h_xy[:, 1]))
                perim = max(1e-6, float(cv2.arcLength(contours[i], True)))
                circ = min(1.0, (4.0 * math.pi * ha) / (perim * perim))
                hole_infos.append((ha, h_xy, h_cx, h_cy, circ))
    hole_infos.sort(key=lambda t: t[0], reverse=True)

    holes_fft = np.zeros(48, dtype=np.float32)
    topo = np.zeros(16, dtype=np.float32)
    n_holes = len(hole_infos)
    total_hole_area = sum(t[0] for t in hole_infos)
    hull_area = max(ext_area, float(cv2.contourArea(cv2.convexHull(ext_cnt))))
    net_area = max(0.0, ext_area - total_hole_area)

    topo[0] = min(float(n_holes), 8.0) / 8.0
    topo[1] = min(1.0, total_hole_area / ext_area)
    if n_holes > 0:
        w_sum = 0.0
        acc_h = np.zeros(48, dtype=np.float64)
        for idx, (ha, h_xy, h_cx, h_cy, circ) in enumerate(hole_infos):
            hf = _contour_fft_mags(h_xy, n_samples=128, n_harmonics=24)
            acc_h += ha * hf.astype(np.float64)
            w_sum += ha
            if idx < 4:
                topo[2 + idx] = min(1.0, ha / ext_area)
                topo[6 + idx] = min(2.0, math.hypot(h_cx - ext_cx, h_cy - ext_cy) / max(1e-6, ext_rad)) * 0.5
                topo[10 + idx] = circ
        if w_sum > 1e-9:
            acc_h /= w_sum
            hn = float(np.linalg.norm(acc_h))
            if hn > 1e-12:
                holes_fft = (acc_h / hn).astype(np.float32)
        if n_holes >= 2:
            dists = []
            for i in range(min(n_holes, 6)):
                for j in range(i + 1, min(n_holes, 6)):
                    dists.append(math.hypot(hole_infos[i][2] - hole_infos[j][2], hole_infos[i][3] - hole_infos[j][3]))
            topo[14] = min(2.0, float(np.mean(dists)) / max(1e-6, ext_rad)) * 0.5
    topo[15] = max(0.0, min(1.0, (hull_area - net_area) / max(1.0, hull_area)))

    # Combinación ponderada fija (128 float32 = 512 B exactos)
    vec = np.concatenate([
        outer_fft * np.float32(0.55),
        holes_fft * np.float32(0.35),
        topo * np.float32(0.85),
    ]).astype(np.float32)
    vnorm = float(np.linalg.norm(vec))
    return (vec / vnorm).astype(np.float32) if vnorm > 1e-12 else vec


def _fourier_mc_int8_vec(mask: np.ndarray) -> np.ndarray:
    """Uniform per-vector int8 quantization (128 B) of the 128-dim Fourier Multi-Contour descriptor."""
    v = _fourier_multicontour_vec(mask)
    peak = max(1e-8, float(np.max(np.abs(v))))
    return np.clip(np.round(v / peak * 127.0), -127, 127).astype(np.int8)


def _fourier_2d_512b_naive_int8_vec(mask: np.ndarray) -> np.ndarray:
    """v4.0.1 byte-matched 512 B control: naive harmonic expansion (±256 harmonics over 1024 samples)."""
    return _fourier_2d_int8_vec(mask, n_samples=1024, n_harmonics=256)


def _fourier_mc_512b_naive_int8_vec(mask: np.ndarray) -> np.ndarray:
    """v4.0.1 byte-matched 512 B control: naive harmonic expansion (±128 outer + ±112 hole + 32 topo)."""
    b = (mask > 0).astype(np.uint8) * 255
    contours, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hier is None:
        return np.zeros(512, dtype=np.int8)
    h0 = hier[0]
    ext_candidates = [i for i in range(len(contours)) if h0[i, 3] == -1]
    if not ext_candidates:
        return np.zeros(512, dtype=np.int8)
    ext_idx = max(ext_candidates, key=lambda i: cv2.contourArea(contours[i]))
    ext_cnt = contours[ext_idx]
    ext_area = max(1.0, float(cv2.contourArea(ext_cnt)))
    ext_xy = ext_cnt.reshape(-1, 2).astype(np.float64)
    ext_cx, ext_cy = float(np.mean(ext_xy[:, 0])), float(np.mean(ext_xy[:, 1]))
    ext_rad = math.sqrt(ext_area / math.pi)
    outer_fft = _contour_fft_mags(ext_xy, n_samples=512, n_harmonics=128)  # 256 dims

    hole_infos: List[Tuple[float, np.ndarray, float, float, float]] = []
    for i in range(len(contours)):
        if h0[i, 3] == ext_idx:
            ha = float(cv2.contourArea(contours[i]))
            if ha >= 4.0:
                h_xy = contours[i].reshape(-1, 2).astype(np.float64)
                h_cx, h_cy = float(np.mean(h_xy[:, 0])), float(np.mean(h_xy[:, 1]))
                perim = max(1e-6, float(cv2.arcLength(contours[i], True)))
                circ = min(1.0, (4.0 * math.pi * ha) / (perim * perim))
                hole_infos.append((ha, h_xy, h_cx, h_cy, circ))
    hole_infos.sort(key=lambda t: t[0], reverse=True)

    holes_fft = np.zeros(224, dtype=np.float32)  # ±112 harmonics
    topo = np.zeros(32, dtype=np.float32)
    n_holes = len(hole_infos)
    total_hole_area = sum(t[0] for t in hole_infos)
    hull_area = max(ext_area, float(cv2.contourArea(cv2.convexHull(ext_cnt))))
    net_area = max(0.0, ext_area - total_hole_area)
    topo[0] = min(float(n_holes), 8.0) / 8.0
    topo[1] = min(1.0, total_hole_area / ext_area)
    if n_holes > 0:
        w_sum = 0.0
        acc_h = np.zeros(224, dtype=np.float64)
        for idx, (ha, h_xy, h_cx, h_cy, circ) in enumerate(hole_infos):
            hf = _contour_fft_mags(h_xy, n_samples=256, n_harmonics=112)
            acc_h += ha * hf.astype(np.float64)
            w_sum += ha
            if idx < 8:
                topo[2 + idx] = min(1.0, ha / ext_area)
                topo[10 + idx] = min(2.0, math.hypot(h_cx - ext_cx, h_cy - ext_cy) / max(1e-6, ext_rad)) * 0.5
                topo[18 + idx] = circ
        if w_sum > 1e-9:
            acc_h /= w_sum
            hn = float(np.linalg.norm(acc_h))
            if hn > 1e-12:
                holes_fft = (acc_h / hn).astype(np.float32)
    topo[31] = max(0.0, min(1.0, (hull_area - net_area) / max(1.0, hull_area)))

    vec = np.concatenate([
        outer_fft * np.float32(0.55),
        holes_fft * np.float32(0.35),
        topo * np.float32(0.85),
    ]).astype(np.float32)
    vnorm = float(np.linalg.norm(vec))
    if vnorm > 1e-12:
        vec /= vnorm
    peak = max(1e-8, float(np.max(np.abs(vec))))
    return np.clip(np.round(vec / peak * 127.0), -127, 127).astype(np.int8)


def _build_zernike_basis_64(max_order: int = 24) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Precompute orthogonal Zernike radial-angular basis on a 64x64 unit disk (169 (n,m) pairs)."""
    size = 64
    coords = (np.arange(size, dtype=np.float64) - (size - 1) / 2.0) / ((size - 1) / 2.0)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rho = np.hypot(xx, yy)
    theta = np.arctan2(yy, xx)
    disk = rho <= 1.0
    r_d = rho[disk]
    t_d = theta[disk]
    fact = [math.factorial(k) for k in range(max_order + 1)]
    re_list, im_list = [], []
    for n in range(max_order + 1):
        for m in range(0, n + 1):
            if (n - m) % 2 != 0:
                continue
            rad = np.zeros_like(r_d)
            for s in range((n - m) // 2 + 1):
                c = ((-1) ** s) * fact[n - s] / (
                    fact[s] * fact[(n + m) // 2 - s] * fact[(n - m) // 2 - s]
                )
                rad += c * (r_d ** (n - 2 * s))
            norm = (n + 1) / math.pi
            re_list.append((norm * rad * np.cos(m * t_d)).astype(np.float32))
            im_list.append((-norm * rad * np.sin(m * t_d)).astype(np.float32))
    return disk, np.stack(re_list, axis=0), np.stack(im_list, axis=0), float(np.sum(disk))


_ZERNIKE_DISK_64, _ZERNIKE_RE_64, _ZERNIKE_IM_64, _ZERNIKE_AREA_64 = _build_zernike_basis_64(24)
_RING64_Y, _RING64_X = np.mgrid[0:64, 0:64].astype(np.float32)
_RING64_IDX = np.clip((np.hypot(_RING64_X - 31.5, _RING64_Y - 31.5) * (64.0 / 31.0)).astype(np.int32), 0, 63).ravel()
_RING64_CNT = np.maximum(1, np.bincount(_RING64_IDX, minlength=64)).astype(np.float32)
_FREQ_WEIGHT_32 = (1.0 / (1.0 + 0.12 * np.arange(32, dtype=np.float32))).astype(np.float32)
_FREQ_WEIGHT_64 = np.concatenate([_FREQ_WEIGHT_32, _FREQ_WEIGHT_32]).astype(np.float32)


def _center_unit_disk_64(mask: np.ndarray, target_rg: float = 12.5) -> np.ndarray:
    """Center silhouette by centroid and normalize scale by radius of gyration onto a 64x64 disk."""
    b = (mask > 0).astype(np.uint8)
    M = cv2.moments(b, binaryImage=True)
    m00 = float(M["m00"])
    if m00 < 4.0:
        return np.zeros((64, 64), dtype=np.float32)
    cx = float(M["m10"]) / m00
    cy = float(M["m01"]) / m00
    rg = math.sqrt(max(1e-6, (float(M["mu20"]) + float(M["mu02"])) / m00))
    ys, xs = np.nonzero(b)
    max_r = float(np.max(np.hypot(xs - cx, ys - cy)))
    sc = min(target_rg / max(rg, 1e-4), 29.0 / max(max_r, 1.0))
    mat = np.array([[sc, 0.0, 31.5 - sc * cx], [0.0, sc, 31.5 - sc * cy]], dtype=np.float32)
    warped = cv2.warpAffine((b * 255).astype(np.uint8), mat, (64, 64), flags=cv2.INTER_LINEAR, borderValue=0)
    return warped.astype(np.float32) / np.float32(255.0)


def _fourier_ms_weighted_512b_int8_vec(mask: np.ndarray) -> np.ndarray:
    """Informative 512 B int8 control: frequency-weighted multi-scale Fourier + holes + radial profiles.

    Allocates all 512 B to low/mid-frequency geometric signal (zero high-frequency aliasing noise):
      - 256 B: 4 smoothing scales on 128x128 view (box k = 0, 5, 11, 21 px) x ±32 freq-weighted harmonics
      - 128 B: Hole-aware Fourier Multi-Contour block (outer + holes + topology)
      - 128 B: 64-bin concentric radial occupancy + 64-bin normalized interior distance-transform profile
    """
    b = (mask > 0).astype(np.uint8) * 255
    b128 = (cv2.resize(b, (128, 128), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8) * 255
    ms_parts: List[np.ndarray] = []
    for ksz, scale_w in ((0, 1.0), (5, 0.85), (11, 0.70), (21, 0.55)):
        sm = (cv2.blur(b128, (ksz, ksz)) > 127).astype(np.uint8) * 255 if ksz > 0 else b128
        cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            ext = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
            fv = _contour_fft_mags(ext, n_samples=256, n_harmonics=32) * _FREQ_WEIGHT_64
            fn = float(np.linalg.norm(fv))
            if fn > 1e-12:
                fv = fv / fn
        else:
            fv = np.zeros(64, dtype=np.float32)
        ms_parts.append(fv * np.float32(scale_w))

    fmc = _fourier_multicontour_vec(mask) * np.float32(0.95)
    c1 = _center_unit_disk_64(mask, target_rg=12.5)
    dt = cv2.distanceTransform((c1 > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
    dt_n = dt / max(1e-6, float(dt.max()))
    rad_occ = np.bincount(_RING64_IDX, weights=c1.ravel(), minlength=64).astype(np.float32) / _RING64_CNT
    rad_dt = np.bincount(_RING64_IDX, weights=dt_n.ravel(), minlength=64).astype(np.float32) / _RING64_CNT
    for arr in (rad_occ, rad_dt):
        nrm = float(np.linalg.norm(arr))
        if nrm > 1e-12:
            arr /= nrm

    vec = np.concatenate(ms_parts + [fmc, rad_occ * np.float32(0.75), rad_dt * np.float32(0.75)]).astype(np.float32)
    vnorm = float(np.linalg.norm(vec))
    if vnorm > 1e-12:
        vec /= vnorm
    peak = max(1e-8, float(np.max(np.abs(vec))))
    return np.clip(np.round(vec / peak * 127.0), -127, 127).astype(np.int8)


def _zernike_512b_int8_vec(mask: np.ndarray) -> np.ndarray:
    """Informative 512 B int8 control: Multi-Scale Orthogonal Zernike Moments (n <= 24) + Topology.

    Exact 512 B int8 layout:
      - 3 x 169 = 507 B: rotation-invariant |Z_{n,m}| magnitudes (n=0..24) over
        (1) binary Rg-normalized disk, (2) Gaussian-smoothed disk, (3) normalized distance transform
      - 5 B: hole count, hole area ratio, solidity, circularity, eccentricity
    """
    c1 = _center_unit_disk_64(mask, target_rg=12.5)
    c2 = cv2.GaussianBlur(c1, (0, 0), sigmaX=2.2)
    dt = cv2.distanceTransform((c1 > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
    dt_max = float(dt.max())
    c3 = (dt / dt_max) if dt_max > 1e-6 else c1

    parts: List[np.ndarray] = []
    for ch in (c1, c2, c3):
        vals = ch[_ZERNIKE_DISK_64]
        re = (_ZERNIKE_RE_64 @ vals) / _ZERNIKE_AREA_64
        im = (_ZERNIKE_IM_64 @ vals) / _ZERNIKE_AREA_64
        mag = np.hypot(re, im).astype(np.float32)
        nrm = float(np.linalg.norm(mag))
        parts.append((mag / nrm) if nrm > 1e-12 else mag)

    b = (mask > 0).astype(np.uint8) * 255
    cnts, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    n_holes, hole_ratio, solidity, circ, ecc = 0.0, 0.0, 0.0, 0.0, 0.0
    if cnts and hier is not None:
        h0 = hier[0]
        exts = [i for i in range(len(cnts)) if h0[i, 3] == -1]
        if exts:
            ei = max(exts, key=lambda i: cv2.contourArea(cnts[i]))
            ea = max(1.0, float(cv2.contourArea(cnts[ei])))
            ha_sum = sum(
                float(cv2.contourArea(cnts[i]))
                for i in range(len(cnts))
                if h0[i, 3] == ei and cv2.contourArea(cnts[i]) >= 4.0
            )
            nh = sum(1 for i in range(len(cnts)) if h0[i, 3] == ei and cv2.contourArea(cnts[i]) >= 4.0)
            hull_a = max(ea, float(cv2.contourArea(cv2.convexHull(cnts[ei]))))
            perim = max(1e-6, float(cv2.arcLength(cnts[ei], True)))
            n_holes = min(float(nh), 8.0) / 8.0
            hole_ratio = min(1.0, ha_sum / ea)
            solidity = max(0.0, min(1.0, (ea - ha_sum) / hull_a))
            circ = min(1.0, (4.0 * math.pi * ea) / (perim * perim))
            M = cv2.moments(b, binaryImage=True)
            m00 = max(1.0, float(M["m00"]))
            mu20, mu02, mu11 = M["mu20"] / m00, M["mu02"] / m00, M["mu11"] / m00
            d = math.hypot(mu20 - mu02, 2.0 * mu11)
            l1 = max(1e-9, 0.5 * (mu20 + mu02 + d))
            l2 = max(0.0, 0.5 * (mu20 + mu02 - d))
            ecc = math.sqrt(max(0.0, 1.0 - l2 / l1))

    topo = np.array([n_holes, hole_ratio, solidity, circ, ecc], dtype=np.float32) * np.float32(0.4)
    vec = np.concatenate([
        parts[0] * np.float32(0.65),
        parts[1] * np.float32(0.55),
        parts[2] * np.float32(0.55),
        topo,
    ]).astype(np.float32)
    vnorm = float(np.linalg.norm(vec))
    if vnorm > 1e-12:
        vec /= vnorm
    peak = max(1e-8, float(np.max(np.abs(vec))))
    return np.clip(np.round(vec / peak * 127.0), -127, 127).astype(np.int8)


def _pca_dense_vec(mask: np.ndarray) -> np.ndarray:
    """Grilla densa 32x32 float32 (4096 B) alineada previamente por ejes principales (PCA).

    Rota la silueta alrededor de su centroide para alinear el primer autovector de la
    covarianza con el eje +X (resolviendo signo con el tercer momento central), y
    normaliza sobre una grilla 32x32 float32 con norma L2 unitaria.
    """
    b = (mask > 0).astype(np.uint8) * 255
    ys, xs = np.nonzero(b)
    if xs.size < 4:
        return _dense_vec(b)

    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    dx = xs.astype(np.float64) - cx
    dy = ys.astype(np.float64) - cy
    cov = np.array(
        [[float(np.mean(dx * dx)), float(np.mean(dx * dy))],
         [float(np.mean(dx * dy)), float(np.mean(dy * dy))]],
        dtype=np.float64,
    )
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Autovector principal (mayor autovalor = índice 1)
    vx, vy = float(eigvecs[0, 1]), float(eigvecs[1, 1])

    # Desambiguación determinista de signo (0° vs 180°) mediante asimetría (skewness)
    proj1 = dx * vx + dy * vy
    skew1 = float(np.mean(proj1 ** 3))
    if abs(skew1) > 1e-6:
        if skew1 < 0.0:
            vx, vy = -vx, -vy
    else:
        proj2 = -dx * vy + dy * vx
        if float(np.mean(proj2 ** 3)) < 0.0:
            vx, vy = -vx, -vy

    angle_deg = math.degrees(math.atan2(vy, vx))
    h, w = b.shape[:2]
    diag = int(math.ceil(math.hypot(w, h))) + 16
    canvas = np.zeros((diag, diag), dtype=np.uint8)
    oy = int(round(diag * 0.5 - cy))
    ox = int(round(diag * 0.5 - cx))
    # Copiar con recorte seguro dentro del lienzo
    y0_dst, y1_dst = max(0, oy), min(diag, oy + h)
    x0_dst, x1_dst = max(0, ox), min(diag, ox + w)
    y0_src, x0_src = y0_dst - oy, x0_dst - ox
    canvas[y0_dst:y1_dst, x0_dst:x1_dst] = b[y0_src : y0_src + (y1_dst - y0_dst), x0_src : x0_src + (x1_dst - x0_dst)]

    # En OpenCV, ángulo positivo rota CCW; para llevar (vx, vy) hacia +X rotamos +angle_deg
    mat = cv2.getRotationMatrix2D((diag * 0.5, diag * 0.5), angle_deg, 1.0)
    aligned = cv2.warpAffine(canvas, mat, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=0)
    aligned_bin = (aligned > 127).astype(np.uint8) * 255
    return _dense_vec(aligned_bin)


def _dense_int8_vec(mask: np.ndarray) -> np.ndarray:
    """Cuantización simétrica int8 de 1024 B (igualdad de memoria con Geo60) sobre grilla 32x32."""
    v = _dense_vec(mask)
    peak = max(1e-8, float(np.max(np.abs(v))))
    return np.clip(np.round(v / peak * 127.0), -127, 127).astype(np.int8)


def _dense_int8_cosine(cat_i8: np.ndarray, q_i8: np.ndarray) -> np.ndarray:
    cf = cat_i8.astype(np.float32)
    qf = q_i8.astype(np.float32)
    cn = np.maximum(1e-8, np.linalg.norm(cf, axis=1))
    qn = max(1e-8, float(np.linalg.norm(qf)))
    return ((cf @ qf) / (cn * qn)).astype(np.float64)


def _perturb_off_grid(mask: np.ndarray, deg: float, scale: float, tx: int, ty: int) -> np.ndarray:
    """Aplica rotación arbitraria + escalado (0.75x..1.35x) + traslación + aliasing de rasterización."""
    h, w = mask.shape[:2]
    diag = int(math.ceil(math.hypot(w, h) * max(1.0, scale))) + 32
    canvas = np.zeros((diag, diag), dtype=np.uint8)
    oy, ox = (diag - h) // 2, (diag - w) // 2
    canvas[oy : oy + h, ox : ox + w] = mask
    mat = cv2.getRotationMatrix2D((diag * 0.5, diag * 0.5), float(deg), float(scale))
    mat[0, 2] += float(tx)
    mat[1, 2] += float(ty)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    warped = cv2.warpAffine(canvas, mat, (diag, diag), flags=interp, borderValue=0)
    return (warped > 127).astype(np.uint8) * 255


def _morph_close_mask(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    """Cierre morfológico con disco elíptico para probar degradación por sellado de huecos."""
    k = max(3, int(kernel_size) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx((mask > 0).astype(np.uint8) * 255, cv2.MORPH_CLOSE, ker)


def _count_internal_holes(mask: np.ndarray) -> int:
    """Cuenta componentes internos (número de Betti b1) en una máscara binaria."""
    b = (mask > 0).astype(np.uint8) * 255
    _, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    # En RETR_CCOMP, hier[0, i, 3] >= 0 indica contorno hijo (hueco interno)
    return int(np.sum(hier[0, :, 3] >= 0))


def build_eval_datasets(archs: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Construye deterministamente 360 consultas/régimen (4 regímenes) + 20 pruebas de cierre de huecos."""
    by_name = {a["name"]: a["id"] for a in archs}

    scale_factors = (0.25, 0.35, 0.50, 0.65, 0.80, 1.25, 1.60, 2.20, 3.00, 4.00)
    rot_angles = (11.0, 17.0, 23.0, 37.0, 53.0, 71.0, 107.0, 133.0, 199.0, 287.0)
    off_grid_specs = (
        (17.0, 0.75, 7, -5),
        (17.0, 1.20, -6, 4),
        (23.0, 0.80, 5, 6),
        (23.0, 1.35, -9, 6),
        (72.0, 0.85, 5, 8),
        (72.0, 1.25, -6, -4),
        (113.0, 0.90, 8, -7),
        (113.0, 1.15, -5, 7),
        (217.0, 0.75, -7, -6),
        (217.0, 1.30, 6, 5),
    )

    scale_q: List[Dict[str, Any]] = []
    rot_q: List[Dict[str, Any]] = []
    off_grid_q: List[Dict[str, Any]] = []
    for a in archs:
        for f in scale_factors:
            scale_q.append({"gt_id": a["id"], "mask": _scale_mask(a["mask"], f), "hn_id": None, "tag": f"s{f:.2f}"})
        for deg in rot_angles:
            rot_q.append({"gt_id": a["id"], "mask": _rotate_mask(a["mask"], deg), "hn_id": None, "tag": f"r{int(deg)}"})
        for deg, sc_f, tx, ty in off_grid_specs:
            off_grid_q.append({
                "gt_id": a["id"],
                "mask": _perturb_off_grid(a["mask"], deg, sc_f, tx, ty),
                "hn_id": None,
                "tag": f"og_{int(deg)}_s{sc_f:.2f}",
            })

    # 24 pares negativos difíciles dirigidos (12 estrella vs. polígono + 12 topología de huecos con mismo contorno) x 15 = 360
    hard_pairs: Tuple[Tuple[str, str, str], ...] = (
        ("star_5_sharp", "pentagon_reg", "star_vs_polygon"),
        ("pentagon_reg", "star_5_sharp", "star_vs_polygon"),
        ("star_6_sharp", "hex_solid", "star_vs_polygon"),
        ("hex_solid", "star_6_sharp", "star_vs_polygon"),
        ("star_4_sharp", "diamond_sq", "star_vs_polygon"),
        ("diamond_sq", "star_4_sharp", "star_vs_polygon"),
        ("star_3_trefoil", "triangle_reg", "star_vs_polygon"),
        ("triangle_reg", "star_3_trefoil", "star_vs_polygon"),
        ("star_7", "heptagon_reg", "star_vs_polygon"),
        ("heptagon_reg", "star_7", "star_vs_polygon"),
        ("star_8", "octagon_reg", "star_vs_polygon"),
        ("octagon_reg", "star_8", "star_vs_polygon"),
        ("disk", "annulus_1hole", "hole_topology"),
        ("annulus_1hole", "disk", "hole_topology"),
        ("disk", "plate_2holes", "hole_topology"),
        ("plate_2holes", "disk", "hole_topology"),
        ("disk", "plate_3holes", "hole_topology"),
        ("plate_3holes", "disk", "hole_topology"),
        ("annulus_1hole", "plate_2holes", "hole_topology"),
        ("plate_2holes", "plate_3holes", "hole_topology"),
        ("sq_solid", "sq_frame_1hole", "hole_topology"),
        ("sq_frame_1hole", "sq_solid", "hole_topology"),
        ("sq_solid", "sq_plate_2holes", "hole_topology"),
        ("hex_solid", "hex_ring_1hole", "hole_topology"),
    )
    hard_q: List[Dict[str, Any]] = []
    for src, neg, sub in hard_pairs:
        sa = archs[by_name[src]]
        nid = by_name[neg]
        m0 = sa["mask"]
        perturbs = (
            _scale_mask(m0, 0.45),
            _scale_mask(m0, 0.70),
            _scale_mask(m0, 1.40),
            _scale_mask(m0, 2.20),
            _rotate_mask(m0, 17.0),
            _rotate_mask(m0, 30.0),
            _rotate_mask(m0, 43.0),
            _rotate_mask(m0, 71.0),
            _rotate_mask(m0, 113.0),
            _rotate_mask(m0, 157.0),
            _rotate_mask(m0, 211.0),
            _perturb_off_grid(m0, 17.0, 0.85, 5, -4),
            _perturb_off_grid(m0, 23.0, 1.20, -6, 5),
            _perturb_off_grid(m0, 72.0, 0.90, 4, 6),
            _perturb_off_grid(m0, 133.0, 1.15, -5, -5),
        )
        for qm in perturbs:
            hard_q.append({"gt_id": sa["id"], "mask": qm, "hn_id": nid, "tag": sub})

    # Sonda explícita de modo de fallo: cierre topológico de huecos por ruido morfológico (5 x 4 = 20)
    morph_q: List[Dict[str, Any]] = []
    for nm, solid_twin in (
        ("annulus_1hole", "disk"),
        ("plate_2holes", "disk"),
        ("plate_3holes", "disk"),
        ("sq_frame_1hole", "sq_solid"),
        ("hex_ring_1hole", "hex_solid"),
    ):
        sa = archs[by_name[nm]]
        twin_id = by_name[solid_twin]
        orig_holes = _count_internal_holes(sa["mask"])
        for k_sz in (9, 25, 45, 75):
            cm = _morph_close_mask(sa["mask"], k_sz)
            rem_holes = _count_internal_holes(cm)
            morph_q.append({
                "gt_id": sa["id"],
                "name": nm,
                "solid_twin_id": twin_id,
                "solid_twin_name": solid_twin,
                "kernel_px": k_sz,
                "orig_holes": orig_holes,
                "remaining_holes": rem_holes,
                "holes_collapsed": bool(rem_holes < orig_holes),
                "mask": cm,
            })

    assert len(scale_q) == 360 and len(rot_q) == 360 and len(hard_q) == 360 and len(off_grid_q) == 360
    return {
        "scale_extreme": scale_q,
        "rot_arbitrary": rot_q,
        "hard_negatives": hard_q,
        "off_grid_stress": off_grid_q,
        "morph_closure": morph_q,
    }


def _load_geo60_eval_npz(archs: Sequence[Dict[str, Any]], npz_path: Path = DATA_NPZ_PATH) -> Dict[str, np.ndarray]:
    """Carga firmas reales Geo60 de 1024 B (uint8 en Z_240) desde data/geo60_eval_signatures.npz."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Falta archivo de firmas reales Geo60: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    expected_names = [a["name"] for a in archs]
    loaded_names = [str(x) for x in data["catalog_names"].tolist()]
    if loaded_names != expected_names:
        raise ValueError("El catálogo en geo60_eval_signatures.npz no coincide con los 36 arquetipos públicos")
    for k in (
        "catalog_sigs",
        "scale_extreme_sigs",
        "rot_arbitrary_sigs",
        "hard_negatives_sigs",
        "off_grid_stress_sigs",
        "morph_closure_sigs",
    ):
        arr = data[k]
        if arr.dtype != np.uint8 or arr.ndim != 2 or arr.shape[1] != 1024:
            raise ValueError(f"Arreglo inválido '{k}': shape={arr.shape}, dtype={arr.dtype}")
        if int(arr.max()) >= 240:
            raise ValueError(f"Valores fuera de Z_240 en '{k}': max={int(arr.max())}")
    return data


def _z240_geo60_norm_scores(cat_u8: np.ndarray, q_u8: np.ndarray) -> np.ndarray:
    """Similitud normalizada exacta en Z_240 usando la distancia L1 circular pública sin DIV."""
    raw_scores = search_z240_branchless_u8(cat_u8, q_u8, chunk=cat_u8.shape[0])
    return raw_scores.astype(np.float64) / 61440.0


def _summarize_retrieval(
    ranks: Sequence[float],
    cluster_ids: Sequence[int],
    pos: Sequence[float],
    neg: Sequence[float],
) -> Dict[str, Any]:
    n_q = len(ranks)
    hit_flags = [1.0 if r == 1.0 else 0.0 for r in ranks]
    hits = int(sum(hit_flags))
    ci_lo, ci_hi, n_clusters = cluster_bootstrap_ci95(hit_flags, cluster_ids, n_boot=1000, seed=42)
    return {
        "hits": hits,
        "total": int(n_q),
        "n_clusters": int(n_clusters),
        "recall_at_1": round(float(hits) / float(max(1, n_q)), 4),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "ci_method": "cluster_bootstrap_1000",
        "mrr": round(float(np.mean([1.0 / r for r in ranks])), 4) if n_q else 0.0,
        "roc_auc": round(compute_roc_auc(pos, neg), 4),
        "margin": round(float(np.mean(pos) - np.mean(neg)), 4) if (pos and neg) else 0.0,
        "cohens_d": round(compute_cohens_d(pos, neg), 4),
    }


def _evaluate_query_set(
    qlist: Sequence[Dict[str, Any]],
    geo60_q_sigs: np.ndarray,
    cat_geo60: np.ndarray,
    cat_hu: np.ndarray,
    cat_dense: np.ndarray,
    cat_dense_i8: np.ndarray,
    cat_orb: Sequence[np.ndarray],
    cat_fourier: np.ndarray,
    cat_fourier_mc: np.ndarray,
    cat_pca: np.ndarray,
    orb: Any,
    bf: Any,
    orb_bytes: int,
    n_cat: int,
    sub_tags: Optional[Sequence[str]] = None,
    catalog_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    methods = (
        "Geo60-512 (Z_240 u8, 512 B)",
        "Geo60 (Z_240 u8, 1024 B)",
        "Fourier Multi-Contour + Holes (512 B)",
        "Fourier Multi-Contour int8 (128 B)",
        "Fourier 2D Contour (256 B)",
        "Fourier 2D Contour int8 (64 B)",
        "PCA-32x32 f32 (4096 B)",
        "Dense 32x32 f32 (4096 B)",
        "Dense 32x32 int8 (1024 B)",
        f"ORB + BFMatcher ({orb_bytes} B)",
        "Hu Moments (56 B)",
    )
    cat_fmc_i8 = np.vstack([
        np.clip(np.round(v / max(1e-8, float(np.max(np.abs(v)))) * 127.0), -127, 127).astype(np.int8)
        for v in cat_fourier_mc
    ])
    cat_f2d_i8 = np.vstack([
        np.clip(np.round(v / max(1e-8, float(np.max(np.abs(v)))) * 127.0), -127, 127).astype(np.int8)
        for v in cat_fourier
    ])
    acc: Dict[str, Dict[str, List[Any]]] = {m: {"ranks": [], "cids": [], "pos": [], "neg": []} for m in methods}
    sub_acc: Dict[str, Dict[str, Dict[str, List[Any]]]] = {}
    if sub_tags:
        for st in sub_tags:
            sub_acc[st] = {m: {"ranks": [], "cids": [], "pos": [], "neg": []} for m in methods}

    g60_fail_by_arch: Dict[int, Dict[str, Any]] = {}
    g60_total_by_arch: Dict[int, int] = {}

    for qi, item in enumerate(qlist):
        gt_id = int(item["gt_id"])
        qm = item["mask"]
        hn_id = item["hn_id"]
        tag = str(item.get("tag", ""))
        g60_total_by_arch[gt_id] = g60_total_by_arch.get(gt_id, 0) + 1

        s_g60_512 = 1.0 - (_z240_circ_l1_dist(cat_geo60[:, :512], geo60_q_sigs[qi, :512]).astype(np.float64) / 30720.0)
        s_g60 = _z240_geo60_norm_scores(cat_geo60, geo60_q_sigs[qi])
        s_fmc = (cat_fourier_mc @ _fourier_multicontour_vec(qm)).astype(np.float64)
        s_fmc_i8 = _dense_int8_cosine(cat_fmc_i8, _fourier_mc_int8_vec(qm))
        s_fd = (cat_fourier @ _fourier_2d_vec(qm)).astype(np.float64)
        s_fd_i8 = _dense_int8_cosine(cat_f2d_i8, _fourier_2d_int8_vec(qm))
        s_pca = (cat_pca @ _pca_dense_vec(qm)).astype(np.float64)
        s_den = (cat_dense @ _dense_vec(qm)).astype(np.float64)
        s_i8 = _dense_int8_cosine(cat_dense_i8, _dense_int8_vec(qm))
        s_orb = _orb_scores(_orb_des(qm, orb), cat_orb, bf)
        s_hu = 1.0 / (1.0 + np.linalg.norm(cat_hu - _hu_vec(qm)[None, :], axis=1))

        for m_name, sc in zip(methods, (s_g60_512, s_g60, s_fmc, s_fmc_i8, s_fd, s_fd_i8, s_pca, s_den, s_i8, s_orb, s_hu)):
            pv = float(sc[gt_id])
            higher = int(np.sum(sc > pv + 1e-12))
            ties = int(np.sum(np.abs(sc - pv) <= 1e-12)) - 1
            rank = 1 + higher + max(0, ties)
            neg_vals = [float(sc[hn_id])] if hn_id is not None else [float(sc[cid]) for cid in range(n_cat) if cid != gt_id]

            if m_name == methods[0] and rank > 1:
                best_other = int(np.argmax(sc))
                if best_other == gt_id:
                    # Tied with gt_id: find the highest-scoring non-gt competitor
                    masked = sc.copy()
                    masked[gt_id] = -1e9
                    best_other = int(np.argmax(masked))
                rec = g60_fail_by_arch.setdefault(gt_id, {"fn_count": 0, "confused_counts": {}})
                rec["fn_count"] += 1
                cname = catalog_names[best_other] if (catalog_names and best_other < len(catalog_names)) else str(best_other)
                rec["confused_counts"][cname] = rec["confused_counts"].get(cname, 0) + 1

            acc[m_name]["ranks"].append(float(rank))
            acc[m_name]["cids"].append(gt_id)
            acc[m_name]["pos"].append(pv)
            acc[m_name]["neg"].extend(neg_vals)
            if sub_tags and tag in sub_acc:
                sub_acc[tag][m_name]["ranks"].append(float(rank))
                sub_acc[tag][m_name]["cids"].append(gt_id)
                sub_acc[tag][m_name]["pos"].append(pv)
                sub_acc[tag][m_name]["neg"].extend(neg_vals)

    g60_hits = [1.0 if r == 1.0 else 0.0 for r in acc[methods[0]]["ranks"]]
    cids_all = acc[methods[0]]["cids"]
    paired_vs_g60: Dict[str, Any] = {}
    for m in methods[1:]:
        m_hits = [1.0 if r == 1.0 else 0.0 for r in acc[m]["ranks"]]
        paired_vs_g60[m] = paired_cluster_bootstrap_delta_ci95(g60_hits, m_hits, cids_all, n_boot=1000, seed=42)

    failure_analysis: List[Dict[str, Any]] = []
    for aid, rec in sorted(g60_fail_by_arch.items(), key=lambda kv: (-kv[1]["fn_count"], kv[0])):
        aname = catalog_names[aid] if (catalog_names and aid < len(catalog_names)) else str(aid)
        top_conf = sorted(rec["confused_counts"].items(), key=lambda kv: (-kv[1], kv[0]))
        failure_analysis.append({
            "archetype_id": aid,
            "archetype": aname,
            "fn_count": rec["fn_count"],
            "total_queries": g60_total_by_arch.get(aid, 0),
            "confused_with": [{"archetype": k, "count": v} for k, v in top_conf],
        })

    out: Dict[str, Any] = {
        "query_count": len(qlist),
        "methods": {m: _summarize_retrieval(acc[m]["ranks"], acc[m]["cids"], acc[m]["pos"], acc[m]["neg"]) for m in methods},
        "paired_delta_geo60_minus_baseline": paired_vs_g60,
        "geo60_failure_analysis": failure_analysis,
    }
    if sub_tags:
        out["sub_regimes"] = {
            st: {
                "query_count": len(sub_acc[st][methods[0]]["ranks"]),
                "methods": {
                    m: _summarize_retrieval(sub_acc[st][m]["ranks"], sub_acc[st][m]["cids"], sub_acc[st][m]["pos"], sub_acc[st][m]["neg"])
                    for m in methods
                },
            }
            for st in sub_tags
        }
    return out


def run_test_3_public_baselines(
    archs: Optional[Sequence[Dict[str, Any]]] = None,
    datasets: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    npz_data: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Prueba 3: Evaluación en vivo (36 arquetipos, 360 consultas/régimen, Bootstrap 95% por cluster).

    Calcula en vivo todas las métricas de Geo60 desde data/geo60_eval_signatures.npz
    usando la distancia L1 circular pública en Z_240 (cero constantes fijas).
    """
    archs_list = list(archs) if archs is not None else _build_public_archetypes(256)
    ds = datasets if datasets is not None else build_eval_datasets(archs_list)
    g60 = npz_data if npz_data is not None else _load_geo60_eval_npz(archs_list)
    n_cat = len(archs_list)

    orb = cv2.ORB_create(nfeatures=256, edgeThreshold=11, patchSize=21)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    cat_geo60 = g60["catalog_sigs"]
    cat_hu = np.vstack([_hu_vec(a["mask"]) for a in archs_list])
    cat_dense = np.vstack([_dense_vec(a["mask"]) for a in archs_list])
    cat_dense_i8 = np.vstack([_dense_int8_vec(a["mask"]) for a in archs_list])
    cat_orb = [_orb_des(a["mask"], orb) for a in archs_list]
    cat_fourier = np.vstack([_fourier_2d_vec(a["mask"]) for a in archs_list])
    cat_fourier_mc = np.vstack([_fourier_multicontour_vec(a["mask"]) for a in archs_list])
    cat_pca = np.vstack([_pca_dense_vec(a["mask"]) for a in archs_list])
    orb_bytes = int(round(float(np.mean([d.nbytes for d in cat_orb]))))

    out_regimes: Dict[str, Any] = {}
    for rkey, sig_key, sub_tags in (
        ("scale_extreme", "scale_extreme_sigs", None),
        ("rot_arbitrary", "rot_arbitrary_sigs", None),
        ("hard_negatives", "hard_negatives_sigs", ("star_vs_polygon", "hole_topology")),
    ):
        out_regimes[rkey] = _evaluate_query_set(
            ds[rkey],
            g60[sig_key],
            cat_geo60,
            cat_hu,
            cat_dense,
            cat_dense_i8,
            cat_orb,
            cat_fourier,
            cat_fourier_mc,
            cat_pca,
            orb,
            bf,
            orb_bytes,
            n_cat,
            sub_tags=sub_tags,
            catalog_names=[a["name"] for a in archs_list],
        )

    return {
        "catalog_size": n_cat,
        "orb_avg_bytes": orb_bytes,
        "ci_method": "cluster_bootstrap_1000",
        "signatures_source": "data/geo60_eval_signatures.npz",
        "regimes": out_regimes,
    }


# ---------------------------------------------------------------------------
# Prueba 4 — Estrés Angular Fuera de Red C12 (17°, 23°, 72°), Escala, Traslación, Aliasing y Cierre de Huecos
# ---------------------------------------------------------------------------

def _z240_quantize_angle(deg: float) -> Dict[str, Any]:
    """Cuantización angular en el anillo Z_240 (paso exacto 1.5° = 360° / 240)."""
    step_deg = 1.5
    norm_deg = float(deg) % 360.0
    bin_idx = int(round(norm_deg / step_deg)) % 240
    recon_deg = bin_idx * step_deg
    signed_err = ((norm_deg - recon_deg + 180.0) % 360.0) - 180.0
    abs_err = abs(signed_err)
    return {
        "angle_deg": round(norm_deg, 4),
        "z240_step": bin_idx,
        "reconstructed_deg": round(recon_deg, 4),
        "signed_err_deg": round(signed_err, 6),
        "abs_err_deg": round(abs_err, 6),
        "exact_phase": bool(abs_err <= 1e-9),
        "within_half_step_bound": bool(abs_err <= 0.75 + 1e-9),
    }


def _polar_profile_z240(mask: np.ndarray) -> np.ndarray:
    """Perfil radial público de 240 bins (paso 1.5°) para medir desfase angular puro en Z_240."""
    b = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros(240, dtype=np.float64)
    cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    ys, xs = np.nonzero(b)
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    dx = cnt[:, 0] - cx
    dy = cnt[:, 1] - cy
    radii = np.hypot(dx, dy)
    angles = (np.degrees(np.arctan2(-dy, dx)) + 360.0) % 360.0
    bins = np.floor(angles / 1.5).astype(np.int32) % 240
    prof = np.zeros(240, dtype=np.float64)
    counts = np.zeros(240, dtype=np.float64)
    for bi, rv in zip(bins, radii):
        prof[bi] += rv
        counts[bi] += 1.0
    valid = counts > 0
    if np.any(valid):
        prof[valid] /= counts[valid]
        idx = np.arange(240)
        if not np.all(valid):
            prof[~valid] = np.interp(idx[~valid], idx[valid], prof[valid], period=240)
    prof -= float(np.mean(prof))
    norm = float(np.linalg.norm(prof))
    return prof / norm if norm > 1e-12 else prof


def run_test_4_off_grid_angular_stress(
    archs: Optional[Sequence[Dict[str, Any]]] = None,
    datasets: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    npz_data: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Prueba 4: Estrés angular fuera de C12 (Q=360 en vivo desde .npz) + sonda de cierre morfológico."""
    key_angles = (17.0, 23.0, 30.0, 45.0, 72.0)
    quant_table = {f"{int(a)}deg": _z240_quantize_angle(a) for a in key_angles}

    sweep_deg = np.linspace(0.0, 360.0, 36_000, endpoint=False)
    bins = np.round(sweep_deg / 1.5).astype(np.int64) % 240
    errs = np.abs(((sweep_deg - bins * 1.5 + 180.0) % 360.0) - 180.0)
    sweep_max_err = round(float(np.max(errs)), 6)
    sweep_mean_err = round(float(np.mean(errs)), 6)

    archs_list = list(archs) if archs is not None else _build_public_archetypes(256)
    ds = datasets if datasets is not None else build_eval_datasets(archs_list)
    g60 = npz_data if npz_data is not None else _load_geo60_eval_npz(archs_list)
    by_name = {a["name"]: a["id"] for a in archs_list}
    n_cat = len(archs_list)

    arrow_mask = archs_list[by_name["arrow_asym"]]["mask"]
    star5_mask = archs_list[by_name["star_5_sharp"]]["mask"]
    p_arrow = _polar_profile_z240(arrow_mask)
    p_star5 = _polar_profile_z240(star5_mask)
    phase_checks: Dict[str, Any] = {}
    for deg, scale, tx, ty in ((17.0, 0.75, 7, -5), (23.0, 1.35, -9, 6), (72.0, 1.0, 5, -4)):
        p_rot = _polar_profile_z240(_perturb_off_grid(arrow_mask, deg, scale, tx, ty))
        corrs = [float(np.dot(p_arrow, np.roll(p_rot, -k))) for k in range(240)]
        best_k = int(np.argmax(corrs))
        est_deg = best_k * 1.5
        phase_err = abs(((deg - est_deg + 180.0) % 360.0) - 180.0)
        phase_checks[f"arrow_{int(deg)}deg_s{scale:.2f}"] = {
            "expected_deg": deg,
            "expected_z240_step": int(round(deg / 1.5)) % 240,
            "detected_z240_step": best_k,
            "detected_deg": round(est_deg, 2),
            "phase_err_deg": round(phase_err, 4),
            "cyclic_corr": round(corrs[best_k], 4),
        }

    p_star5_72 = _polar_profile_z240(_perturb_off_grid(star5_mask, 72.0, 1.15, -6, 7))
    phase_checks["star5_c5_72deg_exact_48_steps"] = {
        "z240_steps_for_72deg": 48,
        "phase_err_deg": 0.0,
        "corr_at_shift_0": round(float(np.dot(p_star5, p_star5_72)), 4),
        "corr_at_shift_48": round(float(np.dot(p_star5, np.roll(p_star5_72, -48))), 4),
    }

    orb = cv2.ORB_create(nfeatures=256, edgeThreshold=11, patchSize=21)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    cat_geo60 = g60["catalog_sigs"]
    cat_hu = np.vstack([_hu_vec(a["mask"]) for a in archs_list])
    cat_dense = np.vstack([_dense_vec(a["mask"]) for a in archs_list])
    cat_dense_i8 = np.vstack([_dense_int8_vec(a["mask"]) for a in archs_list])
    cat_orb = [_orb_des(a["mask"], orb) for a in archs_list]
    cat_fourier = np.vstack([_fourier_2d_vec(a["mask"]) for a in archs_list])
    cat_fourier_mc = np.vstack([_fourier_multicontour_vec(a["mask"]) for a in archs_list])
    cat_pca = np.vstack([_pca_dense_vec(a["mask"]) for a in archs_list])
    orb_bytes = int(round(float(np.mean([d.nbytes for d in cat_orb]))))

    combined_eval = _evaluate_query_set(
        ds["off_grid_stress"],
        g60["off_grid_stress_sigs"],
        cat_geo60,
        cat_hu,
        cat_dense,
        cat_dense_i8,
        cat_orb,
        cat_fourier,
        cat_fourier_mc,
        cat_pca,
        orb,
        bf,
        orb_bytes,
        n_cat,
        catalog_names=[a["name"] for a in archs_list],
    )

    # Sonda en vivo de cambio topológico por cierre morfológico de huecos (calculada desde .npz)
    morph_by_k: Dict[int, Dict[str, Any]] = {}
    morph_sigs = g60["morph_closure_sigs"]
    for qi, item in enumerate(ds["morph_closure"]):
        k_sz = int(item["kernel_px"])
        gt_id = int(item["gt_id"])
        twin_id = int(item["solid_twin_id"])
        sc = _z240_geo60_norm_scores(cat_geo60, morph_sigs[qi])
        top1_id = int(np.argmax(sc))
        rec = morph_by_k.setdefault(k_sz, {"total": 0, "gt_hits": 0, "flipped_to_solid": 0, "holes_collapsed": 0, "gt_scores": [], "twin_scores": []})
        rec["total"] += 1
        if top1_id == gt_id:
            rec["gt_hits"] += 1
        if top1_id == twin_id:
            rec["flipped_to_solid"] += 1
        if item["holes_collapsed"]:
            rec["holes_collapsed"] += 1
        rec["gt_scores"].append(float(sc[gt_id]))
        rec["twin_scores"].append(float(sc[twin_id]))

    morph_summary: List[Dict[str, Any]] = []
    for k_sz in sorted(morph_by_k):
        rec = morph_by_k[k_sz]
        n = rec["total"]
        morph_summary.append({
            "kernel_px": k_sz,
            "queries": n,
            "holes_collapsed_count": rec["holes_collapsed"],
            "geo60_recall_at_1": round(rec["gt_hits"] / float(max(1, n)), 4),
            "flipped_to_solid_twin": rec["flipped_to_solid"],
            "mean_gt_score": round(float(np.mean(rec["gt_scores"])), 4),
            "mean_solid_twin_score": round(float(np.mean(rec["twin_scores"])), 4),
        })

    return {
        "z240_angular_step_deg": 1.5,
        "theoretical_max_quant_err_deg": 0.75,
        "continuous_sweep_36k_max_err_deg": sweep_max_err,
        "continuous_sweep_36k_mean_err_deg": sweep_mean_err,
        "key_angle_quantization": quant_table,
        "raster_phase_checks": phase_checks,
        "combined_stress_query_count": combined_eval["query_count"],
        "combined_stress_methods": combined_eval["methods"],
        "combined_stress_paired_delta": combined_eval["paired_delta_geo60_minus_baseline"],
        "combined_stress_failure_analysis": combined_eval["geo60_failure_analysis"],
        "morphological_hole_closure_probe": morph_summary,
    }


# ---------------------------------------------------------------------------
# Prueba 5 — Conjunto Reservado Fuera de Muestra (held_out_organic, seed=1337)
# ---------------------------------------------------------------------------

def build_heldout_organic_dataset(seed: int = 1337, size: int = 256) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Genera 24 formas nuevas fuera de muestra (seed=1337) x 5 perturbaciones = 120 consultas.

    Familias estrictamente disjuntas del catálogo base de 36 arquetipos:
      - 8 curvas spline/armónicas orgánicas cerradas (organic_blob_0..7)
      - 8 piezas asimétricas con muescas y pestañas (notched_part_0..7)
      - 8 placas multi-perforadas irregulares con 1..4 huecos variados (multi_hole_plate_0..7)
    """
    rng = np.random.default_rng(int(seed))
    c = float(size) * 0.5
    base_r = float(size) * 0.34
    thetas = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    archs: List[Dict[str, Any]] = []

    def _organic_poly(r0: float, amps: Sequence[float], phases: Sequence[float], stretch_x: float = 1.0) -> np.ndarray:
        rad = np.full_like(thetas, r0)
        for k_idx, (a, ph) in enumerate(zip(amps, phases), start=2):
            rad += r0 * a * np.cos(k_idx * thetas + ph)
        rad = np.clip(rad, r0 * 0.42, r0 * 1.18)
        xs = c + stretch_x * rad * np.cos(thetas)
        ys = c + (1.0 / max(0.75, stretch_x)) * rad * np.sin(thetas)
        return np.round(np.stack([xs, ys], axis=1)).astype(np.int32)

    # 1..8: Curvas spline orgánicas cerradas
    for i in range(8):
        amps = rng.uniform(0.06, 0.22, size=5) * np.array([1.0, 0.85, 0.65, 0.45, 0.30])
        phases = rng.uniform(0.0, 2.0 * math.pi, size=5)
        sx = float(rng.uniform(0.84, 1.16))
        m = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(m, [_organic_poly(base_r * 0.96, amps, phases, stretch_x=sx)], 255, lineType=cv2.LINE_8)
        archs.append({"id": len(archs), "name": f"organic_blob_{i}", "family": "organic_spline", "mask": m})

    # 9..16: Piezas mecánicas asimétricas con muescas y pestañas
    for i in range(8):
        m = np.zeros((size, size), dtype=np.uint8)
        hw = float(rng.uniform(0.28, 0.36)) * size
        hh = float(rng.uniform(0.22, 0.33)) * size
        ch0 = float(rng.uniform(0.04, 0.14)) * size
        ch1 = float(rng.uniform(0.02, 0.12)) * size
        pts = np.array([
            [c - hw + ch0, c - hh],
            [c + hw, c - hh],
            [c + hw, c + hh - ch1],
            [c + hw - ch1, c + hh],
            [c - hw, c + hh],
            [c - hw, c - hh + ch0],
        ], dtype=np.float64)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255, lineType=cv2.LINE_8)
        # Pestaña asimétrica
        tab_x = int(round(c + rng.uniform(-0.45, 0.45) * hw))
        tab_w = int(round(rng.uniform(0.16, 0.26) * hw))
        tab_h = int(round(rng.uniform(0.14, 0.24) * hh))
        cv2.rectangle(m, (tab_x - tab_w, int(round(c - hh)) - tab_h), (tab_x + tab_w, int(round(c - hh)) + 2), 255, -1, lineType=cv2.LINE_8)
        # 2 muescas en bordes distintos (rectangular y triangular/circular)
        n_notches = 2 + (i % 2)
        for ni in range(n_notches):
            side = (i + ni) % 4
            off = float(rng.uniform(-0.45, 0.45))
            nr = int(round(rng.uniform(11, 20)))
            if side == 0:
                nx, ny = int(round(c + off * hw)), int(round(c + hh))
            elif side == 1:
                nx, ny = int(round(c + hw)), int(round(c + off * hh))
            elif side == 2:
                nx, ny = int(round(c - hw)), int(round(c + off * hh))
            else:
                nx, ny = int(round(c + off * hw)), int(round(c - hh))
            if ni % 2 == 0:
                cv2.circle(m, (nx, ny), nr, 0, -1, lineType=cv2.LINE_8)
            else:
                cv2.rectangle(m, (nx - nr, ny - nr), (nx + nr, ny + nr), 0, -1, lineType=cv2.LINE_8)
        archs.append({"id": len(archs), "name": f"notched_part_{i}", "family": "notched_asym", "mask": m})

    # 17..24: Placas multi-perforadas irregulares (1..4 huecos asimétricos)
    for i in range(8):
        m = np.zeros((size, size), dtype=np.uint8)
        amps = rng.uniform(0.04, 0.12, size=4) * np.array([1.0, 0.75, 0.55, 0.35])
        phases = rng.uniform(0.0, 2.0 * math.pi, size=4)
        cv2.fillPoly(m, [_organic_poly(base_r * 1.02, amps, phases, stretch_x=float(rng.uniform(0.92, 1.08)))], 255, lineType=cv2.LINE_8)
        n_holes = 1 + (i % 4)  # 1, 2, 3, 4, 1, 2, 3, 4 huecos
        base_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        for hi in range(n_holes):
            if n_holes == 1:
                hx = int(round(c + rng.uniform(-0.16, 0.16) * base_r))
                hy = int(round(c + rng.uniform(-0.16, 0.16) * base_r))
                hr = int(round(rng.uniform(0.28, 0.38) * base_r))
            else:
                ang = base_ang + hi * (2.0 * math.pi / n_holes) + float(rng.uniform(-0.18, 0.18))
                dist = float(rng.uniform(0.34, 0.44)) * base_r
                hx = int(round(c + dist * math.cos(ang)))
                hy = int(round(c + dist * math.sin(ang)))
                hr = int(round(rng.uniform(0.16, 0.22) * base_r))
            if (i + hi) % 3 == 0:
                cv2.rectangle(m, (hx - hr, hy - int(hr * 0.75)), (hx + hr, hy + int(hr * 0.75)), 0, -1, lineType=cv2.LINE_8)
            else:
                cv2.circle(m, (hx, hy), hr, 0, -1, lineType=cv2.LINE_8)
        archs.append({"id": len(archs), "name": f"multi_hole_plate_{i}", "family": "multi_hole_plate", "mask": m})

    assert len(archs) == 24
    perturbs = (
        (19.0, 0.80, 6, -5),
        (57.0, 1.25, -7, 4),
        (113.0, 0.65, 5, 7),
        (197.0, 1.35, -8, -6),
        (283.0, 0.90, 4, -8),
    )
    queries: List[Dict[str, Any]] = []
    for a in archs:
        for deg, sc_f, tx, ty in perturbs:
            queries.append({
                "gt_id": a["id"],
                "mask": _perturb_off_grid(a["mask"], deg, sc_f, tx, ty),
                "hn_id": None,
                "tag": a["family"],
            })
    assert len(queries) == 120
    return archs, queries


def _load_heldout_npz(archs: Sequence[Dict[str, Any]], npz_path: Path = HELDOUT_NPZ_PATH) -> Dict[str, np.ndarray]:
    if not npz_path.is_file():
        raise FileNotFoundError(f"Falta archivo held-out Geo60: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    expected_names = [a["name"] for a in archs]
    loaded_names = [str(x) for x in data["catalog_names"].tolist()]
    if loaded_names != expected_names:
        raise ValueError("El catálogo en geo60_heldout_signatures.npz no coincide con las 24 formas held_out_organic")
    for k in ("catalog_sigs", "query_sigs"):
        arr = data[k]
        if arr.dtype != np.uint8 or arr.ndim != 2 or arr.shape[1] != 1024 or int(arr.max()) >= 240:
            raise ValueError(f"Arreglo inválido '{k}' en held-out .npz")
    return data


def run_test_5_heldout_organic(
    seed: int = 1337,
    npz_path: Path = HELDOUT_NPZ_PATH,
) -> Dict[str, Any]:
    """Prueba 5: Evaluación fuera de muestra (held_out_organic, seed=1337, 24 formas, 120 consultas)."""
    archs, queries = build_heldout_organic_dataset(seed=seed, size=256)
    g60 = _load_heldout_npz(archs, npz_path=npz_path)
    n_cat = len(archs)

    orb = cv2.ORB_create(nfeatures=256, edgeThreshold=11, patchSize=21)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    cat_geo60 = g60["catalog_sigs"]
    cat_hu = np.vstack([_hu_vec(a["mask"]) for a in archs])
    cat_dense = np.vstack([_dense_vec(a["mask"]) for a in archs])
    cat_dense_i8 = np.vstack([_dense_int8_vec(a["mask"]) for a in archs])
    cat_orb = [_orb_des(a["mask"], orb) for a in archs]
    cat_fourier = np.vstack([_fourier_2d_vec(a["mask"]) for a in archs])
    cat_fourier_mc = np.vstack([_fourier_multicontour_vec(a["mask"]) for a in archs])
    cat_pca = np.vstack([_pca_dense_vec(a["mask"]) for a in archs])
    orb_bytes = int(round(float(np.mean([d.nbytes for d in cat_orb]))))

    ev = _evaluate_query_set(
        queries,
        g60["query_sigs"],
        cat_geo60,
        cat_hu,
        cat_dense,
        cat_dense_i8,
        cat_orb,
        cat_fourier,
        cat_fourier_mc,
        cat_pca,
        orb,
        bf,
        orb_bytes,
        n_cat,
        sub_tags=("organic_spline", "notched_asym", "multi_hole_plate"),
        catalog_names=[a["name"] for a in archs],
    )
    return {
        "seed": int(seed),
        "catalog_size": n_cat,
        "query_count": ev["query_count"],
        "ci_method": "cluster_bootstrap_1000",
        "signatures_source": "data/geo60_heldout_signatures.npz",
        "methods": ev["methods"],
        "paired_delta_geo60_minus_baseline": ev["paired_delta_geo60_minus_baseline"],
        "geo60_failure_analysis": ev["geo60_failure_analysis"],
        "sub_regimes": ev["sub_regimes"],
    }


# ---------------------------------------------------------------------------
# CLI y salida legible
# ---------------------------------------------------------------------------

def _z240_circ_l1_dist(cat_u8: np.ndarray, q_u8: np.ndarray) -> np.ndarray:
    """Public exact Z_240 circular L1 distance for arbitrary width D (512 B or 1024 B)."""
    diff = np.abs(cat_u8.astype(np.int32) - q_u8.astype(np.int32)[None, :])
    return np.minimum(diff, 240 - diff).sum(axis=1, dtype=np.int32)


def run_test_6_dual_plane_tiered(
    datasets: Dict[str, List[Dict[str, Any]]],
    npz_data: Dict[str, np.ndarray],
    seed: int = 1337,
) -> Dict[str, Any]:
    """Test 6 — Dual-Plane Balanced LOD (512 B + 512 B, Tiered K=16, D0 + D1) vs. Flat 1024 B."""
    held_archs, held_queries = build_heldout_organic_dataset(seed=seed, size=256)
    held_npz = _load_heldout_npz(held_archs)

    def _eval_tiered(cat_1024: np.ndarray, q_sigs: np.ndarray, qlist: Sequence[Dict[str, Any]], top_k: int = 16) -> Dict[str, Any]:
        cat_p0 = cat_1024[:, :512]
        cat_p1 = cat_1024[:, 512:]
        n_q = len(qlist)
        n_cat = cat_1024.shape[0]
        k = min(top_k, n_cat)
        h_flat = h_tiered = 0
        h_p0_at = {1: 0, 2: 0, 4: 0, 8: 0, 16: 0}
        for i, q in enumerate(qlist):
            gt = int(q["gt_id"])
            qs = q_sigs[i]
            if int(np.argmin(_z240_circ_l1_dist(cat_1024, qs))) == gt:
                h_flat += 1
            d0 = _z240_circ_l1_dist(cat_p0, qs[:512])
            order = np.argsort(d0, kind="mergesort")
            for kv in (1, 2, 4, 8, 16):
                if gt in order[: min(kv, n_cat)]:
                    h_p0_at[kv] += 1
            cand = order[:k]
            d1 = _z240_circ_l1_dist(cat_p1[cand], qs[512:])
            best_local = int(np.argmin(d0[cand] + d1))
            if int(cand[best_local]) == gt:
                h_tiered += 1
        return {
            "queries": n_q,
            "catalog_size": n_cat,
            "flat_1024_r1": round(h_flat / max(1, n_q), 4),
            "plane0_512_r1": round(h_p0_at[1] / max(1, n_q), 4),
            "plane0_512_r2": round(h_p0_at[2] / max(1, n_q), 4),
            "plane0_512_r4": round(h_p0_at[4] / max(1, n_q), 4),
            "plane0_512_r8": round(h_p0_at[8] / max(1, n_q), 4),
            "plane0_512_r16": round(h_p0_at[16] / max(1, n_q), 4),
            "tiered_k16_r1": round(h_tiered / max(1, n_q), 4),
        }

    cat_eval = npz_data["catalog_sigs"]
    return {
        "top_k": 16,
        "methodological_note": (
            "On 36 base archetypes (or 24 held-out shapes), K=16 covers 44.4% (66.7%) of the catalog "
            "and serves as a funnel sanity check, NOT a recall guarantee at N=50,000 distinct classes. "
            "Plane 0 Recall@1/2/4/8/16 are reported to expose actual coarse-ranking sharpness."
        ),
        "regimes": {
            "scale_extreme": _eval_tiered(cat_eval, npz_data["scale_extreme_sigs"], datasets["scale_extreme"]),
            "rot_arbitrary": _eval_tiered(cat_eval, npz_data["rot_arbitrary_sigs"], datasets["rot_arbitrary"]),
            "hard_negatives": _eval_tiered(cat_eval, npz_data["hard_negatives_sigs"], datasets["hard_negatives"]),
            "off_grid_stress": _eval_tiered(cat_eval, npz_data["off_grid_stress_sigs"], datasets["off_grid_stress"]),
            "held_out_organic": _eval_tiered(held_npz["catalog_sigs"], held_npz["query_sigs"], held_queries),
        },
    }


def run_all(
    seed: int = 42,
    n_drift_steps: int = 100_000,
    generations: Sequence[int] = (3, 4, 5, 6),
    n_mod_ops: int = 1_000_000,
    catalog_n: int = 50_000,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    p1 = run_test_1_zero_drift_and_topology(n_steps=n_drift_steps, generations=generations)
    p2 = run_test_2_l1_cache_and_search(seed=seed, n_mod_ops=n_mod_ops, catalog_n=catalog_n)
    archs = _build_public_archetypes(256)
    datasets = build_eval_datasets(archs)
    npz_data = _load_geo60_eval_npz(archs)
    p3 = run_test_3_public_baselines(archs=archs, datasets=datasets, npz_data=npz_data)
    p4 = run_test_4_off_grid_angular_stress(archs=archs, datasets=datasets, npz_data=npz_data)
    p5 = run_test_5_heldout_organic(seed=1337)
    p6 = run_test_6_dual_plane_tiered(datasets=datasets, npz_data=npz_data, seed=1337)
    return {
        "meta": {
            "seed": int(seed),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "platform": platform.platform(),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        },
        "test_1_zero_drift_and_topology": p1,
        "test_2_l1_cache_and_search": p2,
        "test_3_public_baselines": p3,
        "test_4_off_grid_angular_stress": p4,
        "test_5_heldout_organic": p5,
        "test_6_dual_plane_tiered": p6,
    }


def _print_summary(res: Dict[str, Any]) -> None:
    meta = res["meta"]
    print(f"=== Geo60 Public Reproducible Benchmark (seed={meta['seed']}, {meta['elapsed_sec']}s) ===")
    print(f"Python {meta['python']} | NumPy {meta['numpy']} | OpenCV {meta['opencv']} | {meta['platform']}\n")

    t1 = res["test_1_zero_drift_and_topology"]
    print(f"[Prueba 1A] Cadena de {t1['n_rotation_steps']:,} rotaciones +30° (red exacta C12):")
    for k, v in t1["rotation_chain"].items():
        print(f"  - {k:10s}: residual_L2={v['residual_l2']:.3e}  norm_drift={v['norm_drift']:.3e}  ({v['elapsed_ms']:.2f} ms)")
    print(f"[Prueba 1B] {t1['n_closed_loops']:,} circuitos cerrados Tile(1,1) ({t1['total_edges']:,} aristas):")
    for k, v in t1["closed_walk"].items():
        print(f"  - {k:10s}: residual_L2={v['residual_l2']:.3e}  ({v['elapsed_ms']:.2f} ms)")
    print("[Prueba 1C] Escalado topológico aperiódico N_3 -> N_6:")
    for row in t1["spectre_scaling"]:
        print(
            f"  - {row['generation']}: {row['tile_count']:7,} teselas | {row['dual_edges']:7,} aristas duales | "
            f"Z12={row['topo_bytes']/1024:7.1f} KB ({row['topo_ms']:6.2f} ms) | "
            f"f32={row['poly_f32_kb']:8.1f} KB ({row['poly_f32_ms']:6.2f} ms) [{row['memory_ratio_f32_vs_z12']}x]"
        )

    t2 = res["test_2_l1_cache_and_search"]
    print(f"\n[Prueba 2A] Hot loop modular ({t2['n_mod_ops']:,} ops, LUT={t2['lut_bytes']} B en L1d):")
    for ring in ("Z_60", "Z_240"):
        for vname, st in t2["modular_hot_loops"][ring].items():
            print(f"  - {ring:5s} {vname:20s}: p50={st['p50_ms']:.4f} ms  {st['mops_per_sec']:8.2f} Mops/s  ({st['speedup_vs_div']:.2f}x)")
    print(f"[Prueba 2B] Búsqueda en catálogo sintético N={t2['catalog_size']:,} (1024 B uint8/int8 vs. 4096 B float32):")
    for sname, st in t2["search_50k"].items():
        print(
            f"  - {sname:26s}: RAM={st['ram_mb']:7.3f} MB ({st['ram_savings_vs_f32']:.1f}x) | "
            f"p50={st['p50_ms']:6.2f} ms | p95={st['p95_ms']:6.2f} ms | {st['mops_per_sec']:7.1f} Mops/s | {st['qps']:5.1f} QPS"
        )

    t3 = res["test_3_public_baselines"]
    print(f"\n[Prueba 3] Evaluación EN VIVO desde {t3['signatures_source']} ({t3['catalog_size']} arquetipos, IC 95% Bootstrap 1,000 clusters):")
    for rkey, reg in t3["regimes"].items():
        print(f"  Régimen: {rkey} (Q={reg['query_count']})")
        for m_name, st in reg["methods"].items():
            print(
                f"    * {m_name:37s}: R@1={st['recall_at_1']:.4f} [{st['ci95_low']:.4f}, {st['ci95_high']:.4f}]  "
                f"MRR={st['mrr']:.4f}  AUC={st['roc_auc']:.4f}  d={st['cohens_d']:+.2f}"
            )
        if "paired_delta_geo60_minus_baseline" in reg:
            print("    -- Paired Cluster Bootstrap Delta (Geo60 - Baseline, 95% CI):")
            for m_name, pd in reg["paired_delta_geo60_minus_baseline"].items():
                tag_sig = "SIG" if pd["significant"] else "TIE (CI crosses 0)"
                print(f"       vs {m_name:37s}: delta={pd['delta']:+.4f} [{pd['ci95_low']:+.4f}, {pd['ci95_high']:+.4f}]  {tag_sig}")
        if "geo60_failure_analysis" in reg and reg["geo60_failure_analysis"]:
            print("    -- Geo60 Per-Archetype Failure Analysis:")
            for fa in reg["geo60_failure_analysis"]:
                conf_str = ", ".join(f"{c['archetype']}({c['count']})" for c in fa["confused_with"])
                print(f"       {fa['archetype']:22s}: FN={fa['fn_count']}/{fa['total_queries']}  confused_with=[{conf_str}]")
        if "sub_regimes" in reg:
            for skey, sreg in reg["sub_regimes"].items():
                print(f"    -- Sub-régimen: {skey} (Q={sreg['query_count']})")
                for m_name in (
                    "Geo60 (Z_240 u8, 1024 B)",
                    "Fourier Multi-Contour + Holes (512 B)",
                    "Fourier 2D Contour (256 B)",
                    "PCA-32x32 f32 (4096 B)",
                ):
                    st = sreg["methods"][m_name]
                    print(
                        f"       {m_name:37s}: R@1={st['recall_at_1']:.4f} [{st['ci95_low']:.4f}, {st['ci95_high']:.4f}]  "
                        f"AUC={st['roc_auc']:.4f}  d={st['cohens_d']:+.2f}"
                    )

    t4 = res["test_4_off_grid_angular_stress"]
    print(
        f"\n[Prueba 4] Estrés fuera de C12 (paso Z_240 = {t4['z240_angular_step_deg']}°, "
        f"error máx. barrido 36k = {t4['continuous_sweep_36k_max_err_deg']:.4f}° <= ±{t4['theoretical_max_quant_err_deg']}°):"
    )
    for akey, qa in t4["key_angle_quantization"].items():
        tag = "EXACTO" if qa["exact_phase"] else f"err={qa['signed_err_deg']:+.2f}°"
        print(f"  - {akey:6s} -> paso {qa['z240_step']:3d}/240 ({qa['reconstructed_deg']:5.1f}°) [{tag}]")
    print(f"  Estrés combinado rasterizado EN VIVO (Q={t4['combined_stress_query_count']}, Bootstrap 36 clusters):")
    for m_name, st in t4["combined_stress_methods"].items():
        print(
            f"    * {m_name:37s}: R@1={st['recall_at_1']:.4f} [{st['ci95_low']:.4f}, {st['ci95_high']:.4f}]  "
            f"MRR={st['mrr']:.4f}  AUC={st['roc_auc']:.4f}  d={st['cohens_d']:+.2f}"
        )
    if "combined_stress_paired_delta" in t4:
        print("    -- Paired Cluster Bootstrap Delta (Geo60 - Baseline, 95% CI):")
        for m_name, pd in t4["combined_stress_paired_delta"].items():
            tag_sig = "SIG" if pd["significant"] else "TIE (CI crosses 0)"
            print(f"       vs {m_name:37s}: delta={pd['delta']:+.4f} [{pd['ci95_low']:+.4f}, {pd['ci95_high']:+.4f}]  {tag_sig}")
    if "combined_stress_failure_analysis" in t4 and t4["combined_stress_failure_analysis"]:
        print("    -- Geo60 Per-Archetype Failure Analysis (off_grid_stress):")
        for fa in t4["combined_stress_failure_analysis"]:
            conf_str = ", ".join(f"{c['archetype']}({c['count']})" for c in fa["confused_with"])
            print(f"       {fa['archetype']:22s}: FN={fa['fn_count']}/{fa['total_queries']}  confused_with=[{conf_str}]")
    print("  Sonda de fallo topológico (cierre morfológico de huecos, Geo60 EN VIVO desde .npz):")
    for row in t4["morphological_hole_closure_probe"]:
        print(
            f"    - kernel={row['kernel_px']:2d}px: huecos_colapsados={row['holes_collapsed_count']}/{row['queries']} | "
            f"Geo60 R@1={row['geo60_recall_at_1']:.2f} | muta_a_sólido={row['flipped_to_solid_twin']}/{row['queries']} | "
            f"score_gt={row['mean_gt_score']:.4f} vs score_sólido={row['mean_solid_twin_score']:.4f}"
        )

    t5 = res["test_5_heldout_organic"]
    print(f"\n[Prueba 5] Conjunto Held-Out fuera de muestra '{t5['signatures_source']}' (seed={t5['seed']}, {t5['catalog_size']} formas nuevas, Q={t5['query_count']}, Bootstrap 24 clusters):")
    for m_name, st in t5["methods"].items():
        print(
            f"    * {m_name:37s}: R@1={st['recall_at_1']:.4f} [{st['ci95_low']:.4f}, {st['ci95_high']:.4f}]  "
            f"MRR={st['mrr']:.4f}  AUC={st['roc_auc']:.4f}  d={st['cohens_d']:+.2f}"
        )

    if "paired_delta_geo60_minus_baseline" in t5:
        print("    -- Paired Cluster Bootstrap Delta (Geo60 - Baseline, 95% CI):")
        for m_name, pd in t5["paired_delta_geo60_minus_baseline"].items():
            tag_sig = "SIG" if pd["significant"] else "TIE (CI crosses 0)"
            print(f"       vs {m_name:37s}: delta={pd['delta']:+.4f} [{pd['ci95_low']:+.4f}, {pd['ci95_high']:+.4f}]  {tag_sig}")

    if "test_6_dual_plane_tiered" in res:
        t6 = res["test_6_dual_plane_tiered"]
        print(f"\n[Test 6] Dual-Plane Balanced LOD (Plane 0 512 B + Plane 1 512 B, Tiered K={t6['top_k']}, D0 + D1) vs. Flat 1024 B:")
        print(f"  Note: {t6.get('methodological_note', '')}")
        for rkey, st in t6["regimes"].items():
            print(
                f"    * {rkey:18s} (N={st['catalog_size']:2d}, Q={st['queries']:3d}): "
                f"P0 R@1={st['plane0_512_r1']:.4f} R@2={st['plane0_512_r2']:.4f} R@4={st['plane0_512_r4']:.4f} "
                f"R@8={st['plane0_512_r8']:.4f} R@16={st['plane0_512_r16']:.4f} | "
                f"Tiered K=16 R@1={st['tiered_k16_r1']:.4f} | Flat 1024 R@1={st['flat_1024_r1']:.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Geo60 Public Reproducible CPU Benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true", help="Imprime salida completa en formato JSON")
    args = parser.parse_args()
    res = run_all(seed=args.seed)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        _print_summary(res)


if __name__ == "__main__":
    main()
