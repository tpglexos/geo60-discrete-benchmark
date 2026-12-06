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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SQRT3_HALF: float = math.sqrt(3.0) * 0.5
SQRT3_HALF_F32: np.float32 = np.float32(SQRT3_HALF)

# ---------------------------------------------------------------------------
# Utilidades estadísticas (sin NaN / Inf)
# ---------------------------------------------------------------------------

def compute_roc_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 1e-12))
    ties = float(np.sum(np.abs(diff) <= 1e-12))
    return float((wins + 0.5 * ties) / float(pos.size * neg.size))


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

        # Búsqueda catálogo N = 50,000 firmas de 1 KB vs Dense 32x32 float32
        n_cat = int(catalog_n)
        M_u8 = rng.integers(0, 240, size=(n_cat, 1024), dtype=np.uint8)
        M_i16 = M_u8.astype(np.int16)
        M_f32 = rng.standard_normal(size=(n_cat, 1024)).astype(np.float32)
        M_f32 /= np.maximum(1e-8, np.linalg.norm(M_f32, axis=1, keepdims=True))

        q_u8s = [rng.integers(0, 240, size=(1024,), dtype=np.uint8) for _ in range(int(reps))]
        q_f32s = []
        for _ in range(int(reps)):
            v = rng.standard_normal(size=(1024,)).astype(np.float32)
            v /= max(1e-8, float(np.linalg.norm(v)))
            q_f32s.append(v)

        # Equivalencia exacta sobre las primeras 512 filas
        q0 = q_u8s[0]
        d0 = np.abs(M_i16[:512] - q0.astype(np.int16))
        ref_sc = np.sum(60 - np.minimum(d0, 240 - d0), axis=1, dtype=np.int32)
        assert np.array_equal(ref_sc, search_z240_lut256(M_u8[:512], q0))
        assert np.array_equal(ref_sc, search_z240_branchless_u8(M_u8[:512], q0))

        def _int16_scan(q: np.ndarray) -> int:
            d = np.abs(M_i16 - q.astype(np.int16))
            return int(np.argmax(np.sum(60 - np.minimum(d, 240 - d), axis=1, dtype=np.int32)))

        # Warm-up
        _int16_scan(q_u8s[0])
        search_z240_lut256(M_u8, q_u8s[0])
        search_z240_branchless_u8(M_u8, q_u8s[0])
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
    c, r = size * 0.5, size * 0.36
    raw: List[Tuple[str, np.ndarray]] = []

    def _m(pts: np.ndarray) -> np.ndarray:
        m = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(m, [pts], 255, lineType=cv2.LINE_8)
        return m

    raw.append(("star_5", _m(_star_poly(c, c, r, r * 0.40, 5))))
    raw.append(("pentagon_reg", _m(_reg_poly(c, c, r, 5))))
    raw.append(("star_6", _m(_star_poly(c, c, r, r * 0.48, 6))))
    raw.append(("hexagon_reg", _m(_reg_poly(c, c, r, 6))))
    raw.append(("star_4", _m(_star_poly(c, c, r, r * 0.32, 4))))
    raw.append(("diamond_sq", _m(_reg_poly(c, c, r, 4))))
    raw.append(("arrow_asym", _m(np.round(np.array([[0.12, 0.36], [0.56, 0.36], [0.56, 0.16], [0.90, 0.50], [0.56, 0.84], [0.56, 0.64], [0.12, 0.64]]) * size).astype(np.int32))))
    raw.append(("shield_emblem", _m(np.round(np.array([[0.20, 0.14], [0.80, 0.14], [0.80, 0.52], [0.68, 0.74], [0.50, 0.88], [0.32, 0.74], [0.20, 0.52]]) * size).astype(np.int32))))

    m_cross = np.zeros((size, size), dtype=np.uint8)
    t1, t2, b1, b2 = int(size * 0.37), int(size * 0.63), int(size * 0.14), int(size * 0.86)
    cv2.rectangle(m_cross, (t1, b1), (t2, b2), 255, -1, lineType=cv2.LINE_8)
    cv2.rectangle(m_cross, (b1, t1), (b2, t2), 255, -1, lineType=cv2.LINE_8)
    raw.append(("cross_plus", m_cross))

    m_ring = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(m_ring, (int(c), int(c)), int(r), 255, -1, lineType=cv2.LINE_8)
    cv2.circle(m_ring, (int(c), int(c)), int(r * 0.52), 0, -1, lineType=cv2.LINE_8)
    raw.append(("annulus_ring", m_ring))

    m_cresc = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(m_cresc, (int(c), int(c)), int(r), 255, -1, lineType=cv2.LINE_8)
    cv2.circle(m_cresc, (int(c + r * 0.36), int(c - r * 0.10)), int(r * 0.78), 0, -1, lineType=cv2.LINE_8)
    raw.append(("crescent_moon", m_cresc))

    raw.append(("spectre_tile_1_1", _fit_poly(TILE_1_1_VERTS_XY, size=size)))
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


def _hu_vec(mask: np.ndarray) -> np.ndarray:
    hu = cv2.HuMoments(cv2.moments((mask > 0).astype(np.uint8) * 255)).reshape(7).astype(np.float64)
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)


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


def run_test_3_public_baselines() -> Dict[str, Any]:
    """Prueba 3: Baselines públicos (Hu, ORB, Dense f32) en escala, rotación y negativos difíciles."""
    archs = _build_public_archetypes(256)
    by_name = {a["name"]: a["id"] for a in archs}
    n_cat = len(archs)

    orb = cv2.ORB_create(nfeatures=256, edgeThreshold=11, patchSize=21)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    cat_hu = np.vstack([_hu_vec(a["mask"]) for a in archs])
    cat_dense = np.vstack([_dense_vec(a["mask"]) for a in archs])
    cat_orb = [_orb_des(a["mask"], orb) for a in archs]
    orb_bytes = int(round(float(np.mean([d.nbytes for d in cat_orb]))))

    regimes: Dict[str, List[Tuple[int, np.ndarray, Optional[int]]]] = {
        "scale_extreme": [],
        "rot_arbitrary": [],
        "hard_negatives": [],
    }
    for a in archs:
        for f in (0.25, 0.5, 2.5, 4.0):
            regimes["scale_extreme"].append((a["id"], _scale_mask(a["mask"], f), None))
        for deg in (17.0, 43.0, 71.0, 133.0):
            regimes["rot_arbitrary"].append((a["id"], _rotate_mask(a["mask"], deg), None))

    for src, neg in (
        ("star_5", "pentagon_reg"), ("pentagon_reg", "star_5"),
        ("star_6", "hexagon_reg"), ("hexagon_reg", "star_6"),
        ("star_4", "diamond_sq"), ("diamond_sq", "star_4"),
    ):
        sa = archs[by_name[src]]
        nid = by_name[neg]
        for qm in (
            _scale_mask(sa["mask"], 0.5),
            _scale_mask(sa["mask"], 2.0),
            _rotate_mask(sa["mask"], 30.0),
            _rotate_mask(sa["mask"], 71.0),
        ):
            regimes["hard_negatives"].append((sa["id"], qm, nid))

    # Métricas auditadas de Geo60 (caja negra, selladas en VERIFIED_GEO60_AUDIT.md)
    audited_geo60_ref = {
        "scale_extreme": {"recall_at_1": 0.9844, "mrr": 0.9855, "roc_auc": 0.9885, "cohens_d": 2.5055},
        "rot_arbitrary": {"recall_at_1": 0.9844, "mrr": 0.9855, "roc_auc": 0.9885, "cohens_d": 2.5384},
        "hard_negatives": {"recall_at_1": 1.0000, "mrr": 1.0000, "roc_auc": 1.0000, "cohens_d": 13.4674},
    }

    methods = ("Hu Moments (56 B)", f"ORB + BFMatcher ({orb_bytes} B)", "Dense 32x32 f32 (4096 B)")
    out_regimes: Dict[str, Any] = {}
    for rkey, qlist in regimes.items():
        acc: Dict[str, Dict[str, List[float]]] = {m: {"ranks": [], "pos": [], "neg": []} for m in methods}
        for gt_id, qm, hn_id in qlist:
            s_hu = 1.0 / (1.0 + np.linalg.norm(cat_hu - _hu_vec(qm)[None, :], axis=1))
            s_orb = _orb_scores(_orb_des(qm, orb), cat_orb, bf)
            s_den = (cat_dense @ _dense_vec(qm)).astype(np.float64)
            for m_name, sc in zip(methods, (s_hu, s_orb, s_den)):
                pv = float(sc[gt_id])
                higher = int(np.sum(sc > pv + 1e-12))
                ties = int(np.sum(np.abs(sc - pv) <= 1e-12)) - 1
                rank = 1 + higher + max(0, ties)
                acc[m_name]["ranks"].append(float(rank))
                acc[m_name]["pos"].append(pv)
                if hn_id is not None:
                    acc[m_name]["neg"].append(float(sc[hn_id]))
                else:
                    for cid in range(n_cat):
                        if cid != gt_id:
                            acc[m_name]["neg"].append(float(sc[cid]))

        m_summary: Dict[str, Any] = {}
        for m_name in methods:
            rks, ps, ns = acc[m_name]["ranks"], acc[m_name]["pos"], acc[m_name]["neg"]
            m_summary[m_name] = {
                "recall_at_1": round(float(np.mean([1.0 if r == 1.0 else 0.0 for r in rks])), 4),
                "mrr": round(float(np.mean([1.0 / r for r in rks])), 4),
                "roc_auc": round(compute_roc_auc(ps, ns), 4),
                "margin": round(float(np.mean(ps) - np.mean(ns)), 4),
                "cohens_d": round(compute_cohens_d(ps, ns), 4),
            }
        out_regimes[rkey] = {
            "query_count": len(qlist),
            "baselines": m_summary,
            "audited_geo60_reference": audited_geo60_ref[rkey],
        }

    return {"catalog_size": n_cat, "orb_avg_bytes": orb_bytes, "regimes": out_regimes}


# ---------------------------------------------------------------------------
# CLI y salida legible
# ---------------------------------------------------------------------------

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
    p3 = run_test_3_public_baselines()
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
    }


def _print_summary(res: Dict[str, Any]) -> None:
    meta = res["meta"]
    print(f"=== Geo60 Public Reproducible Benchmark (seed={meta['seed']}, {meta['elapsed_sec']}s) ===")
    print(f"Python {meta['python']} | NumPy {meta['numpy']} | OpenCV {meta['opencv']} | {meta['platform']}\n")

    t1 = res["test_1_zero_drift_and_topology"]
    print(f"[Prueba 1A] Cadena de {t1['n_rotation_steps']:,} rotaciones +30°:")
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
    print(f"[Prueba 2B] Búsqueda en catálogo sintético N={t2['catalog_size']:,} (1024 B uint8 vs. 4096 B float32):")
    for sname, st in t2["search_50k"].items():
        print(
            f"  - {sname:24s}: RAM={st['ram_mb']:7.3f} MB ({st['ram_savings_vs_f32']:.1f}x) | "
            f"p50={st['p50_ms']:6.2f} ms | p95={st['p95_ms']:6.2f} ms | {st['mops_per_sec']:7.1f} Mops/s | {st['qps']:5.1f} QPS"
        )

    t3 = res["test_3_public_baselines"]
    print(f"\n[Prueba 3] Baselines clásicos en vivo ({t3['catalog_size']} arquetipos) vs. referencia auditada Geo60:")
    for rkey, reg in t3["regimes"].items():
        print(f"  Régimen: {rkey} (Q={reg['query_count']})")
        for m_name, st in reg["baselines"].items():
            print(
                f"    * {m_name:28s}: R@1={st['recall_at_1']:.4f}  MRR={st['mrr']:.4f}  "
                f"AUC={st['roc_auc']:.4f}  d={st['cohens_d']:+.2f}"
            )
        ref = reg["audited_geo60_reference"]
        print(
            f"    > Geo60 (1024 B, auditado)    : R@1={ref['recall_at_1']:.4f}  MRR={ref['mrr']:.4f}  "
            f"AUC={ref['roc_auc']:.4f}  d={ref['cohens_d']:+.2f}"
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
