#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_charts.py
==================
100% Python stdlib (zero external dependencies) dark-theme SVG chart generator
for the Geo60 public benchmark suite.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple
from xml.sax.saxutils import escape

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

BG = "#0b0f17"
PANEL = "#121826"
GRID = "#1e293b"
BORDER = "#253047"
TEXT = "#e6edf3"
MUTED = "#8b9bb4"
CYAN = "#38bdf8"
EMERALD = "#34d399"
AMBER = "#fbbf24"
ROSE = "#fb7185"
VIOLET = "#a78bfa"
FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def _svg_header(w: int, h: int, title: str, subtitle: str) -> List[str]:
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'  <rect width="{w}" height="{h}" rx="12" fill="{BG}"/>',
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="11" fill="none" stroke="{BORDER}" stroke-width="1.5"/>',
        f'  <text x="32" y="38" fill="{TEXT}" font-family="{FONT_SANS}" font-size="19" font-weight="700">{escape(title)}</text>',
        f'  <text x="32" y="58" fill="{MUTED}" font-family="{FONT_MONO}" font-size="11.5">{escape(subtitle)}</text>',
    ]


def _svg_footer(w: int, h: int) -> List[str]:
    return [
        f'  <text x="{w - 28}" y="{h - 14}" text-anchor="end" fill="{MUTED}" font-family="{FONT_MONO}" font-size="10">Geo60 Public Benchmark Suite · Tomás Perez Gorojovsky</text>',
        "</svg>",
    ]


def generate_cache_wall_svg(out_path: Path) -> None:
    w, h = 920, 500
    lines = _svg_header(
        w, h,
        "Cache Wall (N₃ → N₆): Exact Z[ζ₁₂] Integers vs. float32 Polygons",
        "Log-scale memory footprint for 559 → 272,791 Spectre tiles (L1d 32 KiB and L2 512 KiB thresholds)",
    )
    px0, py0, pw, ph = 92, 92, 780, 326
    lines.append(f'  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>')

    levels: List[Tuple[str, str, float, float]] = [
        ("N₃", "559 tiles", 9.5, 61.1),
        ("N₄", "4,443 tiles", 75.5, 485.1),
        ("N₅", "35,021 tiles", 598.4, 3840.0),
        ("N₆", "272,791 tiles", 4751.36, 30556.16),
    ]
    z12_labels = ["9.5 KB", "75.5 KB", "598 KB", "4.64 MB"]
    f32_labels = ["61.1 KB", "485 KB", "3.84 MB", "29.84 MB"]

    y_min_log, y_max_log = math.log10(4.0), math.log10(65536.0)
    y_of = lambda kb: py0 + ph - ((math.log10(kb) - y_min_log) / (y_max_log - y_min_log)) * ph
    x_of = lambda idx: px0 + 70 + idx * ((pw - 140) / 3.0)

    for kb, lbl in [(8, "8 KB"), (32, "32 KB"), (128, "128 KB"), (512, "512 KB"), (4096, "4 MB"), (32768, "32 MB")]:
        yy = y_of(kb)
        lines.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-family="{FONT_MONO}" font-size="11">{lbl}</text>')

    for kb, lbl, col in [(32.0, "L1d Limit (32 KiB)", AMBER), (512.0, "L2 Limit (512 KiB)", VIOLET)]:
        yy = y_of(kb)
        lines.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{col}" stroke-width="1.8" stroke-dasharray="7 5"/>')
        lines.append(f'  <rect x="{px0 + pw - 170}" y="{yy - 18:.1f}" width="160" height="18" rx="4" fill="{BG}" stroke="{col}" stroke-width="1"/>')
        lines.append(f'  <text x="{px0 + pw - 90}" y="{yy - 5:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700">{lbl}</text>')

    pts_f32 = [(x_of(i), y_of(lv[3])) for i, lv in enumerate(levels)]
    pts_z12 = [(x_of(i), y_of(lv[2])) for i, lv in enumerate(levels)]
    lines.append(f'  <path d="{" ".join(("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts_f32))}" fill="none" stroke="{ROSE}" stroke-width="3"/>')
    lines.append(f'  <path d="{" ".join(("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts_z12))}" fill="none" stroke="{EMERALD}" stroke-width="3"/>')

    for i, lv in enumerate(levels):
        x = x_of(i)
        yf, yz = pts_f32[i][1], pts_z12[i][1]
        lines.append(f'  <text x="{x:.1f}" y="{py0 + ph + 22}" text-anchor="middle" fill="{TEXT}" font-family="{FONT_MONO}" font-size="12" font-weight="700">{lv[0]}</text>')
        lines.append(f'  <text x="{x:.1f}" y="{py0 + ph + 38}" text-anchor="middle" fill="{MUTED}" font-family="{FONT_MONO}" font-size="10.5">{lv[1]}</text>')
        lines.append(f'  <circle cx="{x:.1f}" cy="{yf:.1f}" r="5.5" fill="{ROSE}" stroke="{BG}" stroke-width="2"/>')
        lines.append(f'  <text x="{x:.1f}" y="{yf - 12:.1f}" text-anchor="middle" fill="{ROSE}" font-family="{FONT_MONO}" font-size="11" font-weight="700">{f32_labels[i]}</text>')
        lines.append(f'  <circle cx="{x:.1f}" cy="{yz:.1f}" r="5.5" fill="{EMERALD}" stroke="{BG}" stroke-width="2"/>')
        lines.append(f'  <text x="{x:.1f}" y="{yz + 20:.1f}" text-anchor="middle" fill="{EMERALD}" font-family="{FONT_MONO}" font-size="11" font-weight="700">{z12_labels[i]}</text>')

    lines.append(f'  <rect x="{px0 + 18}" y="{py0 + 14}" width="268" height="52" rx="6" fill="{BG}" stroke="{BORDER}"/>')
    lines.append(f'  <line x1="{px0 + 30}" y1="{py0 + 32}" x2="{px0 + 56}" y2="{py0 + 32}" stroke="{ROSE}" stroke-width="3"/>')
    lines.append(f'  <text x="{px0 + 64}" y="{py0 + 36}" fill="{TEXT}" font-family="{FONT_MONO}" font-size="11">float32 Polygons (6.4× RAM)</text>')
    lines.append(f'  <line x1="{px0 + 30}" y1="{py0 + 52}" x2="{px0 + 56}" y2="{py0 + 52}" stroke="{EMERALD}" stroke-width="3"/>')
    lines.append(f'  <text x="{px0 + 64}" y="{py0 + 56}" fill="{TEXT}" font-family="{FONT_MONO}" font-size="11">Z[ζ₁₂] Integers (16 B/tile)</text>')
    lines.extend(_svg_footer(w, h))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_l1_lut_speedup_svg(out_path: Path) -> None:
    w, h = 920, 495
    lines = _svg_header(
        w, h,
        "Zero-DIV L1 LUT Speedup & Apples-to-Apples AVX2 Tiered K=16 Bandwidth",
        "Fair C/AVX2 comparison (N = 50,000, 1 thread): Tiered K=16 vs. Flat across Z₂₄₀ u8, int8 dot, and float32 dot",
    )
    lx, ly, lw, lh = 32, 86, 376, 366
    lines.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>')
    lines.append(f'  <text x="{lx + 18}" y="{ly + 28}" fill="{TEXT}" font-family="{FONT_SANS}" font-size="14" font-weight="700">Z₆₀ Modular Throughput (Mops/s)</text>')
    lines.append(f'  <text x="{lx + 18}" y="{ly + 46}" fill="{MUTED}" font-family="{FONT_MONO}" font-size="10.5">Zero DIV in hot loop (L1d 256 B)</text>')

    base_y, max_bar_h = ly + lh - 64, 210.0
    for i, (lbl, val, col, vtxt) in enumerate([
        ("With DIV (% m)", 810.0, ROSE, "810 Mops/s"),
        ("Zero DIV (L1)", 4943.0, EMERALD, "4,943 Mops/s (6.1×)"),
    ]):
        bh = (val / 5500.0) * max_bar_h
        bx = lx + 42 + i * 172
        by = base_y - bh
        lines.append(f'  <rect x="{bx}" y="{by:.1f}" width="110" height="{bh:.1f}" rx="6" fill="{col}" fill-opacity="0.88"/>')
        lines.append(f'  <text x="{bx + 55.0:.1f}" y="{by - 10:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT_MONO}" font-size="11" font-weight="700">{vtxt}</text>')
        lines.append(f'  <text x="{bx + 55.0:.1f}" y="{base_y + 20}" text-anchor="middle" fill="{TEXT}" font-family="{FONT_MONO}" font-size="10.5">{lbl}</text>')
    lines.append(f'  <line x1="{lx + 20}" y1="{base_y}" x2="{lx + lw - 20}" y2="{base_y}" stroke="{BORDER}" stroke-width="1.5"/>')

    rx, ry, rw, rh = 428, 86, 460, 366
    lines.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>')
    lines.append(f'  <text x="{rx + 18}" y="{ry + 28}" fill="{TEXT}" font-family="{FONT_SANS}" font-size="14" font-weight="700">N = 50,000 Apples-to-Apples (Tiered K=16)</text>')
    lines.append(f'  <text x="{rx + 18}" y="{ry + 46}" fill="{MUTED}" font-family="{FONT_MONO}" font-size="10.5">avx2_bandwidth_bench.c (1 CPU thread) · p50 latency (ms) &amp; QPS</text>')

    for i, (lbl, val, sub, col, vtxt) in enumerate([
        ("Tiered f32 K16", 3.45, "97.7 MiB · 290 QPS", ROSE, "3.45 ms"),
        ("Flat Z₂₄₀ 1024", 2.22, "48.8 MiB · 450 QPS", VIOLET, "2.22 ms"),
        ("Tiered Z₂₄₀ K16", 1.06, "24.4 MiB · 941 QPS", EMERALD, "1.06 ms"),
        ("Tiered int8 K16", 0.93, "24.4 MiB · 1,078 QPS", CYAN, "0.93 ms"),
    ]):
        bh = max(14.0, (val / 4.0) * max_bar_h)
        bx = rx + 20 + i * 108
        by = base_y - bh
        lines.append(f'  <rect x="{bx}" y="{by:.1f}" width="92" height="{bh:.1f}" rx="6" fill="{col}" fill-opacity="0.90"/>')
        lines.append(f'  <text x="{bx + 46.0:.1f}" y="{by - 8:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700">{vtxt}</text>')
        lines.append(f'  <text x="{bx + 46.0:.1f}" y="{base_y + 19}" text-anchor="middle" fill="{TEXT}" font-family="{FONT_MONO}" font-size="9.5">{lbl}</text>')
        lines.append(f'  <text x="{bx + 46.0:.1f}" y="{base_y + 34}" text-anchor="middle" fill="{AMBER}" font-family="{FONT_MONO}" font-size="8.5">{sub}</text>')
    lines.append(f'  <line x1="{rx + 16}" y1="{base_y}" x2="{rx + rw - 16}" y2="{base_y}" stroke="{BORDER}" stroke-width="1.5"/>')
    lines.append(f'  <text x="{rx + 18}" y="{base_y + 52}" fill="{MUTED}" font-family="{FONT_MONO}" font-size="9.2">DRAM-bound N=200k (97.7 MiB &gt; L3): Z₂₄₀ 5.41 ms vs int8 5.00 ms (0.92×) vs f32 16.16 ms (2.99×).</text>')

    lines.extend(_svg_footer(w, h))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_invariance_comparison_svg(out_path: Path) -> None:
    w, h = 960, 540
    lines = _svg_header(
        w, h,
        "Live Benchmark Evaluation (v3.2.0 Audit · 36 Base + 24 Held-Out Shapes)",
        "Recall@1 % (Paired Cluster Bootstrap 95% CIs): Geo60 v3 vs. Stabilized Hu, Fourier Multi-Contour, PCA-32×32 & Dense int8",
    )
    px0, py0, pw, ph = 68, 94, 860, 320
    lines.append(f'  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>')
    y_of = lambda pct: py0 + ph - (pct / 100.0) * (ph - 26)

    for pct in (0, 25, 50, 75, 100):
        yy = y_of(pct)
        lines.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-family="{FONT_MONO}" font-size="11">{pct}%</text>')

    groups = [
        (
            "Scale 0.25x–4x",
            [("Geo60", 94.4, EMERALD), ("Hu stab", 92.5, VIOLET), ("Fourier MC", 91.9, CYAN), ("PCA-32", 76.1, AMBER), ("Dense i8", 100.0, ROSE)],
        ),
        (
            "Arb. Rotation",
            [("Geo60", 94.4, EMERALD), ("Hu stab", 98.3, VIOLET), ("Fourier MC", 94.4, CYAN), ("PCA-32", 66.7, AMBER), ("Dense i8", 24.7, ROSE)],
        ),
        (
            "Hard Negatives",
            [("Geo60", 87.5, EMERALD), ("Hu stab", 93.1, VIOLET), ("Fourier MC", 86.9, CYAN), ("PCA-32", 69.7, AMBER), ("Dense i8", 53.1, ROSE)],
        ),
        (
            "Off-Grid Stress",
            [("Geo60", 94.4, EMERALD), ("Hu stab", 97.2, VIOLET), ("Fourier MC", 94.4, CYAN), ("PCA-32", 67.8, AMBER), ("Dense i8", 23.6, ROSE)],
        ),
        (
            "Held-Out (24)",
            [("Geo60", 100.0, EMERALD), ("Hu stab", 100.0, VIOLET), ("Fourier MC", 98.3, CYAN), ("PCA-32", 100.0, AMBER), ("Dense i8", 13.3, ROSE)],
        ),
    ]
    group_w = pw / len(groups)
    base_y = y_of(0)
    for gi, (gname, series) in enumerate(groups):
        gx_center = px0 + (gi + 0.5) * group_w
        bar_w = 24
        gap = 5
        start_x = gx_center - (len(series) * bar_w + (len(series) - 1) * gap) * 0.5
        for si, (_, val, col) in enumerate(series):
            bx = start_x + si * (bar_w + gap)
            by = y_of(val)
            bh = max(3.0, base_y - by)
            lines.append(f'  <rect x="{bx:.1f}" y="{base_y - bh:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="{col}" fill-opacity="0.9"/>')
            lines.append(f'  <text x="{bx + bar_w * 0.5:.1f}" y="{base_y - bh - 5:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT_MONO}" font-size="8" font-weight="700">{val:.1f}</text>')
        lines.append(f'  <text x="{gx_center:.1f}" y="{base_y + 22}" text-anchor="middle" fill="{TEXT}" font-family="{FONT_SANS}" font-size="11.5" font-weight="600">{escape(gname)}</text>')

    lx, ly = px0 + 8, py0 + ph + 46
    for lbl, col, step in [
        ("Geo60 Z₂₄₀ (1 KB u8)", EMERALD, 168),
        ("Hu Stabilized (56 B f64)", VIOLET, 182),
        ("Fourier MC (512 B f32)", CYAN, 178),
        ("PCA-32 (4 KB f32)", AMBER, 152),
        ("Dense int8 (1 KB)", ROSE, 145),
    ]:
        lines.append(f'  <rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="3" fill="{col}"/>')
        lines.append(f'  <text x="{lx + 16}" y="{ly}" fill="{TEXT}" font-family="{FONT_MONO}" font-size="9.5">{lbl}</text>')
        lx += step
    lines.append(f'  <text x="{px0 + 8}" y="{ly + 20}" fill="{MUTED}" font-family="{FONT_MONO}" font-size="9.2">Note: 100% of Geo60 &amp; Fourier MC misses on Scale/Rot/Off-Grid (34/36=94.4%) are sq_solid vs. diamond_sq (same square rotated 45°); Hu collapses to 9.7% under 20% border occlusion (144Q).</text>')
    lines.extend(_svg_footer(w, h))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_mpeg7_benchmark_svg(out_path: Path) -> None:
    w, h = 960, 520
    lines = _svg_header(
        w, h,
        "External Standard Dataset: MPEG-7 CE-Shape-1 Part B (N = 1,400 · 70 Classes)",
        "Bullseye Recall@40 (self-included) & Top-1 LOO (self-excluded) with 70-class cluster bootstrap 95% CIs",
    )
    # Left panel: Bullseye Recall@40 | Right panel: Top-1 LOO
    panels = [
        (
            32, 86, 440, 344,
            "Bullseye Score (Recall@40, Standard Protocol)",
            [
                ("Fourier 2D (256 B f32)", 71.36, 66.35, 76.55, CYAN),
                ("Geo60 v3 Flat (1 KB u8)", 66.02, 60.31, 71.79, EMERALD),
                ("Fourier MC (512 B f32)", 61.76, 55.21, 68.83, AMBER),
                ("PCA-32x32 (4 KB f32)", 54.80, 48.58, 61.67, VIOLET),
                ("Hu Stab (56 B f64)", 38.87, 34.31, 43.43, ROSE),
            ],
        ),
        (
            488, 86, 440, 344,
            "Top-1 Leave-One-Out (Self-Excluded)",
            [
                ("Fourier 2D (256 B f32)", 93.50, 90.64, 96.14, CYAN),
                ("Geo60 v3 Flat (1 KB u8)", 91.14, 87.71, 94.07, EMERALD),
                ("PCA-32x32 (4 KB f32)", 88.93, 84.86, 92.43, VIOLET),
                ("Fourier MC (512 B f32)", 86.93, 83.21, 90.50, AMBER),
                ("Hu Stab (56 B f64)", 55.36, 47.93, 61.93, ROSE),
            ],
        ),
    ]
    for px, py, pw, ph, title, rows in panels:
        lines.append(f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>')
        lines.append(f'  <text x="{px + 16}" y="{py + 26}" fill="{TEXT}" font-family="{FONT_SANS}" font-size="13.5" font-weight="700">{escape(title)}</text>')
        bx0 = px + 168
        bw_max = pw - 236
        for ri, (lbl, val, lo, hi, col) in enumerate(rows):
            ry = py + 58 + ri * 52
            bw = (val / 100.0) * bw_max
            x_lo = bx0 + (lo / 100.0) * bw_max
            x_hi = bx0 + (hi / 100.0) * bw_max
            lines.append(f'  <text x="{bx0 - 8}" y="{ry + 17}" text-anchor="end" fill="{TEXT}" font-family="{FONT_MONO}" font-size="9.8">{escape(lbl)}</text>')
            lines.append(f'  <rect x="{bx0}" y="{ry}" width="{bw_max}" height="24" rx="4" fill="{GRID}" fill-opacity="0.45"/>')
            lines.append(f'  <rect x="{bx0}" y="{ry}" width="{bw:.1f}" height="24" rx="4" fill="{col}" fill-opacity="0.88"/>')
            # 95% CI whisker
            lines.append(f'  <line x1="{x_lo:.1f}" y1="{ry + 12}" x2="{x_hi:.1f}" y2="{ry + 12}" stroke="#ffffff" stroke-width="1.6"/>')
            lines.append(f'  <line x1="{x_lo:.1f}" y1="{ry + 7}" x2="{x_lo:.1f}" y2="{ry + 17}" stroke="#ffffff" stroke-width="1.6"/>')
            lines.append(f'  <line x1="{x_hi:.1f}" y1="{ry + 7}" x2="{x_hi:.1f}" y2="{ry + 17}" stroke="#ffffff" stroke-width="1.6"/>')
            lines.append(f'  <text x="{bx0 + bw_max + 8}" y="{ry + 17}" fill="{col}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700">{val:.1f}%</text>')

    # Dual-Plane Funnel Selectivity Badge
    lines.append(f'  <rect x="32" y="444" width="896" height="44" rx="8" fill="{PANEL}" stroke="{EMERALD}" stroke-width="1.2"/>')
    lines.append(
        f'  <text x="48" y="463" fill="{EMERALD}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700">'
        f'Dual-Plane Funnel Selectivity (N = 1,400): Tiered K=16 (1.14% selectivity) -> 0.9936 Flat-NN Recall | 0.9136 Top-1 LOO (+0.0021 vs Flat)</text>'
    )
    lines.append(
        f'  <text x="48" y="479" fill="{MUTED}" font-family="{FONT_MONO}" font-size="9.5">'
        f'Tiered K=40 (2.86%): 0.9993 Flat-NN Recall, 0.6670 Bullseye (+0.0068 vs Flat). Note: Fourier 2D leads solid silhouettes but scores 0.0000 on hole_topology.</text>'
    )
    lines.extend(_svg_footer(w, h))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_occlusion_curve_svg(out_path: Path) -> None:
    w, h = 940, 515
    lines = _svg_header(
        w, h,
        "Progressive Border Occlusion Curve (0% -> 40% · 36 Clusters x 4 Sides = 144Q/Level)",
        "Top-1 Recall with paired 36-cluster bootstrap 95% CIs (Geo60 v3 vs. Fourier MC, Fourier 2D f32/int8, PCA-32x32 & Hu)",
    )
    px0, py0, pw, ph = 72, 92, 836, 295
    lines.append(f'  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>')
    x_of = lambda pct: px0 + 48 + (pct / 40.0) * (pw - 96)
    y_of = lambda val: py0 + ph - 20 - (val / 100.0) * (ph - 44)

    for pct in (0, 25, 50, 75, 100):
        yy = y_of(pct)
        lines.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-family="{FONT_MONO}" font-size="11">{pct}%</text>')
    for occ in (0, 10, 20, 30, 40):
        xx = x_of(occ)
        lines.append(f'  <line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0 + ph}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{xx:.1f}" y="{py0 + ph + 20}" text-anchor="middle" fill="{TEXT}" font-family="{FONT_MONO}" font-size="11">{occ}% occ.</text>')

    series = [
        ("Geo60 v3 (1 KB u8)", [97.22, 77.08, 56.94, 29.86, 14.58], EMERALD, 3.2, ""),
        ("Fourier MC (512 B f32)", [97.22, 93.06, 51.39, 20.83, 8.33], CYAN, 2.4, ""),
        ("Fourier 2D int8 (64 B)", [80.56, 79.86, 31.25, 15.28, 9.03], AMBER, 2.2, "6,3"),
        ("Fourier 2D f32 (256 B)", [80.56, 77.08, 31.25, 15.28, 9.03], "#facc15", 1.8, ""),
        ("PCA-32x32 (4 KB f32)", [100.00, 47.92, 19.44, 13.89, 9.03], VIOLET, 2.2, ""),
        ("Hu Stab (56 B f64)", [100.00, 18.75, 9.72, 8.33, 4.86], ROSE, 2.4, ""),
    ]
    occs = [0, 10, 20, 30, 40]
    for name, vals, col, sw, dash in series:
        pts = " ".join(f"{x_of(o):.1f},{y_of(v):.1f}" for o, v in zip(occs, vals))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr} points="{pts}"/>')
        for o, v in zip(occs, vals):
            cx, cy = x_of(o), y_of(v)
            lines.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.0" fill="{col}" stroke="{BG}" stroke-width="1.2"/>')
            if name.startswith("Geo60") and o in (20, 30, 40):
                tag = "TIE vs FMC / SIG vs F2D,PCA,Hu" if o in (20, 30) else "SIG vs Hu"
                lines.append(f'  <text x="{cx:.1f}" y="{cy - 10:.1f}" text-anchor="middle" fill="{EMERALD}" font-family="{FONT_MONO}" font-size="9.2" font-weight="700">{v:.1f}%</text>')
                if o == 20:
                    lines.append(f'  <text x="{cx + 8:.1f}" y="{cy - 22:.1f}" text-anchor="middle" fill="{MUTED}" font-family="{FONT_MONO}" font-size="8.2">({tag})</text>')
            elif name.startswith("Fourier MC") and o == 10:
                lines.append(f'  <text x="{cx + 8:.1f}" y="{cy - 10:.1f}" text-anchor="middle" fill="{CYAN}" font-family="{FONT_MONO}" font-size="9.0" font-weight="700">93.1% (SIG)</text>')
            elif name.startswith("Hu") and o in (10, 20):
                lines.append(f'  <text x="{cx + 10:.1f}" y="{cy + 4:.1f}" fill="{ROSE}" font-family="{FONT_MONO}" font-size="9.0" font-weight="700">{v:.1f}%</text>')

    lx, ly = px0 + 4, py0 + ph + 46
    for lbl, col, step in [
        ("Geo60 v3 (1 KB)", EMERALD, 138),
        ("Fourier MC (512 B)", CYAN, 152),
        ("Fourier 2D i8 (64 B)", AMBER, 162),
        ("Fourier 2D f32", "#facc15", 128),
        ("PCA-32 (4 KB)", VIOLET, 126),
        ("Hu Stab (56 B)", ROSE, 120),
    ]:
        lines.append(f'  <rect x="{lx}" y="{ly - 10}" width="11" height="11" rx="3" fill="{col}"/>')
        lines.append(f'  <text x="{lx + 15}" y="{ly}" fill="{TEXT}" font-family="{FONT_MONO}" font-size="9.3">{lbl}</text>')
        lx += step
    lines.append(f'  <text x="{px0 + 4}" y="{ly + 20}" fill="{MUTED}" font-family="{FONT_MONO}" font-size="9.2">Paired 36-cluster CIs: at 10% Fourier MC beats Geo60 (SIG); at 20%–30% Geo60 is TIE vs Fourier MC and SIG vs Fourier 2D (f32/i8), PCA &amp; Hu.</text>')
    lines.extend(_svg_footer(w, h))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_pareto_frontier_svg(out_path: Path) -> None:
    w, h = 960, 520
    lines = _svg_header(
        w, h,
        "Pareto Frontier: AVX2 Search Latency (ns/cmp) vs. Multi-Regime Accuracy",
        "N = 50,000 single-threaded AVX2 (log-x latency) across MPEG-7 Top-1 LOO, Hole Topology, and 20% Border Occlusion",
    )
    # 3 side-by-side panels sharing log-scale x-axis (1 ns -> 200 ns)
    import math as _m
    panels = [
        (
            28, 88, 294, 336,
            "A. MPEG-7 Top-1 LOO (Solid)",
            [
                ("F2D i8 (64 B)", 1.4, 93.6, AMBER, 10, -8),
                ("Geo60 K16", 17.1, 91.4, EMERALD, 10, -10),
                ("Geo60 Flat", 56.8, 91.1, "#34d399", -6, 16),
                ("FMC f32 (512 B)", 34.0, 86.9, CYAN, 8, 14),
                ("PCA f32 (4 KB)", 137.8, 88.9, VIOLET, -54, -10),
                ("Hu f64 (56 B)", 12.0, 55.4, ROSE, 10, 4),
            ],
        ),
        (
            334, 88, 294, 336,
            "B. Hole Topology (Hard Neg.)",
            [
                ("F2D i8 (64 B)", 1.4, 0.0, AMBER, 10, -8),
                ("Geo60 K16", 17.1, 83.3, EMERALD, 10, -10),
                ("FMC f32 (512 B)", 34.0, 82.2, CYAN, 10, 12),
                ("PCA f32 (4 KB)", 137.8, 77.2, VIOLET, -56, 14),
                ("Hu f64 (56 B)", 12.0, 91.1, ROSE, 10, -8),
            ],
        ),
        (
            640, 88, 294, 336,
            "C. 20% Border Occlusion",
            [
                ("F2D i8 (64 B)", 1.4, 31.3, AMBER, 10, -8),
                ("Geo60 K16", 17.1, 56.9, EMERALD, 10, -10),
                ("FMC f32 (512 B)", 34.0, 51.4, CYAN, 10, 12),
                ("PCA f32 (4 KB)", 137.8, 19.4, VIOLET, -56, -8),
                ("Hu f64 (56 B)", 12.0, 9.7, ROSE, 10, -8),
            ],
        ),
    ]
    log_min, log_max = _m.log10(1.0), _m.log10(200.0)
    for px, py, pw, ph, title, pts in panels:
        lines.append(f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>')
        lines.append(f'  <text x="{px + 12}" y="{py + 24}" fill="{TEXT}" font-family="{FONT_SANS}" font-size="12.5" font-weight="700">{escape(title)}</text>')
        gx0, gy0, gw, gh = px + 42, py + 44, pw - 56, ph - 82
        x_of = lambda ns: gx0 + ((_m.log10(max(1.0, ns)) - log_min) / (log_max - log_min)) * gw
        y_of = lambda pct: gy0 + gh - (pct / 100.0) * gh
        for pct in (0, 25, 50, 75, 100):
            yy = y_of(pct)
            lines.append(f'  <line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
            lines.append(f'  <text x="{gx0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" fill="{MUTED}" font-family="{FONT_MONO}" font-size="9">{pct}%</text>')
        for tick in (1, 10, 100):
            xx = x_of(tick)
            lines.append(f'  <line x1="{xx:.1f}" y1="{gy0}" x2="{xx:.1f}" y2="{gy0 + gh}" stroke="{GRID}" stroke-width="1"/>')
            lines.append(f'  <text x="{xx:.1f}" y="{gy0 + gh + 16}" text-anchor="middle" fill="{MUTED}" font-family="{FONT_MONO}" font-size="9">{tick}ns</text>')
        lines.append(f'  <text x="{gx0 + gw * 0.5:.1f}" y="{gy0 + gh + 30}" text-anchor="middle" fill="{MUTED}" font-family="{FONT_MONO}" font-size="8.5">Latency (ns/cmp, log scale) -></text>')
        for lbl, ns, pct, col, dx, dy in pts:
            cx, cy = x_of(ns), y_of(pct)
            r = 6.5 if lbl.startswith("Geo60 K16") else 5.0
            lines.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" stroke="{BG}" stroke-width="1.5"/>')
            lines.append(f'  <text x="{cx + dx:.1f}" y="{cy + dy:.1f}" fill="{col}" font-family="{FONT_MONO}" font-size="8.5" font-weight="700">{escape(lbl)}</text>')

    lines.append(f'  <rect x="28" y="438" width="906" height="48" rx="8" fill="{PANEL}" stroke="{BORDER}"/>')
    lines.append(f'  <text x="44" y="458" fill="{AMBER}" font-family="{FONT_MONO}" font-size="10" font-weight="700">Pareto Takeaway: Fourier 2D int8 (64 B, 1.4 ns/cmp) dominates solid unoccluded silhouettes (93.6% MPEG-7), but drops to 0.0% on holes &amp; 31.3% at 20% occlusion.</text>')
    lines.append(f'  <text x="44" y="475" fill="{EMERALD}" font-family="{FONT_MONO}" font-size="10" font-weight="700">Geo60 v3 Tiered K=16 (17.1 ns/cmp, pure uint8) sits on the general-purpose frontier: 91.4% MPEG-7, 83.3% holes, 56.9% at 20% occlusion &amp; 0.975 Flat-NN@16 in N=50k.</text>')
    lines.extend(_svg_footer(w, h))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    generate_cache_wall_svg(ASSETS_DIR / "cache_wall_n3_n6.svg")
    generate_l1_lut_speedup_svg(ASSETS_DIR / "l1_lut_speedup.svg")
    generate_invariance_comparison_svg(ASSETS_DIR / "invariance_comparison.svg")
    generate_mpeg7_benchmark_svg(ASSETS_DIR / "mpeg7_benchmark.svg")
    generate_occlusion_curve_svg(ASSETS_DIR / "occlusion_curve.svg")
    generate_pareto_frontier_svg(ASSETS_DIR / "pareto_frontier.svg")
    print("Generated 6 English v3.2.0 SVG charts in", ASSETS_DIR.name)


if __name__ == "__main__":
    main()
