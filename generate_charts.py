#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_charts.py
==================
Generador 100% Python stdlib (cero dependencias externas) de gráficos vectoriales
SVG en tema oscuro para la demostración visual de Geo60.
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
        f'  <text x="{w - 28}" y="{h - 14}" text-anchor="end" fill="{MUTED}" font-family="{FONT_MONO}" font-size="10">Geo60 Public Visual Suite · Tomás Perez Gorojovsky</text>',
        "</svg>",
    ]


def generate_cache_wall_svg(out_path: Path) -> None:
    w, h = 920, 500
    lines = _svg_header(
        w, h,
        "Muro de Caché (N₃ → N₆): Enteros Z[ζ₁₂] vs. Polígonos float32",
        "Huella de memoria en escala logarítmica para 559 → 272,791 teselas Spectre (umbrales L1d 32 KiB y L2 512 KiB)",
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

    for kb, lbl, col in [(32.0, "Umbral L1d (32 KiB)", AMBER), (512.0, "Umbral L2 (512 KiB)", VIOLET)]:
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
    lines.append(f'  <text x="{px0 + 64}" y="{py0 + 36}" fill="{TEXT}" font-family="{FONT_MONO}" font-size="11">Polígonos float32 (6.4× más RAM)</text>')
    lines.append(f'  <line x1="{px0 + 30}" y1="{py0 + 52}" x2="{px0 + 56}" y2="{py0 + 52}" stroke="{EMERALD}" stroke-width="3"/>')
    lines.append(f'  <text x="{px0 + 64}" y="{py0 + 56}" fill="{TEXT}" font-family="{FONT_MONO}" font-size="11">Enteros Z[ζ₁₂] (16 B/tesela)</text>')
    lines.extend(_svg_footer(w, h))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_l1_lut_speedup_svg(out_path: Path) -> None:
    w, h = 920, 480
    lines = _svg_header(
        w, h,
        "Aceleración L1 LUT (Sin DIV) y Kernel C/AVX2 en Catálogo N = 50,000",
        "Throughput modular (6.1×), latencia 50k: 76.8 ms → 15.1 ms (SIMD) → 1.92 ms (AVX2, 38.4 ns/cmp) con 4× menos RAM",
    )
    lx, ly, lw, lh = 32, 86, 396, 352
    lines.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>')
    lines.append(f'  <text x="{lx + 18}" y="{ly + 28}" fill="{TEXT}" font-family="{FONT_SANS}" font-size="14" font-weight="700">Throughput Modular Z₂₄₀ (Mops/s)</text>')
    lines.append(f'  <text x="{lx + 18}" y="{ly + 46}" fill="{MUTED}" font-family="{FONT_MONO}" font-size="11">Eliminando instrucción DIV mediante LUT en L1</text>')

    base_y, max_bar_h = ly + lh - 56, 210.0
    for i, (lbl, val, col, vtxt) in enumerate([
        ("Baseline (con DIV)", 810.0, ROSE, "810 Mops/s"),
        ("L1 LUT (sin DIV)", 4943.0, EMERALD, "4,943 Mops/s (6.1×)"),
    ]):
        bh = (val / 5500.0) * max_bar_h
        bx = lx + 48 + i * 180
        by = base_y - bh
        lines.append(f'  <rect x="{bx}" y="{by:.1f}" width="115" height="{bh:.1f}" rx="6" fill="{col}" fill-opacity="0.88"/>')
        lines.append(f'  <text x="{bx + 57.5:.1f}" y="{by - 10:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700">{vtxt}</text>')
        lines.append(f'  <text x="{bx + 57.5:.1f}" y="{base_y + 20}" text-anchor="middle" fill="{TEXT}" font-family="{FONT_MONO}" font-size="11">{lbl}</text>')
    lines.append(f'  <line x1="{lx + 24}" y1="{base_y}" x2="{lx + lw - 24}" y2="{base_y}" stroke="{BORDER}" stroke-width="1.5"/>')

    rx, ry, rw, rh = 448, 86, 440, 352
    lines.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>')
    lines.append(f'  <text x="{rx + 18}" y="{ry + 28}" fill="{TEXT}" font-family="{FONT_SANS}" font-size="14" font-weight="700">Búsqueda en Catálogo N = 50,000</text>')
    lines.append(f'  <text x="{rx + 18}" y="{ry + 46}" fill="{MUTED}" font-family="{FONT_MONO}" font-size="10.5">Latencia p50 (ms) y RAM residente (1 hilo CPU)</text>')

    for i, (lbl, val, ram, col, vtxt) in enumerate([
        ("int16 / f32 ref", 76.8, "195.3 MB f32", ROSE, "76.8 ms"),
        ("Geo60 SIMD u8", 15.1, "48.8 MB RAM", CYAN, "15.1 ms"),
        ("Geo60 AVX2", 1.92, "38.4 ns/cmp", EMERALD, "1.92 ms (40×)"),
    ]):
        bh = max(10.0, (val / 90.0) * max_bar_h)
        bx = rx + 30 + i * 134
        by = base_y - bh
        lines.append(f'  <rect x="{bx}" y="{by:.1f}" width="102" height="{bh:.1f}" rx="6" fill="{col}" fill-opacity="0.90"/>')
        lines.append(f'  <text x="{bx + 51.0:.1f}" y="{by - 10:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT_MONO}" font-size="11" font-weight="700">{vtxt}</text>')
        lines.append(f'  <text x="{bx + 51.0:.1f}" y="{base_y + 20}" text-anchor="middle" fill="{TEXT}" font-family="{FONT_MONO}" font-size="10.5">{lbl}</text>')
        lines.append(f'  <text x="{bx + 51.0:.1f}" y="{base_y + 37}" text-anchor="middle" fill="{AMBER}" font-family="{FONT_MONO}" font-size="10">{ram}</text>')
    lines.append(f'  <line x1="{rx + 20}" y1="{base_y}" x2="{rx + rw - 20}" y2="{base_y}" stroke="{BORDER}" stroke-width="1.5"/>')

    lines.extend(_svg_footer(w, h))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_invariance_comparison_svg(out_path: Path) -> None:
    w, h = 920, 520
    lines = _svg_header(
        w, h,
        "Comparativa de Invariancia y Negativos Difíciles (Recall@1 %)",
        "Geo60 Z₂₄₀ (1 KB, d=+13.47) frente a Fourier 2D (256 B, d=+1.03..+7.37), PCA-32×32 (4 KB), Dense f32, ORB y Hu",
    )
    px0, py0, pw, ph = 74, 94, 810, 310
    lines.append(f'  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="8" fill="{PANEL}" stroke="{BORDER}"/>')
    y_of = lambda pct: py0 + ph - (pct / 100.0) * (ph - 26)

    for pct in (0, 25, 50, 75, 100):
        yy = y_of(pct)
        lines.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lines.append(f'  <text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}" font-family="{FONT_MONO}" font-size="11">{pct}%</text>')

    groups = [
        (
            "Rotación Arbitraria",
            [("Geo60", 98.4, EMERALD), ("Fourier 2D", 100.0, CYAN), ("PCA-32×32", 79.2, AMBER), ("Dense f32", 29.7, ROSE)],
        ),
        (
            "Escala Extrema",
            [("Geo60", 98.4, EMERALD), ("Fourier 2D", 100.0, CYAN), ("PCA-32×32", 81.3, AMBER), ("Hu", 48.4, VIOLET)],
        ),
        (
            "Negativos Difíciles",
            [("Geo60", 100.0, EMERALD), ("Fourier 2D", 100.0, CYAN), ("PCA-32×32", 83.3, AMBER), ("ORB / f32", 73.3, ROSE), ("Hu", 23.3, VIOLET)],
        ),
    ]
    group_w = pw / len(groups)
    base_y = y_of(0)
    for gi, (gname, series) in enumerate(groups):
        gx_center = px0 + (gi + 0.5) * group_w
        bar_w = 40 if len(series) == 4 else 35
        gap = 8
        start_x = gx_center - (len(series) * bar_w + (len(series) - 1) * gap) * 0.5
        for si, (_, val, col) in enumerate(series):
            bx = start_x + si * (bar_w + gap)
            by = y_of(val)
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{base_y - by:.1f}" rx="4" fill="{col}" fill-opacity="0.9"/>')
            lines.append(f'  <text x="{bx + bar_w * 0.5:.1f}" y="{by - 6:.1f}" text-anchor="middle" fill="{col}" font-family="{FONT_MONO}" font-size="10" font-weight="700">{val:.1f}%</text>')
        lines.append(f'  <text x="{gx_center:.1f}" y="{base_y + 22}" text-anchor="middle" fill="{TEXT}" font-family="{FONT_SANS}" font-size="12" font-weight="600">{escape(gname)}</text>')

    lx, ly = px0 + 14, py0 + ph + 46
    for lbl, col, step in [
        ("Geo60 Z₂₄₀ (1 KB · d=+13.47)", EMERALD, 198),
        ("Fourier 2D (256 B · d=+1.03)", CYAN, 192),
        ("PCA-32×32 (4 KB)", AMBER, 138),
        ("Dense f32 / ORB", ROSE, 136),
        ("Hu Moments", VIOLET, 120),
    ]:
        lines.append(f'  <rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="3" fill="{col}"/>')
        lines.append(f'  <text x="{lx + 17}" y="{ly}" fill="{TEXT}" font-family="{FONT_MONO}" font-size="10.2">{lbl}</text>')
        lx += step
    lines.append(f'  <text x="{px0 + 14}" y="{ly + 20}" fill="{MUTED}" font-family="{FONT_MONO}" font-size="10">Nota: Fourier 2D opera solo sobre contorno externo (ignora huecos internos) y reduce margen d (+1.03 vs. Geo60 +2.54); PCA falla en simetrías C_n (λ₁≈λ₂).</text>')
    lines.extend(_svg_footer(w, h))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    generate_cache_wall_svg(ASSETS_DIR / "cache_wall_n3_n6.svg")
    generate_l1_lut_speedup_svg(ASSETS_DIR / "l1_lut_speedup.svg")
    generate_invariance_comparison_svg(ASSETS_DIR / "invariance_comparison.svg")
    print("Generated 3 SVG charts in", ASSETS_DIR.name)


if __name__ == "__main__":
    main()
