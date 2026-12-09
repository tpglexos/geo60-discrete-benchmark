#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_distractors_50k.py
===========================
Deterministic generator for 48,600 binary 256x256 distractor silhouettes
(seed=2026) used to scale the 1,400-shape MPEG-7 CE-Shape-1 Part B catalog
up to N = 50,000 shapes without bundling a >50 MB archive in the repository.

Uses only stdlib + numpy + cv2 (zero external font/image dependencies).
Produces reproducible centered 256x256 binary masks ({0, 255}, inner=200 px)
combining Hershey glyph silhouettes, compound strokes, and anisotropic/rotated
geometric perturbations with deduplication.

Author: Tomás Perez Gorojovsky
License: MIT (see LICENSE)
"""

from __future__ import annotations

import argparse
import hashlib
from typing import Iterator, List

import cv2
import numpy as np

HERSHEY_FONTS = (
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_PLAIN,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
    cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
)


def _center_mask_256(mask: np.ndarray, inner: int = 200) -> np.ndarray:
    b = (mask > 127).astype(np.uint8) * 255
    ys, xs = np.nonzero(b)
    if ys.size < 64:
        return np.zeros((256, 256), dtype=np.uint8)
    crop = b[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    h, w = crop.shape[:2]
    sc = float(inner) / float(max(h, w))
    nh, nw = max(2, int(round(h * sc))), max(2, int(round(w * sc)))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
    rs = (cv2.resize(crop, (nw, nh), interpolation=interp) > 127).astype(np.uint8) * 255
    canvas = np.zeros((256, 256), dtype=np.uint8)
    canvas[(256 - nh) // 2:(256 - nh) // 2 + nh, (256 - nw) // 2:(256 - nw) // 2 + nw] = rs
    return canvas


def build_base_glyph_bank() -> List[np.ndarray]:
    """Build deterministic base bank of filled glyph silhouettes using OpenCV Hershey fonts."""
    chars = [chr(c) for c in range(0x21, 0x7F)]
    seen = set()
    bank: List[np.ndarray] = []
    for font in HERSHEY_FONTS:
        for thick in (8, 14):
            for ch in chars:
                canvas = np.zeros((256, 256), dtype=np.uint8)
                cv2.putText(canvas, ch, (48, 196), font, 5.2, 255, thick, cv2.LINE_AA)
                m = _center_mask_256(canvas)
                if cv2.countNonZero(m) < 350:
                    continue
                hsh = hashlib.blake2b(m.tobytes(), digest_size=12).digest()
                if hsh not in seen:
                    seen.add(hsh)
                    bank.append(m)
    return bank


def iter_distractor_masks(n_distractors: int = 48600, seed: int = 2026) -> Iterator[np.ndarray]:
    """Yield `n_distractors` deterministic 256x256 binary distractor masks."""
    bank = build_base_glyph_bank()
    n_base = len(bank)
    rng = np.random.default_rng(int(seed))
    for i in range(int(n_distractors)):
        if i < n_base:
            yield bank[i]
            continue
        b1 = bank[int(rng.integers(0, n_base))]
        deg = float(rng.uniform(0.0, 360.0))
        sx = float(rng.uniform(0.68, 1.38))
        sy = float(rng.uniform(0.68, 1.38))
        mat = cv2.getRotationMatrix2D((128.0, 128.0), deg, 1.0)
        mat[0, 0] *= sx
        mat[0, 1] *= sx
        mat[1, 0] *= sy
        mat[1, 1] *= sy
        warped = (cv2.warpAffine(b1, mat, (256, 256), flags=cv2.INTER_LINEAR, borderValue=0) > 127).astype(np.uint8) * 255
        if (i % 3) == 0:
            b2 = bank[int(rng.integers(0, n_base))]
            tx = int(rng.integers(-36, 37))
            ty = int(rng.integers(-36, 37))
            m2 = np.roll(np.roll(b2, tx, axis=1), ty, axis=0)
            warped = cv2.bitwise_or(warped, m2)
        m = _center_mask_256(warped)
        yield m if cv2.countNonZero(m) >= 200 else b1


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic 48,600-shape distractor generator (seed=2026)")
    parser.add_argument("--count", type=int, default=100, help="Number of sample distractors to verify")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    bank = build_base_glyph_bank()
    n_ok = sum(1 for m in iter_distractor_masks(args.count, seed=args.seed) if m.shape == (256, 256) and cv2.countNonZero(m) > 0)
    print(f"Base glyph bank={len(bank)} | Verified {n_ok}/{args.count} deterministic distractors (seed={args.seed})")


if __name__ == "__main__":
    main()
