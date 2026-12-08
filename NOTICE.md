# NOTICE — Authorship & Intellectual Property

**Author & Rights Holder:** Tomás Perez Gorojovsky  
**Project:** Geo60 — Exact Integer Arithmetic in $\mathbb{Z}[\zeta_{12}]$ & $\mathbb{Z}_{240}$

---

## 1. Open Components for Independent Technical Audit (MIT)

The files in this public directory (`run_reproducible_bench.py`, `avx2_bandwidth_bench.c`, `generate_charts.py`, `demo.html`, `index.html`, `test_public_showcase.py`, `test_visual_demo.py`, `requirements.txt`, `README.md`, `WRITEUP.md`, and `VERIFIED_GEO60_AUDIT.md`) are released under the [MIT License](LICENSE) to enable independent, reproducible, CPU-only verification of:

- Exact integer arithmetic in $\mathbb{Z}[\zeta_{12}]$ and zero numerical drift compared to incremental `float32` / `float64` matrix integration.
- Zero-`DIV` modular arithmetic and branchless `uint8` circular L1 SIMD scanning (`avx2_bandwidth_bench.c` and L1d `LUT[256]`) over 50,000-signature catalogs (`48.828 MiB`).
- Reproducible evaluation of opaque pre-encoded `1024 B uint8` signatures (`.npz`) against public industry baselines (Fourier Multi-Contour + Holes, Fourier 2D Contour, PCA-32×32, Dense `int8`/`float32`, ORB + BFMatcher, and Hu Moments).

## 2. Reserved Intellectual Property (All Rights Reserved)

No commercial license, redistribution, or reverse-engineering rights are granted for the proprietary encoder referenced strictly as a black box in this repository, which remains the exclusive intellectual property of **Tomás Perez Gorojovsky**:

- The proprietary **Geo60** geometric encoding engine producing the opaque `1024 B uint8` signatures in $\mathbb{Z}_{240}$.
- Associated proprietary projection, normalization, and hierarchical decomposition pipelines outside this public benchmark suite.

For technical licensing, full-engine access, or research collaboration, please contact **Tomás Perez Gorojovsky** directly.
