# Geo60 v3.0.0 — Deterministic Dual-Plane `Z_240` Geometric Matching at 1,125 QPS on 1 CPU Thread

[![DOI](https://zenodo.org/badge/github/1485864885.svg)](https://doi.org/10.5281/zenodo.24899324)

**Author:** Tomás Perez Gorojovsky  
**Release:** `v3.0.0` (Dual-Plane Balanced LOD `512 B + 512 B`, L3-Resident Tiered `K=16` Search)  
**License:** [MIT](LICENSE) (public verification suite, baselines, C/AVX2 & ARM NEON benchmark, SVG charts, and offline HTML5 demo) · **Proprietary encoder:** see [NOTICE.md](NOTICE.md)  
**Requirements:** Python 3.10+ · `numpy` · `opencv-python-headless` · GCC/Clang (optional, for `avx2_bandwidth_bench.c`) · **CPU-Only (Zero GPU)**

---

## What Problem This Solves (First 15 Seconds)

If you need **rotation- and scale-invariant 2D geometric search on a CPU without a GPU**, standard pipelines force an ugly trade-off:
- **`float32` embeddings** consume `4 KB+` per shape and burn **4×–8× more memory bandwidth** (`195.3 MiB` for 50,000 shapes — spilling past L3 cache into DRAM).
- **Single-contour 2D Fourier descriptors** are blind to internal perforations (`disk` vs. 1/2/3-hole plates collapse to `0.0000` Recall@1).
- **PCA-aligned grids** break on $C_n$-symmetric shapes ($\lambda_1 \approx \lambda_2$).

**Geo60 v3.0.0** solves this by packing each shape into an opaque, deterministic **1 KB (`1024 B uint8`)** signature in **$\mathbb{Z}_{240}$** (`[0..239]`, `1.5°` per bin, `240 = lcm(12, 16, 30, 60)`), partitioned into two cache-aligned **Dual-Plane Balanced LOD** halves:
- **Plane 0 (`512 B`, bytes `0..511`):** Coarse macro-structure for ultra-fast Stage-1 filtering (`24.41 MiB` for `50,000` shapes — **fits entirely inside a 32 MiB L3 cache**).
- **Plane 1 (`512 B`, bytes `512..1023`):** Base-240 differential residual evaluated only on the **Top-$K$ (`K = 16`, `8 KiB`)** candidates via exact additive refinement ($D_{\text{total}} = D_0 + D_1$).

Matched via **exact branchless circular L1 distance with zero `float32` and zero integer division (`DIV`)**:

- **1,125 QPS on 1 CPU thread (`0.889 ms` p50 / `17.8 ns/cmp` across 50,000 shapes = `24.42 MiB` active working set)**, sustaining **`26.83 GiB/s` (`28.81 GB/s`)** effective throughput in AVX2 — **`2.91×` faster than Flat `1024 B` (`2.583 ms`), `2.18×` faster than `AVX2 int8` dot product (`1.934 ms`), and `7.68×` faster than `AVX2 float32` (`6.831 ms`)**.
- **Built for Edge, Embedded, IoT, and GPU-less SoCs (x86 AVX2 / ARM NEON / Cortex-A / Cortex-M / RISC-V / WASM):** L1d (`32 KiB`) holds the `1 KB` query and `256 B` scalar LUT, while the 4-instruction branchless `uint8` kernel produces **bit-exact (`err = 0`)** results across `x86_64`, `ARM64` (`vabdq_u8`/`vminq_u8`/`vpaddlq_u8`), Python, and browser JS/WASM.
- **Audited Live on Real Pre-Encoded `.npz` Vectors (`v3.0.0`):** Beats `Fourier Multi-Contour + Holes (512 B f32)` on **Extreme Scale (`0.9444` vs `0.9194`)**, **Hard Negatives (`0.8750` vs `0.8694`, `AUC 1.0000`)**, **Hole Topology (`0.8333` vs `0.8222`)**, and **Unseen Held-Out Organic (`1.0000` vs `0.9833`)**, while **tying `0.9444`** on both **Arbitrary Rotation** and **Off-Grid Stress** with zero `float32` or FFTs on the matching path.
- **Zero-Loss Tiered Retrieval (`Test 6`):** **`Plane 0 Recall@16 = 1.0000`** across all 5 evaluation regimes, matching Flat `1024 B` Top-1 retrieval with **`0.0000`** degradation.

---

## Live Zero-Dependency Browser Demo & Technical Writeup

- **Interactive Demo (offline HTML5 Canvas + pure JS, zero CDN, Live Dual-Plane `512 B + 512 B` Inspector):** [https://tpglexos.github.io/geo60-discrete-benchmark/](https://tpglexos.github.io/geo60-discrete-benchmark/) ([index.html](index.html), byte-for-byte mirror of [demo.html](demo.html)).
- **Engineering Writeup (`r/simd` / Systems Deep Dive):** [WRITEUP.md](WRITEUP.md) — covers the journey from 60 FPS terminal Braille grids to `Z_240` integer arithmetic, L3-resident Dual-Plane Balanced LOD, and branchless AVX2/NEON kernels.

---

## 1-Command Reproduction

```bash
# 1. Full live Python benchmark suite (Tests 1–6: 36 archetypes + 24 held-out shapes + Dual-Plane K=16 audit)
pip install -r requirements.txt
python3 run_reproducible_bench.py

# 2. Standalone C/AVX2 & ARM NEON bandwidth benchmark (Tiered K=16 512+512 vs. Flat 1024 vs. int8 dot vs. float32 dot)
gcc -O3 -march=native -mavx2 avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm
/tmp/avx2_bandwidth_bench

# 3. Isolated anti-leak & visual demo test suite
python3 -m unittest test_public_showcase.py test_visual_demo.py -v
```

---

## Black-Box Evaluation & Dual-Plane Architecture

```text
  [ Base Catalog (36 archetypes, 1,460Q) + Unseen Held-Out Set (24 shapes, 120Q) ]
                                    │
                  ┌─────────────────┴───────────────────┐
                  ▼                                     ▼
   [ Opaque Geo60 v3 Sigs (1024 B u8) ]    [ 7 Live Public CPU Baselines ]
   data/geo60_eval_signatures.npz           • Fourier Multi-Contour + Holes (512 B f32)
   data/geo60_heldout_signatures.npz        • Fourier 2D Contour (256 B f32)
     ├─ Plane 0 (512 B): Coarse L3 Scan     • PCA-32×32 (4096 B f32)
     └─ Plane 1 (512 B): Top-K=16 Refine    • Dense 32×32 int8 (1024 B) & f32 (4096 B)
                  │                         • ORB + BFMatcher · Hu Moments (56 B)
                  ▼
   Public Z_240 Circular L1 Distance (D_total = D0 + D1)
   (computed LIVE · Cluster Bootstrap 95% · Bit-exact err = 0)
```

The proprietary encoder remains outside this repository (see [NOTICE.md](NOTICE.md)). All public metrics — including Geo60 v3 — are computed **live** from the `.npz` files with zero hardcoded tables in [run_reproducible_bench.py](run_reproducible_bench.py).

---

## Audited Live Results (`v3.0.0` `.npz` · AMD Ryzen 7 5700X · 1 CPU Thread · Cluster Bootstrap 1,000 Resamples)

![Cache Wall](assets/cache_wall_n3_n6.svg)

![L1 LUT & AVX2 Speedup](assets/l1_lut_speedup.svg)

![Invariance Comparison](assets/invariance_comparison.svg)

### 1. Base Catalog (`36` archetypes · `360` queries/regime · 95% Cluster Block Bootstrap CIs)

| Regime (`Q = 360`) | Method | Bytes | Recall@1 | 95% CI (36-Cluster Bootstrap) | MRR | ROC-AUC | Cohen's $d$ |
|---|---|---:|---:|---|---:|---:|---:|
| **Scale Extreme** (`0.25x..4.0x`) | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | **1.0000** | `[1.0000, 1.0000]` | **1.0000** | **0.9999** | +2.09 |
| | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.9444** | `[0.8611, 1.0000]` | **0.9722** | **0.9973** | **+3.04** |
| | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9194 | `[0.8306, 0.9861]` | 0.9583 | 0.9961 | +1.17 |
| | PCA-32×32 (`f32`) | 4096 B | 0.7611 | `[0.6806, 0.8362]` | 0.7964 | 0.9006 | +1.67 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9842 | +1.03 |
| **Arbitrary Rotation** | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.9444** | `[0.8611, 1.0000]` | **0.9722** | **0.9978** | **+3.03** |
| | Fourier Multi-Contour + Holes (`f32`) | 512 B | **0.9444** | `[0.8611, 1.0000]` | **0.9722** | **0.9987** | +1.17 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9868 | +1.04 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6667 | `[0.5528, 0.7750]` | 0.7215 | 0.8814 | +1.54 |
| | ORB + BFMatcher | 2927 B | 0.4278 | `[0.2944, 0.5639]` | 0.5844 | 0.8893 | +2.42 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2472 | `[0.1667, 0.3445]` | 0.3525 | 0.6799 | +0.67 |
| | Hu Moments (`f64`) | 56 B | 0.2278 | `[0.1277, 0.3334]` | 0.3075 | 0.6151 | +2.25 |
| **Hard Negatives** (global) | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.8750** | `[0.6772, 1.0000]` | **0.9375** | **1.0000** | **+6.12** |
| | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.8694 | `[0.6688, 1.0000]` | 0.9338 | **1.0000** | +2.68 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6972 | `[0.5123, 0.8321]` | 0.7393 | 0.7888 | +0.90 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.5306 | `[0.3800, 0.6846]` | 0.6104 | 0.7607 | +0.80 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.4583 | `[0.2500, 0.7500]` | 0.6146 | 0.6973 | +1.24 |
| **Test 4: Off-Grid Stress** | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.9444** | `[0.8611, 1.0000]` | **0.9722** | **0.9978** | **+3.02** |
| (`17°/23°/72°`, scale, shift, alias) | Fourier Multi-Contour + Holes (`f32`) | 512 B | **0.9444** | `[0.8611, 1.0000]` | **0.9722** | **0.9985** | +1.17 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9857 | +1.04 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6778 | `[0.5667, 0.7862]` | 0.7302 | 0.8778 | +1.52 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2361 | `[0.1500, 0.3389]` | 0.3337 | 0.6792 | +0.68 |

- **Hard-Negative Sub-Regimes:**
  - `star_vs_polygon` (`Q=180`): exact tie at **`0.9167 [0.7500, 1.0000]`** (`AUC 1.0000`) across **Geo60 v3 (`d = +6.76`)**, `Fourier Multi-Contour` (`d = +4.74`), and `Fourier 2D` (`d = +3.72`).
  - `hole_topology` (`Q=180`): **Geo60 v3 reaches `0.8333 [0.5000, 1.0000]` (`AUC 1.0000`, `d = +5.97`)** vs. `Fourier Multi-Contour (512 B)` **`0.8222 [0.5000, 1.0000]` (`AUC 1.0000`, `d = +4.59`)**, while single-contour `Fourier 2D` collapses to `0.0000`.

### 2. Test 5 — Out-of-Sample Held-Out Set (`held_out_organic`, `seed=1337`, `24` unseen shapes, `Q = 120`)

| Method (`held_out_organic`, `Q = 120`) | Bytes | Recall@1 | 95% CI (24-Cluster Bootstrap) | MRR | ROC-AUC | Cohen's $d$ |
|---|---:|---:|---|---:|---:|---:|
| **Geo60 v3 (`Z_240 u8`, live held-out `.npz`)** | **512+512 B** | **1.0000** | **`[1.0000, 1.0000]`** | **1.0000** | **1.0000** | **+2.23** |
| PCA-32×32 (`f32`, 4× RAM) | 4096 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 1.0000 | +3.34 |
| Fourier 2D Contour (`f32`) | 256 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 0.9997 | +1.40 |
| Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9833 | `[0.9583, 1.0000]` | 0.9917 | 0.9924 | +1.06 |
| Hu Moments (`f64`) | 56 B | 0.9667 | `[0.9083, 1.0000]` | 0.9723 | 0.9891 | +7.14 |
| ORB + BFMatcher | 5825 B | 0.5583 | `[0.4167, 0.6917]` | 0.7104 | 0.9435 | +1.95 |
| Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.1333 | `[0.0667, 0.1917]` | 0.2590 | 0.6051 | +0.36 |

### 3. Test 6 — Dual-Plane Balanced LOD Funnel Audit (`Plane 0` Top-16 + `Plane 1` Exact Refinement)

| Regime | Queries | Plane 0 `Recall@16` | Tiered `K=16` (`D0+D1`) `R@1` | Flat `1024 B` `R@1` | Degradation |
|---|---:|---:|---:|---:|---:|
| `scale_extreme` | 360 | **1.0000** | **0.9722** | 0.9722 | **0.0000** |
| `rot_arbitrary` | 360 | **1.0000** | **0.9722** | 0.9722 | **0.0000** |
| `hard_negatives` | 360 | **1.0000** | **0.9583** | 0.9583 | **0.0000** |
| `off_grid_stress` | 360 | **1.0000** | **0.9722** | 0.9722 | **0.0000** |
| `held_out_organic` | 120 | **1.0000** | **1.0000** | 1.0000 | **0.0000** |

*(Note: `Test 6` evaluates exact class-level Top-1 agreement between `Tiered K=16` and `Flat 1024 B` across all catalog entries without the pairwise hard-negative tie-break filter used in `Test 3`.)*

### 4. Fair C/AVX2 Memory & L3 Bandwidth Comparison (`avx2_bandwidth_bench.c`, `N = 50,000 × 1024`)

Self-contained public benchmark compiled with `gcc -O3 -march=native -mavx2` (1 CPU thread, Ryzen 7 5700X with 32 MiB L3, verified `err = 0`):

| AVX2 Kernel (`N = 50,000 × 1024`) | Active Footprint | p50 (ms) | ns / comp | p95 (ms) | QPS | Effective Bandwidth |
|---|---:|---:|---:|---:|---:|---:|
| **AVX2 $\mathbb{Z}_{240}$ Tiered `K=16` (`512+512 B`, L3)** | **24.422 MiB** | **0.889** | **17.8 ns** | `1.131` | **1,125.1** | **26.83 GiB/s (28.81 GB/s)** |
| **AVX2 `int8` dot product** (`maddubs` + `madd`) | 48.828 MiB | 1.934 | 38.7 ns | `2.391` | 516.9 | 24.65 GiB/s (26.47 GB/s) |
| **AVX2 $\mathbb{Z}_{240}$ Flat `1024 B`** (`subs`+`min`+`sad`) | 48.828 MiB | 2.583 | 51.7 ns | `3.076` | 387.1 | 18.46 GiB/s (19.82 GB/s) |
| **AVX2 `float32` dot product** (`fmadd_ps`, 4× RAM) | 195.312 MiB | 6.831 | 136.6 ns | `7.720` | 146.4 | 27.92 GiB/s (29.98 GB/s) |

> **Architectural takeaway:** By splitting the `1024 B` signature into two cache-aligned `512 B` planes, Stage 1 (`50,000 × 512 B = 24.41 MiB`) **fits cleanly inside a 32 MiB L3 cache** instead of spilling to DRAM (`48.83 MiB`), delivering **`2.91×` speedup over Flat `1024 B`** and **`7.68×` speedup over `AVX2 float32`** with **`0.0000` Top-1 loss** and `err = 0` bit-exact parity.

---

## Mathematical Foundations & Honest Caveats

1. **Exact $C_{12}$ Lattice ($\mathbb{Z}[\zeta_{12}]$) vs. $\mathbb{Z}_{240}$ Angular Quantization:**
   - The `0.000e+00` drift after `100,000` chained steps applies strictly to exact `+30°` rotations in $\mathbb{Z}[\zeta_{12}]$ (`(-c3, c0, c1 + c3, c2)`, determinant `+1`) vs. incremental `float32`/`float64` matrix multiplication. *(Caveat: a `k mod 12` lookup table also has zero drift on multiples of `30°`, whereas $\mathbb{Z}[\zeta_{12}]$ supports drift-free vector composition on the lattice.)*
   - For arbitrary rasterized orientations, $\mathbb{Z}_{240}$ discretizes the circle in uniform **$1.5^\circ$** steps: exact on $C_5$ (`72° = 48`), $C_8$ (`45° = 30`), and $C_{12}$ (`30° = 20`), and strictly bounded to **$\le \pm 0.75^\circ$** off-grid.
2. **Pure Topology Separated from Rendering (`N_3 → N_6`):**
   - Expanding `272,791` Spectre tiles (`N_6`) with exact dual adjacency (`742,556` edges) occupies `4.42 MB` in $\mathbb{Z}[\zeta_{12}]$ (`17 B/tile`) vs. `29.14 MB` in materialized `float32` polygons (`112 B/tile`, `6.59×`). *(Caveat: compares an implicit hierarchical lattice reference against materialized 14-vertex polygons; a minimal un-materialized float pose `(x, y, rot_k)` takes `~9 B`.)*

---

## Signature Contract & Known Failure Modes

> *The Geo60 encoder is exposed strictly as a black box (see [NOTICE.md](NOTICE.md)). Full tables and `SHA-256` digests are published in [VERIFIED_GEO60_AUDIT.md](VERIFIED_GEO60_AUDIT.md).*

- **Format & Determinism:** `1024` `uint8` bytes in `[0, 239]` partitioned into two `512 B` cache-aligned planes (`Plane 0` + `Plane 1`), deterministic across `x86_64`, `ARM64`, and browser JS/WASM with zero random seed.
- **Zero-`DIV` Exact Metric:** circular L1 distance $D_0 + D_1 = \sum_{j=0}^{511} d_{\mathbb{Z}_{240}}(a_j, b_j) + \sum_{j=512}^{1023} d_{\mathbb{Z}_{240}}(a_j, b_j)$ with bit-exact parity (`err = 0`) across C/AVX2, ARM NEON, Python, and JS.
- **Measured Failure Modes:**
  1. **Morphological hole closure (`Test 4`):** `R@1 = 1.00` at `k = 9 px` and `25 px` (`0/5` collapsed), dropping to **`0.60` at `k = 45 px` and `75 px`** (`2/5` sealed holes collapse into their solid twin).
  2. **Spectral trade-off (`Fourier Multi-Contour 512 B`):** if your pipeline allows `float32`, hierarchical contour extraction (`RETR_CCOMP`), and FFTs, `Fourier Multi-Contour` ties Geo60 v3 on clean synthetic rotations and off-grid stress (`0.9444`), whereas Geo60 v3 wins on extreme scale (`0.9444` vs. `0.9194`), hard negatives (`0.8750` vs. `0.8694`), hole topology (`0.8333` vs. `0.8222`), and unseen organic shapes (`1.0000` vs. `0.9833`) while scanning `512 B` coarse planes in L3 at `1,125 QPS` with a pure `uint8` hot path.
  3. **Severe partial occlusion (`>25–30%`), extreme downsampling (`< 16×16` px), and perspective warp** degrade 2D similarity invariance.
  4. **Off-grid quantization bound (`±0.75°`):** not intended for sub-degree metrology.
