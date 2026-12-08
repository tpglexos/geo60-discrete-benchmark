# Geo60 — Deterministic 1 KB `Z_240` Geometric Matching at ~520 QPS on 1 CPU Thread

[![DOI](https://zenodo.org/badge/github/1485864885.svg)](https://doi.org/10.5281/zenodo.24899324)

**Author:** Tomás Perez Gorojovsky  
**License:** [MIT](LICENSE) (public verification suite, baselines, C/AVX2 benchmark, SVG charts, and offline HTML5 demo) · **Proprietary encoder:** see [NOTICE.md](NOTICE.md)  
**Requirements:** Python 3.10+ · `numpy` · `opencv-python-headless` · GCC (optional, for `avx2_bandwidth_bench.c`) · **CPU-Only (Zero GPU)**

---

## What Problem This Solves (First 15 Seconds)

If you need **rotation- and scale-invariant 2D geometric search on a CPU without a GPU**, standard pipelines force an ugly trade-off:
- **`float32` embeddings** consume `4 KB+` per shape and burn **4× DRAM bandwidth** (`195.3 MiB` for 50,000 shapes).
- **Single-contour 2D Fourier descriptors** are blind to internal perforations (`disk` vs. 1/2/3-hole plates collapse to `0.0000` Recall@1).
- **PCA-aligned grids** break on $C_n$-symmetric shapes ($\lambda_1 \approx \lambda_2$).

**Geo60** solves this by packing each shape into an opaque, deterministic **1 KB (`1024 B uint8`)** signature in **$\mathbb{Z}_{240}$** (`[0..239]`, `1.5°` per bin, `240 = lcm(12, 16, 30, 60)`), matched via **exact branchless circular L1 distance with zero `float32` and zero integer division (`DIV`)**:

- **~520 QPS on 1 CPU thread (`1.92 ms` fused top-1 / `2.55 ms` full scan across 50,000 shapes = `48.83 MiB`)**, sustaining `20–25 GB/s` effective DRAM bandwidth in AVX2 (`2.67×–3.55×` faster than `AVX2 float32` simply by streaming **4× fewer bytes from DRAM**).
- **Built for Edge, Embedded, IoT, and GPU-less SoCs (ARM NEON / Cortex-A / Cortex-M / RISC-V / WASM):** L1d (`32 KiB`) holds the `1 KB` query (and `256 B` scalar LUT), while the 4-instruction branchless `uint8` kernel produces **bit-exact (`err = 0`)** results across `x86_64`, `ARM64`, and browser JS/WASM.
- **Audited Live on Real Pre-Encoded `.npz` Vectors (v2):** Beats `Fourier Multi-Contour + Holes (512 B f32)` on **Extreme Scale (`0.9361` vs `0.9194`)**, **Hard Negatives (`0.8750` vs `0.8694`, `AUC 1.0000`)**, **Hole Topology (`0.8333` vs `0.8222`)**, and **Unseen Held-Out Organic (`1.0000` vs `0.9833`)**, while staying within `0.55 pp` on Arbitrary Rotation (`0.9389` vs `0.9444`) with zero `float32` or FFTs on the matching path.

---

## Live Zero-Dependency Browser Demo & Technical Writeup

- **Interactive Demo (offline HTML5 Canvas + pure JS, zero CDN):** [https://tpglexos.github.io/geo60-discrete-benchmark/](https://tpglexos.github.io/geo60-discrete-benchmark/) ([index.html](index.html), byte-for-byte mirror of [demo.html](demo.html)).
- **Engineering Writeup (`r/simd` / Systems Deep Dive):** [WRITEUP.md](WRITEUP.md) — covers the journey from 60 FPS terminal Braille grids to `Z_240` integer arithmetic and branchless AVX2 kernels.

---

## 1-Command Reproduction

```bash
# 1. Full live Python benchmark suite (Tests 1–5: 36 archetypes + 24 held-out shapes, cluster bootstrap 95% CIs)
pip install -r requirements.txt
python3 run_reproducible_bench.py

# 2. Standalone C/AVX2 DRAM bandwidth benchmark (Z_240 u8 vs. int8 dot vs. float32 dot)
gcc -O3 -march=native -mavx2 avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm
/tmp/avx2_bandwidth_bench

# 3. Isolated anti-leak & visual test suite
python3 -m unittest test_public_showcase.py test_visual_demo.py -v
```

---

## Black-Box Evaluation Architecture

```text
  [ Base Catalog (36 archetypes, 1,460Q) + Unseen Held-Out Set (24 shapes, 120Q) ]
                                    │
                  ┌─────────────────┴───────────────────┐
                  ▼                                     ▼
   [ Opaque Geo60 v2 Sigs (1024 B u8) ]    [ 7 Live Public CPU Baselines ]
   data/geo60_eval_signatures.npz           • Fourier Multi-Contour + Holes (512 B f32)
   data/geo60_heldout_signatures.npz        • Fourier 2D Contour (256 B f32)
                  │                         • PCA-32×32 (4096 B f32)
                  ▼                         • Dense 32×32 int8 (1024 B) & f32 (4096 B)
   Public Z_240 Circular L1 Distance        • ORB + BFMatcher · Hu Moments (56 B)
   (computed LIVE · Cluster Bootstrap 95%)
```

The proprietary encoder remains outside this repository (see [NOTICE.md](NOTICE.md)). All public metrics — including Geo60 — are computed **live** from the `.npz` files with zero hardcoded tables in [run_reproducible_bench.py](run_reproducible_bench.py).

---

## Audited Live Results (v2 `.npz` · AMD Ryzen 7 5700X · 1 CPU Thread · Cluster Bootstrap 1,000 Resamples)

![Cache Wall](assets/cache_wall_n3_n6.svg)

![L1 LUT & AVX2 Speedup](assets/l1_lut_speedup.svg)

![Invariance Comparison](assets/invariance_comparison.svg)

### 1. Base Catalog (`36` archetypes · `360` queries/regime · 95% Cluster Block Bootstrap CIs)

| Regime (`Q = 360`) | Method | Bytes | Recall@1 | 95% CI (36-Cluster Bootstrap) | MRR | ROC-AUC | Cohen's $d$ |
|---|---|---:|---:|---|---:|---:|---:|
| **Scale Extreme** (`0.25x..4.0x`) | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | **1.0000** | `[1.0000, 1.0000]` | **1.0000** | **0.9999** | +2.09 |
| | **Geo60 v2 (`Z_240 u8`, live `.npz`)** | **1024 B** | **0.9361** | `[0.8528, 1.0000]` | **0.9654** | **0.9966** | **+3.14** |
| | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9194 | `[0.8306, 0.9861]` | 0.9583 | 0.9961 | +1.17 |
| | PCA-32×32 (`f32`) | 4096 B | 0.7611 | `[0.6806, 0.8362]` | 0.7964 | 0.9006 | +1.67 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9842 | +1.03 |
| **Arbitrary Rotation** | Fourier Multi-Contour + Holes (`f32`) | 512 B | **0.9444** | `[0.8611, 1.0000]` | **0.9722** | **0.9987** | +1.17 |
| | **Geo60 v2 (`Z_240 u8`, live `.npz`)** | **1024 B** | **0.9389** | `[0.8556, 1.0000]` | **0.9677** | **0.9971** | **+3.15** |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9868 | +1.04 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6667 | `[0.5528, 0.7750]` | 0.7215 | 0.8814 | +1.54 |
| | ORB + BFMatcher | 2927 B | 0.4278 | `[0.2944, 0.5639]` | 0.5844 | 0.8893 | +2.42 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2472 | `[0.1667, 0.3445]` | 0.3525 | 0.6799 | +0.67 |
| | Hu Moments (`f64`) | 56 B | 0.2278 | `[0.1277, 0.3334]` | 0.3075 | 0.6151 | +2.25 |
| **Hard Negatives** (global) | **Geo60 v2 (`Z_240 u8`, live `.npz`)** | **1024 B** | **0.8750** | `[0.6772, 1.0000]` | **0.9375** | **1.0000** | **+5.66** |
| | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.8694 | `[0.6688, 1.0000]` | 0.9338 | **1.0000** | +2.68 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6972 | `[0.5123, 0.8321]` | 0.7393 | 0.7888 | +0.90 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.5306 | `[0.3800, 0.6846]` | 0.6104 | 0.7607 | +0.80 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.4583 | `[0.2500, 0.7500]` | 0.6146 | 0.6973 | +1.24 |
| **Test 4: Off-Grid Stress** | Fourier Multi-Contour + Holes (`f32`) | 512 B | **0.9444** | `[0.8611, 1.0000]` | **0.9722** | **0.9985** | +1.17 |
| (`17°/23°/72°`, scale, shift, alias) | **Geo60 v2 (`Z_240 u8`, live `.npz`)** | **1024 B** | **0.9389** | `[0.8556, 1.0000]` | **0.9677** | **0.9972** | **+3.15** |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9857 | +1.04 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6778 | `[0.5667, 0.7862]` | 0.7302 | 0.8778 | +1.52 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2361 | `[0.1500, 0.3389]` | 0.3337 | 0.6792 | +0.68 |

- **Hard-Negative Sub-Regimes:**
  - `star_vs_polygon` (`Q=180`): exact tie at **`0.9167 [0.7500, 1.0000]`** (`AUC 1.0000`) across **Geo60 v2 (`d = +6.13`)**, `Fourier Multi-Contour` (`d = +4.74`), and `Fourier 2D` (`d = +3.72`).
  - `hole_topology` (`Q=180`): **Geo60 v2 reaches `0.8333 [0.5000, 1.0000]` (`AUC 1.0000`, `d = +5.30`)** vs. `Fourier Multi-Contour (512 B)` **`0.8222 [0.5000, 1.0000]` (`AUC 1.0000`, `d = +4.59`)**, while single-contour `Fourier 2D` collapses to `0.0000`.

### 2. Test 5 — Out-of-Sample Held-Out Set (`held_out_organic`, `seed=1337`, `24` unseen shapes, `Q = 120`)

| Method (`held_out_organic`, `Q = 120`) | Bytes | Recall@1 | 95% CI (24-Cluster Bootstrap) | MRR | ROC-AUC | Cohen's $d$ |
|---|---:|---:|---|---:|---:|---:|
| **Geo60 v2 (`Z_240 u8`, live held-out `.npz`)** | **1024 B** | **1.0000** | **`[1.0000, 1.0000]`** | **1.0000** | **1.0000** | **+3.00** |
| PCA-32×32 (`f32`, 4× RAM) | 4096 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 1.0000 | +3.34 |
| Fourier 2D Contour (`f32`) | 256 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 0.9997 | +1.40 |
| Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9833 | `[0.9583, 1.0000]` | 0.9917 | 0.9924 | +1.06 |
| Hu Moments (`f64`) | 56 B | 0.9667 | `[0.9083, 1.0000]` | 0.9723 | 0.9891 | +7.14 |
| ORB + BFMatcher | 5825 B | 0.5583 | `[0.4167, 0.6917]` | 0.7104 | 0.9435 | +1.95 |
| Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.1333 | `[0.0667, 0.1917]` | 0.2590 | 0.6051 | +0.36 |

### 3. Fair C/AVX2 DRAM Bandwidth Comparison (`avx2_bandwidth_bench.c`, `N = 50,000 × 1024`)

Self-contained public benchmark compiled with `gcc -O3 -march=native -mavx2` (1 CPU thread, Ryzen 7 5700X, verified `err = 0`):

| AVX2 Kernel (`N = 50,000 × 1024`) | Footprint | p50 (ms) | ns / comp | p95 / p99 (ms) | Mops/s | QPS | DRAM Bandwidth |
|---|---:|---:|---:|---|---:|---:|---:|
| **AVX2 `int8` dot product** (`maddubs` + `madd`) | **48.828 MiB** | **1.895** | **37.9 ns** | `2.246 / 2.323` | **27,019.6** | **527.7** | **25.16 GiB/s (27.02 GB/s)** |
| **AVX2 $\mathbb{Z}_{240}$ circular L1** (`subs`+`min`+`sad`) | **48.828 MiB** | **2.546** | **50.9 ns** | `2.967 / 3.063` | **20,108.2** | **392.7** | **18.73 GiB/s (20.11 GB/s)** |
| **AVX2 $\mathbb{Z}_{240}$ fused top-1** (no `out[]` store) | **48.828 MiB** | **1.917** | **38.4 ns** | — | — | **521.6** | **~24.9 GiB/s** |
| **AVX2 `float32` dot product** (`fmadd_ps`, 4× RAM) | 195.312 MiB | 6.799 | 136.0 ns | `7.454 / 7.494` | 7,530.1 | 147.1 | 28.05 GiB/s (30.12 GB/s) |

> **Architectural takeaway:** The **2.67×–3.55× speedup over `float32` (`6.799 ms`)** comes from **streaming 4× fewer bytes from DRAM/L3** (`48.828 MiB` vs. `195.312 MiB`), matching `AVX2 int8` dot-product bandwidth while retaining `93.9%–100.0%` rotational invariance (vs. `13.3%–24.7%` for Dense `int8`).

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

- **Format & Determinism:** `1024` `uint8` bytes in `[0, 239]`, deterministic across `x86_64`, `ARM64`, and browser JS/WASM with zero random seed.
- **Zero-`DIV` Exact Metric:** circular L1 distance $\sum_{j=0}^{1023} \min(|a_j - b_j|,\; 240 - |a_j - b_j|)$ with bit-exact parity (`err = 0`) across C/AVX2, Python, and JS.
- **Measured Failure Modes:**
  1. **Morphological hole closure (`Test 4`):** `R@1 = 1.00` at `k = 9 px` and `25 px` (`0/5` collapsed), dropping to **`0.60` at `k = 45 px` and `75 px`** (`2/5` sealed holes collapse into their solid twin).
  2. **Spectral trade-off (`Fourier Multi-Contour 512 B`):** if your pipeline allows `float32`, hierarchical contour extraction (`RETR_CCOMP`), and FFTs, `Fourier Multi-Contour` uses half the byte size (`512 B`) and edges ahead by `0.55 pp` on clean synthetic rotations (`0.9444` vs. `0.9389`), whereas Geo60 v2 wins on extreme scale (`0.9361` vs. `0.9194`), hard negatives (`0.8750` vs. `0.8694`), hole topology (`0.8333` vs. `0.8222`), and unseen organic shapes (`1.0000` vs. `0.9833`) with a pure `uint8` hot path.
  3. **Severe partial occlusion (`>25–30%`), extreme downsampling (`< 16×16` px), and perspective warp** degrade 2D similarity invariance.
  4. **Off-grid quantization bound (`±0.75°`):** not intended for sub-degree metrology.
