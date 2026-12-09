# Geo60 v3.1.0 — Deterministic Dual-Plane `Z_240` Geometric Matching (Audited CPU & MPEG-7 Benchmark)

[![DOI](https://zenodo.org/badge/github/1485864885.svg)](https://doi.org/10.5281/zenodo.24899324)

**Author:** Tomás Perez Gorojovsky  
**Release:** `v3.1.0` (Tier 2 External MPEG-7 CE-Shape-1 Part B `N=1,400` · Progressive Occlusion Curve `0%→40%` · Apples-to-Apples Tiered `K=16` & DRAM `N=200k` · Paired Cluster Bootstrap)  
**License:** [MIT](LICENSE) (public verification suite, baselines, C/AVX2 & ARM NEON benchmark, SVG charts, and offline HTML5 demo) · **Proprietary encoder:** see [NOTICE.md](NOTICE.md)  
**Requirements:** Python 3.10+ · `numpy` · `opencv-python-headless` · GCC/Clang (optional, for `avx2_bandwidth_bench.c`) · **CPU-Only (Zero GPU)**

---

## Scope of Verification & What Problem This Solves

> **Black-box verification scope:** This public repository audits the **discrete $\mathbb{Z}_{240}$ circular L1 metric**, the **Dual-Plane Balanced LOD (`512 B + 512 B`) funnel**, and **bit-exact (`err = 0`) SIMD/JS parity** live over pre-encoded opaque `.npz` descriptors. The proprietary shape encoder remains outside this repository (see [NOTICE.md](NOTICE.md)).

When doing **rotation- and scale-invariant 2D geometric search on CPU-only hardware**, standard approaches expose clear engineering trade-offs:
- **`float32` embeddings (`4 KB/shape`)** stream **4× more memory** from L3/DRAM (`195.3 MiB` at `N = 50,000`; `781.3 MiB` at `N = 200,000`).
- **Dense unaligned `int8`/`f32` grids** score **`1.0000`** on pure scale (`scale_extreme`) because they preserve exact orientation, but collapse to **`0.1333–0.2472`** under arbitrary rotation.
- **Single-contour 2D Fourier descriptors (`256 B f32`)** are blind to internal perforations (`0.0000` on `hole_topology`).
- **Stabilized Hu Moments (`56 B f64`)** are compact and strong on clean binary masks (`0.9250–1.0000`), but require `float64` moments/logs and collapse to **`0.0833` (`3/36`)** under `20%` border occlusion.

**Geo60 (`v3.0.1`)** packs each shape into an opaque, deterministic **1 KB (`1024 B uint8`)** signature in **$\mathbb{Z}_{240}$** (`[0..239]`, `1.5°` per bin, `240 = lcm(12, 16, 30, 60)`), split into two cache-aligned **Dual-Plane Balanced LOD** halves:
- **Plane 0 (`512 B`, bytes `0..511`):** Coarse macro-structure for Stage-1 filtering.
- **Plane 1 (`512 B`, bytes `512..1023`):** Base-240 differential residual evaluated only on Top-$K$ (`K = 16`, `8 KiB`) candidates via exact additive refinement ($D_{\text{total}} = D_0 + D_1$).

Matched via **branchless circular L1 distance with zero `float32`/`float64` and zero integer division (`DIV`)**:
- **Hardware trade-offs (explicitly separated):**
  - **Desktop / Server x86 (AVX2):** Performance gains come from **memory footprint and bandwidth**, not magic instructions. At equal **Tiered `K=16`** architecture, `Z_240` (`512+512 B`) runs within `8%–13%` of `AVX2 int8` dot product (`0.87×` at `N = 50,000` L3-resident: `1.063 ms / 941 QPS` vs. `0.927 ms / 1,078 QPS`; `0.92×` at `N = 200,000` DRAM-bound: `5.414 ms` vs. `5.002 ms`) and **`2.99×–3.24×` faster than `AVX2 float32` Tiered `K=16`** (`3.446 ms` at `50k`; `16.162 ms` at `200k`) by streaming **4× fewer bytes**.
  - **Embedded / IoT / Microcontrollers (Cortex-M, RISC-V, Cortex-A NEON, WASM):** The value is **not** a 32 MiB L3 cache — it is **minimal SRAM/Flash footprint**, **pure integer `uint8` arithmetic with zero FPU / zero `DIV`**, and **bit-exact (`err = 0`) cross-platform determinism** across `x86_64`, `ARM64`, and browser JS.

---

## Live Zero-Dependency Browser Demo & Technical Writeup

- **Interactive Demo (offline HTML5 Canvas + pure JS, zero CDN, Live Dual-Plane `512 B + 512 B` Inspector):** [https://tpglexos.github.io/geo60-discrete-benchmark/](https://tpglexos.github.io/geo60-discrete-benchmark/) ([index.html](index.html), byte-for-byte mirror of [demo.html](demo.html)).
- **Engineering Writeup (`r/simd` / Systems Deep Dive):** [WRITEUP.md](WRITEUP.md) — covers the journey from 60 FPS terminal Braille grids to `Z_240` integer arithmetic, Dual-Plane Balanced LOD, and branchless AVX2/NEON kernels.

---

## 1-Command Reproduction

```bash
# 1. Full live Python benchmark suite (Tests 1–6: paired cluster bootstrap, failure analysis, Recall@1/2/4/8/16)
pip install -r requirements.txt
python3 run_reproducible_bench.py

# 2. Standalone C/AVX2 & ARM NEON apples-to-apples benchmark (Flat + Tiered K=16 at N=50k L3 & N=200k DRAM)
gcc -O3 -march=native -mavx2 -Wall -Wextra avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm
/tmp/avx2_bandwidth_bench

# 3. Tier 2 MPEG-7 CE-Shape-1 Part B benchmark (download official GIFs from Temple University)
#    https://dabi.temple.edu/external/shape/MPEG7/MPEG7dataset.zip
python3 benchmark_mpeg7.py --mpeg7-dir /path/to/MPEG7/original

# 4. Isolated anti-leak & visual demo test suite
python3 -m unittest test_public_showcase.py test_visual_demo.py -v
```

---

## Audited Live Accuracy (`v3.0.1` · Paired Cluster Bootstrap 95% CIs · 1,000 Resamples)

![Cache Wall](assets/cache_wall_n3_n6.svg)

![L1 LUT & AVX2 Speedup](assets/l1_lut_speedup.svg)

![Invariance Comparison](assets/invariance_comparison.svg)

### 1. Base Catalog (`36` archetypes · `360` queries/regime)

> **Methodological Notes on Baselines:**
> - **Stabilized Hu Moments (`56 B f64`):** Clamps near-zero moments (`|h_i| < 1e-10 → 0.0`) before applying $-\operatorname{sign}(h_i)\log_{10}|h_i|$, preventing `±30` sign-flip artifacts on $C_n$-symmetric shapes. On clean `256×256` masks it is a strong baseline (`0.9250–1.0000`), though it requires `float64` and collapses to **`0.0833` (`3/36`)** under `20%` border occlusion.
> - **Dense 32×32 (`int8` / `f32`):** Scores **`1.0000`** on `scale_extreme` because queries are unrotated (`0°`), but drops to `0.1333–0.2472` whenever shapes rotate (`rot_arbitrary`, `off_grid_stress`, `held_out_organic` which rotates by `19°..283°`; at `0°` on `held_out_organic`, Dense scores `1.0000`).

| Regime (`Q = 360`) | Method | Bytes | Recall@1 | 95% CI (Cluster Boot) | Paired $\Delta$ vs. Geo60 (95% CI) | MRR | AUC | $d$ |
|---|---|---:|---:|---|---|---:|---:|---:|
| **Scale Extreme** | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | **1.0000** | `[1.0000, 1.0000]` | `-0.0556 [-0.1389, +0.0000]` (TIE) | 1.0000 | 0.9999 | +2.09 |
| (`0.25x..4.0x`, `0°`) | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.9444** | `[0.8611, 1.0000]` | *reference* | **0.9722** | **0.9973** | **+3.04** |
| | Hu Moments (stabilized `f64`) | 56 B | 0.9250 | `[0.8778, 0.9667]` | `+0.0194 [-0.0444, +0.0694]` (TIE) | 0.9503 | 0.9637 | +1.60 |
| | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9194 | `[0.8306, 0.9861]` | `+0.0250 [+0.0000, +0.0612]` (TIE) | 0.9583 | 0.9961 | +1.17 |
| | PCA-32×32 (`f32`) | 4096 B | 0.7611 | `[0.6806, 0.8362]` | **`+0.1833 [+0.0833, +0.2861]` (SIG)** | 0.7964 | 0.9006 | +1.67 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | **`+0.1944 [+0.0556, +0.3611]` (SIG)** | 0.8264 | 0.9842 | +1.03 |
| **Arbitrary Rotation** | Hu Moments (stabilized `f64`) | 56 B | **0.9833** | `[0.9556, 1.0000]` | `-0.0389 [-0.1000, +0.0000]` (TIE) | 0.9917 | 0.9972 | +1.64 |
| | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.9444** | `[0.8611, 1.0000]` | *reference* | **0.9722** | **0.9978** | **+3.03** |
| | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9444 | `[0.8611, 1.0000]` | `+0.0000 [+0.0000, +0.0000]` (TIE) | 0.9722 | 0.9987 | +1.17 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | **`+0.1944 [+0.0556, +0.3611]` (SIG)** | 0.8264 | 0.9868 | +1.04 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6667 | `[0.5528, 0.7750]` | **`+0.2778 [+0.1694, +0.3944]` (SIG)** | 0.7215 | 0.8814 | +1.54 |
| | ORB + BFMatcher | 2927 B | 0.4278 | `[0.2944, 0.5639]` | **`+0.5167 [+0.3806, +0.6528]` (SIG)** | 0.5844 | 0.8893 | +2.42 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2472 | `[0.1667, 0.3445]` | **`+0.6972 [+0.5722, +0.8001]` (SIG)** | 0.3525 | 0.6799 | +0.67 |
| **Hard Negatives** | Hu Moments (stabilized `f64`) | 56 B | **0.9306** | `[0.8197, 1.0000]` | `-0.0556 [-0.1494, +0.0000]` (TIE) | 0.9653 | 1.0000 | +1.34 |
| (stars + holes) | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.8750** | `[0.6772, 1.0000]` | *reference* | **0.9375** | **1.0000** | **+6.12** |
| | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.8694 | `[0.6688, 1.0000]` | `+0.0056 [+0.0000, +0.0174]` (TIE) | 0.9338 | 1.0000 | +2.68 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6972 | `[0.5123, 0.8321]` | **`+0.1778 [+0.0393, +0.3509]` (SIG)** | 0.7393 | 0.7888 | +0.90 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.5306 | `[0.3800, 0.6846]` | **`+0.3444 [+0.1586, +0.5398]` (SIG)** | 0.6104 | 0.7607 | +0.80 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.4583 | `[0.2500, 0.7500]` | **`+0.4167 [+0.0951, +0.6667]` (SIG)** | 0.6146 | 0.6973 | +1.24 |
| **Test 4: Off-Grid** | Hu Moments (stabilized `f64`) | 56 B | **0.9722** | `[0.9222, 1.0000]` | `-0.0278 [-0.0750, +0.0000]` (TIE) | 0.9861 | 0.9970 | +1.64 |
| (`17°/23°/72°`, | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.9444** | `[0.8611, 1.0000]` | *reference* | **0.9722** | **0.9978** | **+3.02** |
| scale, shift, alias) | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9444 | `[0.8611, 1.0000]` | `+0.0000 [+0.0000, +0.0000]` (TIE) | 0.9722 | 0.9985 | +1.17 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | **`+0.1944 [+0.0556, +0.3611]` (SIG)** | 0.8264 | 0.9857 | +1.04 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6778 | `[0.5667, 0.7862]` | **`+0.2667 [+0.1639, +0.3750]` (SIG)** | 0.7302 | 0.8778 | +1.52 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2361 | `[0.1500, 0.3389]` | **`+0.7083 [+0.5833, +0.8111]` (SIG)** | 0.3337 | 0.6792 | +0.68 |

**Statistical interpretation:** Across all 5 regimes, Geo60 v3 is **statistically comparable** (overlapping 95% CIs / paired $\Delta$ CI crossing `0`) to both `Fourier Multi-Contour + Holes (512 B f32)` and stabilized `Hu Moments (56 B f64)`, while delivering **statistically significant gains** (`SIG`, paired 95% CI strictly above `0`) over `Fourier 2D Contour`, `PCA-32×32`, `ORB + BFMatcher`, and rotated `Dense 32×32`.

### 2. Per-Archetype Failure Analysis (`0.9444 = 34/36` Ceiling)

| Regime | Failing Archetypes | False Negatives | Confused With | Observable Geometric Cause |
|---|---|---:|---|---|
| `scale_extreme` | `sq_solid`, `diamond_sq` | `10/10` each (`20/360`) | `diamond_sq` ↔ `sq_solid` | **Exact rotational equivalence:** `diamond_sq` is a regular 4-gon (a square rotated `45°`). Any strictly rotation-invariant descriptor (both Geo60 and `Fourier Multi-Contour`) treats them as the same shape; `34/36 = 0.9444` is the theoretical ceiling on this 36-class labeling. |
| `rot_arbitrary` | `sq_solid`, `diamond_sq` | `10/10` each (`20/360`) | `diamond_sq` ↔ `sq_solid` | Same exact rotational equivalence (`0` misses across the remaining 34 archetypes). |
| `off_grid_stress` | `sq_solid`, `diamond_sq` | `10/10` each (`20/360`) | `diamond_sq` ↔ `sq_solid` | Same exact rotational equivalence (`0` misses across the remaining 34 archetypes). |
| `hard_negatives` | `sq_solid`, `diamond_sq` | `30/30` + `15/15` (`45/360`) | `diamond_sq` ↔ `sq_solid` | Same exact rotational equivalence (`0` misses on stars vs. polygons or hole counts). |

*(Stabilized Hu Moments separates `sq_solid` from `diamond_sq` at `0.9722–0.9833` only because axis-aligned vs. `45°`-rasterized edges differ slightly in discrete pixel area/moments at `256×256`.)*

### 3. Test 5 — Out-of-Sample Held-Out Set (`held_out_organic`, `seed=1337`, `24` unseen shapes, `Q = 120`)

All 120 held-out queries apply arbitrary rotations (`19°, 57°, 113°, 197°, 283°`), scale (`0.65x..1.35x`), and translation (`±8 px`).

| Method (`held_out_organic`, `Q = 120`) | Bytes | Recall@1 | 95% CI (24-Cluster Boot) | Paired $\Delta$ vs. Geo60 (95% CI) | MRR | AUC | $d$ |
|---|---:|---:|---|---|---:|---:|---:|
| **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **1.0000** | `[1.0000, 1.0000]` | *reference* | **1.0000** | **1.0000** | +2.23 |
| Hu Moments (stabilized `f64`) | 56 B | 1.0000 | `[1.0000, 1.0000]` | `+0.0000 [+0.0000, +0.0000]` (TIE) | 1.0000 | 0.9999 | +1.92 |
| PCA-32×32 (`f32`, 4× RAM) | 4096 B | 1.0000 | `[1.0000, 1.0000]` | `+0.0000 [+0.0000, +0.0000]` (TIE) | 1.0000 | 1.0000 | +3.34 |
| Fourier 2D Contour (`f32`) | 256 B | 1.0000 | `[1.0000, 1.0000]` | `+0.0000 [+0.0000, +0.0000]` (TIE) | 1.0000 | 0.9997 | +1.40 |
| Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9833 | `[0.9583, 1.0000]` | `+0.0167 [+0.0000, +0.0417]` (TIE) | 0.9917 | 0.9924 | +1.06 |
| ORB + BFMatcher | 5825 B | 0.5583 | `[0.4167, 0.6917]` | **`+0.4417 [+0.3083, +0.5833]` (SIG)** | 0.7104 | 0.9435 | +1.95 |
| Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.1333 | `[0.0667, 0.1917]` | **`+0.8667 [+0.8083, +0.9333]` (SIG)** | 0.2590 | 0.6051 | +0.36 |

### 4. Test 6 — Dual-Plane Balanced LOD Funnel Audit (`Plane 0` `Recall@1/2/4/8/16`)

> **Important methodological caveat:** On `36` base archetypes (or `24` held-out shapes), `K = 16` covers `44.4%` (`66.7%`) of the catalog and is strictly a **funnel sanity check**, not a recall guarantee at `N = 50,000` distinct classes. Reporting `Recall@1/2/4/8/16` exposes actual coarse-ranking sharpness (`Plane 0` already hits **`1.0000` at `Recall@2`** across all 5 regimes).

| Regime | Catalog $N$ | Queries | P0 `R@1` | P0 `R@2` | P0 `R@4` | P0 `R@8` | P0 `R@16` | Tiered `K=16` `R@1` | Flat `1024 B` `R@1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scale_extreme` | 36 | 360 | 0.9722 | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.9722 | 0.9722 |
| `rot_arbitrary` | 36 | 360 | 0.9722 | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.9722 | 0.9722 |
| `hard_negatives` | 36 | 360 | 0.9583 | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.9583 | 0.9583 |
| `off_grid_stress` | 36 | 360 | 0.9722 | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.9722 | 0.9722 |
| `held_out_organic` | 24 | 120 | **1.0000** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

---

## Tier 2: External Standard Dataset (MPEG-7 CE-Shape-1 Part B, `N = 1,400`) & Occlusion Curve

To validate **Geo60 v3** outside the 36 synthetic archetypes, [`benchmark_mpeg7.py`](benchmark_mpeg7.py) evaluates pre-encoded opaque `1024 B uint8` descriptors ([`data/mpeg7_geo60_v3.npz`](data/mpeg7_geo60_v3.npz)) against live CPU baselines on all **`1,400` real silhouettes** (`70` classes × `20` instances) from the official **MPEG-7 CE-Shape-1 Part B** dataset ([Temple University download](https://dabi.temple.edu/external/shape/MPEG7/MPEG7dataset.zip); raw GIFs are not bundled in this repo to respect dataset licensing and keep the repository lightweight).

![MPEG-7 CE-Shape-1 Part B Benchmark](assets/mpeg7_benchmark.svg)

### 1. MPEG-7 Retrieval Results (`N = 1,400` · 70-Class Cluster Bootstrap 95% CIs)

*(Standard MPEG-7 protocol: **Bullseye `Recall@40`** includes self out of 20 class members; **`Top-1 LOO`** excludes self.)*

| Method | Bytes | Bullseye `R@40` (95% CI) | Paired $\Delta$ (`Geo60 − Base`) | `Top-1 LOO` (95% CI) | Paired $\Delta$ (`Geo60 − Base`) |
|---|---:|---|---|---|---|
| `Fourier 2D Contour` (`f32`) | 256 B | **0.7136** `[0.6635, 0.7655]` | `-0.0534 [-0.0942, -0.0156]` (`SIG`) | **0.9350** `[0.9064, 0.9614]` | `-0.0236 [-0.0443, -0.0021]` (`SIG`) |
| **`Geo60 v3 Flat` (`Z_240 u8`)** | **1024 B** | **0.6602** `[0.6031, 0.7179]` | *reference* | **0.9114** `[0.8771, 0.9407]` | *reference* |
| `Fourier Multi-Contour + Holes` (`f32`) | 512 B | 0.6176 `[0.5521, 0.6883]` | **`+0.0426 [+0.0059, +0.0787]` (`SIG`)** | 0.8693 `[0.8321, 0.9050]` | **`+0.0421 [+0.0150, +0.0714]` (`SIG`)** |
| `PCA-32×32` (`f32`) | 4096 B | 0.5480 `[0.4858, 0.6167]` | **`+0.1122 [+0.0742, +0.1522]` (`SIG`)** | 0.8893 `[0.8486, 0.9243]` | `+0.0221 [-0.0064, +0.0507]` (`TIE`) |
| `Hu Moments` (stabilized `f64`) | 56 B | 0.3887 `[0.3431, 0.4343]` | **`+0.2715 [+0.2215, +0.3181]` (`SIG`)** | 0.5536 `[0.4793, 0.6193]` | **`+0.3579 [+0.2979, +0.4229]` (`SIG`)** |

> **Honest Trade-Off Note:**
> - **Capacity collapse of `Hu Moments`:** While stabilized `Hu Moments` scores `0.9250–1.0000` on clean synthetic polygons, on real articulated MPEG-7 silhouettes it drops sharply to **`0.3887` Bullseye / `0.5536` Top-1 LOO** (`-27.2 pp` / `-35.8 pp` behind Geo60, `SIG`).
> - **`Fourier 2D Contour` vs. `Geo60 v3`:** `Fourier 2D Contour (256 B f32)` leads MPEG-7 (`+5.34 pp` Bullseye, `+2.36 pp` Top-1 LOO) because MPEG-7 consists almost entirely of solid outer silhouettes without internal perforations — the exact regime where single-contour FFT shines, whereas it scores **`0.0000` on `hole_topology`**. Geo60 v3 significantly outperforms `Fourier Multi-Contour + Holes`, `PCA-32×32`, and `Hu Moments` on MPEG-7 while retaining a pure `uint8` branchless integer hot path.

### 2. Dual-Plane Funnel Selectivity at Real Scale (`N = 1,400`)

| Funnel `K` | % of `N=1,400` | `Plane 0` Flat-NN `Recall@K` | `Plane 0` Class `Recall@K` | `Tiered` `Top-1 LOO` ($\Delta$ vs. Flat) | `Tiered` Bullseye ($\Delta$ vs. Flat) |
|---:|---:|---:|---:|---|---|
| **`K = 16`** | **`1.14%`** | **`0.9936`** | `0.5220` | **`0.9136` (`+0.0021`)** | `0.5220` *(cap@16)* |
| **`K = 40`** | **`2.86%`** | **`0.9993`** | `0.6670` | **`0.9114` (`+0.0000`)** | **`0.6670` (`+0.0068`)** |
| **`K = 64`** | **`4.57%`** | **`0.9993`** | `0.7257` | **`0.9114` (`+0.0000`)** | **`0.6650` (`+0.0048`)** |
| **`K = 128`** | **`9.14%`** | **`1.0000`** | `0.8050` | **`0.9114` (`+0.0000`)** | **`0.6612` (`+0.0010`)** |

At **`1.14%` selectivity (`K = 16` of `1,400`)**, `Plane 0 (512 B)` captures the exact Flat `1024 B` nearest neighbor **`99.36%`** of the time with **`0.0000` degradation** in `Top-1 LOO` (`0.9136` vs. `0.9114`).

### 3. Progressive Border Occlusion Curve (`0% → 40%` · `36` Archetypes × `4` Sides = `144` Queries/Level)

![Progressive Border Occlusion Curve](assets/occlusion_curve.svg)

| Border Occlusion | **`Geo60 v3` (`1 KB u8`)** | `Fourier MC` (`512 B f32`) | `Fourier 2D` (`256 B f32`) | `PCA-32×32` (`4 KB f32`) | `Hu Moments` stab (`56 B f64`) |
|---:|---:|---:|---:|---:|---:|
| **`0%`** | `0.9722` (`140/144`) | `0.9722` (`140/144`) | `0.8056` (`116/144`) | **`1.0000`** (`144/144`) | **`1.0000`** (`144/144`) |
| **`10%`** | `0.7708` (`111/144`) | **`0.9306`** (`134/144`) | `0.7708` (`111/144`) | `0.4792` (`69/144`) | `0.1875` (`27/144`) |
| **`20%`** | **`0.5694`** (`82/144`) | `0.5139` (`74/144`) | `0.3125` (`45/144`) | `0.1944` (`28/144`) | `0.0972` (`14/144`) |
| **`30%`** | **`0.2986`** (`43/144`) | `0.2083` (`30/144`) | `0.1528` (`22/144`) | `0.1389` (`20/144`) | `0.0833` (`12/144`) |
| **`40%`** | **`0.1458`** (`21/144`) | `0.0833` (`12/144`) | `0.0903` (`13/144`) | `0.0903` (`13/144`) | `0.0486` (`7/144`) |

`Fourier Multi-Contour` leads at mild `10%` occlusion (`0.9306`), while **`Geo60 v3` leads all baselines across `20%–40%` occlusion** (`0.5694` / `0.2986` / `0.1458`). Stabilized `Hu Moments` collapses immediately at `10%` occlusion (`0.1875`).

---

## Apples-to-Apples C/AVX2 Throughput Benchmark (`avx2_bandwidth_bench.c`)

Compiled with `gcc -O3 -march=native -mavx2 -Wall -Wextra` (1 CPU thread, AMD Ryzen 7 5700X with 32 MiB L3, verified `err = 0` on `Z_240` and `int8`, `max_abs_err <= 3.4e-6` on `float32`). Both **Flat (`D = 1024`)** and **Tiered `K=16` (`D = 512 + 512`)** are implemented for all three data types at **L3-resident (`N = 50,000`)** and **DRAM-bound (`N = 200,000`)** scales:

### A. `N = 50,000` (Plane 0 `Z_240`/`int8` = `24.4 MiB`, fits inside 32 MiB L3)

| Mode & Kernel (`N = 50,000`, 1 thread) | Active Footprint | p50 (ms) | ns / cmp | p95 (ms) | QPS | Effective BW |
|---|---:|---:|---:|---:|---:|---:|
| `Flat`   **`Z_240` L1 (`1024 B u8`)** | 48.828 MiB | 2.221 | 44.4 ns | 2.806 | 450.2 | 21.47 GiB/s (23.05 GB/s) |
| `Flat`   **`int8` dot (`1024 B i8`)** | 48.828 MiB | 2.159 | 43.2 ns | 2.693 | 463.1 | 22.08 GiB/s (23.71 GB/s) |
| `Flat`   **`float32` dot (`4096 B f32`)** | 195.312 MiB | 7.529 | 150.6 ns | 8.387 | 132.8 | 25.33 GiB/s (27.20 GB/s) |
| `Tiered K=16` **`Z_240` L1 (`512+512 B u8`)** | **24.422 MiB** | **1.063** | **21.3 ns** | **1.498** | **941.1** | **22.44 GiB/s (24.10 GB/s)** |
| `Tiered K=16` **`int8` dot (`512+512 B i8`)** | **24.422 MiB** | **0.927** | **18.5 ns** | **1.215** | **1,078.3** | **25.72 GiB/s (27.61 GB/s)** |
| `Tiered K=16` **`float32` dot (`2048+2048 B f32`)** | 97.688 MiB | 3.446 | 68.9 ns | 4.381 | 290.2 | 27.68 GiB/s (29.72 GB/s) |

- **Architectural gain (`Flat → Tiered K=16`):** `Z_240 = 2.09×` | `int8 = 2.33×` | `float32 = 2.18×`.
- **Representation ratio at equal `Tiered K=16`:** `Z_240 vs. int8 = 0.87×` | `Z_240 vs. float32 = 3.24×`.

### B. `N = 200,000` (Plane 0 `Z_240`/`int8` = `97.7 MiB > 32 MiB L3`, strictly DRAM-bound)

| Mode & Kernel (`N = 200,000`, 1 thread) | Active Footprint | p50 (ms) | ns / cmp | p95 (ms) | QPS | Effective BW |
|---|---:|---:|---:|---:|---:|---:|
| `Flat`   **`Z_240` L1 (`1024 B u8`)** | 195.312 MiB | 10.187 | 50.9 ns | 10.591 | 98.2 | 18.72 GiB/s (20.10 GB/s) |
| `Flat`   **`int8` dot (`1024 B i8`)** | 195.312 MiB | 10.057 | 50.3 ns | 10.637 | 99.4 | 18.96 GiB/s (20.36 GB/s) |
| `Flat`   **`float32` dot (`4096 B f32`)** | 781.250 MiB | 30.682 | 153.4 ns | 33.174 | 32.6 | 24.87 GiB/s (26.70 GB/s) |
| `Tiered K=16` **`Z_240` L1 (`512+512 B u8`)** | **97.664 MiB** | **5.414** | **27.1 ns** | **6.211** | **184.7** | **17.62 GiB/s (18.92 GB/s)** |
| `Tiered K=16` **`int8` dot (`512+512 B i8`)** | **97.664 MiB** | **5.002** | **25.0 ns** | **5.950** | **199.9** | **19.07 GiB/s (20.47 GB/s)** |
| `Tiered K=16` **`float32` dot (`2048+2048 B f32`)** | 390.656 MiB | 16.162 | 80.8 ns | 20.153 | 61.9 | 23.61 GiB/s (25.35 GB/s) |

- **Architectural gain (`Flat → Tiered K=16`):** `Z_240 = 1.88×` | `int8 = 2.01×` | `float32 = 1.90×`.
- **Representation ratio at equal `Tiered K=16`:** `Z_240 vs. int8 = 0.92×` | `Z_240 vs. float32 = 2.99×` — confirming the **~3× advantage over `float32`** persists even completely outside L3 cache.

---

## Signature Contract & Known Failure Modes

> *Full tables and `SHA-256` digests are published in [VERIFIED_GEO60_AUDIT.md](VERIFIED_GEO60_AUDIT.md).*

- **Format & Determinism:** `1024` `uint8` bytes in `[0, 239]` partitioned into two `512 B` cache-aligned planes (`Plane 0` + `Plane 1`), deterministic across `x86_64`, `ARM64`, and browser JS/WASM with zero random seed.
- **Zero-`DIV` Exact Metric:** circular L1 distance $D_0 + D_1 = \sum_{j=0}^{511} d_{\mathbb{Z}_{240}}(a_j, b_j) + \sum_{j=512}^{1023} d_{\mathbb{Z}_{240}}(a_j, b_j)$ with bit-exact parity (`err = 0`) across C/AVX2, ARM NEON, Python, and JS.
- **Measured Failure Modes & Trade-Offs:**
  1. **Morphological hole closure (`Test 4`):** `R@1 = 1.00` at `k = 9 px` and `25 px` (`0/5` collapsed), dropping to **`0.60` at `k = 45 px` and `75 px`** (`2/5` sealed holes collapse into their solid twin).
  2. **Clean-mask vs. integer-only trade-offs:** On clean `256×256` binary masks, stabilized `Hu Moments (56 B f64)` and `Fourier Multi-Contour (512 B f32)` achieve statistically comparable Recall@1 (overlapping 95% CIs); `Hu Moments` requires `float64` and collapses to `0.0833` under `20%` border occlusion, while `Fourier Multi-Contour` requires `float32`, `RETR_CCOMP`, and FFTs. Geo60 trades `1 KB` storage for a **pure `uint8` branchless integer hot path (`0` floats, `0` DIVs, `0` FFTs)** with bit-exact SIMD/NEON/JS parity.
  3. **Severe partial occlusion (`>25–30%`), extreme downsampling (`< 16×16` px), and perspective warp** degrade 2D similarity invariance.
  4. **Off-grid quantization bound (`±0.75°`):** not intended for sub-degree metrology.
