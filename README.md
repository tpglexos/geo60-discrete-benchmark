# Geo60 v3.2.0 — Deterministic Dual-Plane `Z_240` Geometric Matching (Pareto Frontier, MPEG-7 & `N=50k` Funnel)

[![DOI](https://zenodo.org/badge/github/1485864885.svg)](https://doi.org/10.5281/zenodo.24899324)

**Author:** Tomás Perez Gorojovsky  
**Release:** `v3.2.0` (Pareto Frontier with `Fourier 2D int8 (64 B)` · Real `N=50,000` Distractor Funnel · MPEG-7 CE-Shape-1 `N=1,400` · Paired-CI Occlusion Curve)  
**License:** [MIT](LICENSE) (public verification suite, baselines, C/AVX2 & ARM NEON benchmark, SVG charts, and offline HTML5 demo) · **Proprietary encoder:** see [NOTICE.md](NOTICE.md)  
**Requirements:** Python 3.10+ · `numpy` · `opencv-python-headless` · GCC/Clang (optional, for `avx2_bandwidth_bench.c`) · **CPU-Only (Zero GPU)**

---

## Scope of Verification & Pareto Frontier Overview

> **Black-box verification scope:** This public repository audits the **discrete $\mathbb{Z}_{240}$ circular L1 metric**, the **Dual-Plane Balanced LOD (`512 B + 512 B`) funnel**, and **bit-exact (`err = 0`) SIMD/JS parity** live over pre-encoded opaque `.npz` descriptors. The proprietary shape encoder remains outside this repository (see [NOTICE.md](NOTICE.md)).

When doing **rotation- and scale-invariant 2D geometric search on CPU-only hardware**, no single descriptor wins every axis — the choice is a **Pareto frontier**:
- **`Fourier 2D Contour int8` (`64 B`, `1.4 ns/cmp`, `14,521 QPS` at `N=50k`):** Dominates speed, memory (`3.05 MiB` at `50k`), and solid unoccluded silhouettes (**`0.7138` Bullseye / `0.9364` Top-1 LOO on MPEG-7**), but is blind to internal perforations (**`0.0000` on `hole_topology`**) and drops to **`0.3125`** under `20%` border occlusion.
- **Stabilized `Hu Moments` (`56 B f64`):** Compact and strong on clean synthetic polygons (`0.9250–1.0000`), but requires `float64`, drops sharply on real MPEG-7 silhouettes (**`0.3887` Bullseye / `0.5536` Top-1 LOO**), and collapses to **`0.0972` (`14/144`)** under `20%` border occlusion.
- **Dense unaligned `int8`/`f32` grids (`1–4 KB`):** Score **`1.0000`** on pure unrotated scale (`scale_extreme`), but collapse to **`0.1333–0.2472`** under arbitrary rotation.
- **`Geo60 v3` (`512+512 B uint8` in $\mathbb{Z}_{240}$, `17.1 ns/cmp`, `1,168 QPS` at `N=50k`):** Sits on the **general-purpose integer-only Pareto frontier** — pure `uint8` branchless circular L1 (`0` floats, `0` `DIV`, `0` FFTs on the matching path), bit-exact (`err = 0`) across x86 AVX2 / ARM NEON / JS, hole-aware (**`0.8333` on `hole_topology`**), strong zero-shot on MPEG-7 (**`0.6602` Bullseye / `0.9114` Top-1 LOO**), resilient at `20%–30%` occlusion (**`0.5694` / `0.2986`**), and verified at real **`N = 50,000`** scale (`0.9750` Flat-NN Recall at `K=16` = `0.032%` selectivity).

![Pareto Frontier: AVX2 Latency vs Multi-Regime Accuracy](assets/pareto_frontier.svg)

**Hardware trade-offs (explicitly separated):**
- **Desktop / Server x86 (AVX2):** Performance gains over `float32` (`2.98×–4.07×` at equal `Tiered K=16`) come from **streaming 4× fewer bytes from L3/DRAM**. All QPS figures measure **matching/search throughput over pre-indexed catalogs** (catalog encoded offline; each live query encodes 1 mask against `N` comparisons).
- **Embedded / IoT / Microcontrollers (Cortex-M, RISC-V, Cortex-A NEON, WASM):** The value is **not** a 32 MiB L3 cache — it is **minimal SRAM/Flash footprint**, **pure integer `uint8` arithmetic with zero FPU / zero `DIV`**, and **bit-exact (`err = 0`) cross-platform determinism**.

---

## Live Zero-Dependency Browser Demo & Technical Writeup

- **Interactive Demo (offline HTML5 Canvas + pure JS, zero CDN, Live Dual-Plane `512 B + 512 B` Inspector):** [https://tpglexos.github.io/geo60-discrete-benchmark/](https://tpglexos.github.io/geo60-discrete-benchmark/) ([index.html](index.html), byte-for-byte mirror of [demo.html](demo.html)).
- **Engineering Writeup (`r/simd` / Systems Deep Dive):** [WRITEUP.md](WRITEUP.md).

---

## 1-Command Reproduction

```bash
# 1. Full live Python Tier-1 benchmark suite (Tests 1–6: paired cluster bootstrap, failure analysis, Recall@1/2/4/8/16)
pip install -r requirements.txt
python3 run_reproducible_bench.py

# 2. Standalone C/AVX2 & ARM NEON apples-to-apples benchmark (Flat 64B/1024B + Tiered K=16 at N=50k L3 & N=200k DRAM)
gcc -O3 -march=native -mavx2 -Wall -Wextra avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm
/tmp/avx2_bandwidth_bench

# 3. Tier 2 MPEG-7 CE-Shape-1 Part B benchmark (download official GIFs from Temple University)
#    https://dabi.temple.edu/external/shape/MPEG7/MPEG7dataset.zip
python3 benchmark_mpeg7.py --mpeg7-dir /path/to/MPEG7/original

# 4. Isolated anti-leak, MPEG-7 .npz integrity & visual demo test suite
python3 -m unittest test_public_showcase.py test_visual_demo.py -v
```

---

## Tier 1 — Audited Live Accuracy (`v3.2.0` · Paired Cluster Bootstrap 95% CIs · 1,000 Resamples)

![Cache Wall](assets/cache_wall_n3_n6.svg)

![L1 LUT & AVX2 Speedup](assets/l1_lut_speedup.svg)

![Invariance Comparison](assets/invariance_comparison.svg)

### 1. Base Catalog (`36` archetypes · `360` queries/regime)

> **Methodological Notes on Baselines & Statistical Power:**
> - **Stabilized Hu Moments (`56 B f64`):** Clamps near-zero moments (`|h_i| < 1e-10 → 0.0`) before $-\operatorname{sign}(h_i)\log_{10}|h_i|$, preventing `±30` sign-flip artifacts on $C_n$-symmetric shapes. Strong on clean `256×256` polygons (`0.9250–1.0000`), but drops to `0.3887` Bullseye on MPEG-7 and **`0.0972` (`14/144`)** under `20%` border occlusion.
> - **Dense 32×32 (`int8` / `f32`):** Scores **`1.0000`** on unrotated `scale_extreme` (`0°`), but drops to `0.1333–0.2472` whenever shapes rotate (`held_out_organic` rotates by `19°..283°`; at `0°`, Dense scores `1.0000`).
> - **Statistical Power (`TIE` vs. `SIG`):** With `36` archetype clusters, `TIE` (paired 95% CI crossing `0`) indicates **absence of a statistically detectable difference at this sample size, not strict mathematical equivalence**. On `held_out_organic` (`0` errors across `24` clusters), the benchmark is saturated (`1.0000` carries a rule-of-three upper error bound of `~3/24 ≈ 12.5%`).

| Regime (`Q = 360`) | Method | Bytes | Recall@1 | 95% CI (Cluster Boot) | Paired $\Delta$ vs. Geo60 (95% CI) | MRR | AUC | $d$ |
|---|---|---:|---:|---|---|---:|---:|---:|
| **Scale Extreme** | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | **1.0000** | `[1.0000, 1.0000]` | `-0.0556 [-0.1389, +0.0000]` (TIE) | 1.0000 | 0.9999 | +2.09 |
| (`0.25x..4.0x`, `0°`) | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.9444** | `[0.8611, 1.0000]` | *reference* | **0.9722** | **0.9973** | **+3.04** |
| | Hu Moments (stabilized `f64`) | 56 B | 0.9250 | `[0.8778, 0.9667]` | `+0.0194 [-0.0444, +0.0694]` (TIE) | 0.9503 | 0.9637 | +1.60 |
| | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9194 | `[0.8306, 0.9861]` | `+0.0250 [+0.0000, +0.0612]` (TIE) | 0.9583 | 0.9961 | +1.17 |
| | PCA-32×32 (`f32`) | 4096 B | 0.7611 | `[0.6806, 0.8362]` | **`+0.1833 [+0.0833, +0.2861]` (SIG)** | 0.7964 | 0.9006 | +1.67 |
| | Fourier 2D Contour (`f32` / `int8`) | 256 / 64 B | 0.7500 | `[0.6111, 0.8889]` | **`+0.1944 [+0.0556, +0.3611]` (SIG)** | 0.8264 | 0.9842 | +1.03 |
| **Arbitrary Rotation** | Hu Moments (stabilized `f64`) | 56 B | **0.9833** | `[0.9556, 1.0000]` | `-0.0389 [-0.1000, +0.0000]` (TIE) | 0.9917 | 0.9972 | +1.64 |
| | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.9444** | `[0.8611, 1.0000]` | *reference* | **0.9722** | **0.9978** | **+3.03** |
| | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9444 | `[0.8611, 1.0000]` | `+0.0000 [+0.0000, +0.0000]` (TIE) | 0.9722 | 0.9987 | +1.17 |
| | Fourier 2D Contour (`f32` / `int8`) | 256 / 64 B | 0.7500 | `[0.6111, 0.8889]` | **`+0.1944 [+0.0556, +0.3611]` (SIG)** | 0.8264 | 0.9868 | +1.04 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6667 | `[0.5528, 0.7750]` | **`+0.2778 [+0.1694, +0.3944]` (SIG)** | 0.7215 | 0.8814 | +1.54 |
| | ORB + BFMatcher | 2927 B | 0.4278 | `[0.2944, 0.5639]` | **`+0.5167 [+0.3806, +0.6528]` (SIG)** | 0.5844 | 0.8893 | +2.42 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2472 | `[0.1667, 0.3445]` | **`+0.6972 [+0.5722, +0.8001]` (SIG)** | 0.3525 | 0.6799 | +0.67 |
| **Hard Negatives** | Hu Moments (stabilized `f64`) | 56 B | **0.9306** | `[0.8197, 1.0000]` | `-0.0556 [-0.1494, +0.0000]` (TIE) | 0.9653 | 1.0000 | +1.34 |
| (stars + holes) | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.8750** | `[0.6772, 1.0000]` | *reference* | **0.9375** | **1.0000** | **+6.12** |
| | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.8694 | `[0.6688, 1.0000]` | `+0.0056 [+0.0000, +0.0174]` (TIE) | 0.9338 | 1.0000 | +2.68 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6972 | `[0.5123, 0.8321]` | **`+0.1778 [+0.0393, +0.3509]` (SIG)** | 0.7393 | 0.7888 | +0.90 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.5306 | `[0.3800, 0.6846]` | **`+0.3444 [+0.1586, +0.5398]` (SIG)** | 0.6104 | 0.7607 | +0.80 |
| | Fourier 2D Contour (`f32` / `int8`) | 256 / 64 B | 0.4583 | `[0.2500, 0.7500]` | **`+0.4167 [+0.0951, +0.6667]` (SIG)** | 0.6146 | 0.6973 | +1.24 |
| **Test 4: Off-Grid** | Hu Moments (stabilized `f64`) | 56 B | **0.9722** | `[0.9222, 1.0000]` | `-0.0278 [-0.0750, +0.0000]` (TIE) | 0.9861 | 0.9970 | +1.64 |
| (`17°/23°/72°`, | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.9444** | `[0.8611, 1.0000]` | *reference* | **0.9722** | **0.9978** | **+3.02** |
| scale, shift, alias) | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9444 | `[0.8611, 1.0000]` | `+0.0000 [+0.0000, +0.0000]` (TIE) | 0.9722 | 0.9985 | +1.17 |
| | Fourier 2D Contour (`f32` / `int8`) | 256 / 64 B | 0.7500 | `[0.6111, 0.8889]` | **`+0.1944 [+0.0556, +0.3611]` (SIG)** | 0.8264 | 0.9857 | +1.04 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6778 | `[0.5667, 0.7862]` | **`+0.2667 [+0.1639, +0.3750]` (SIG)** | 0.7302 | 0.8778 | +1.52 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2361 | `[0.1500, 0.3389]` | **`+0.7083 [+0.5833, +0.8111]` (SIG)** | 0.3337 | 0.6792 | +0.68 |

### 2. Per-Archetype Failure Analysis (`0.9444 = 34/36` Ceiling)

100% of Geo60 misses across `scale_extreme` (`20/360`), `rot_arbitrary` (`20/360`), `off_grid_stress` (`20/360`), and `hard_negatives` (`45/360`) occur exclusively on **`sq_solid ↔ diamond_sq`** — exact geometric equivalence of a square rotated `45°` (`0` misses across the remaining 34 archetypes).

### 3. Test 5 — Out-of-Sample Held-Out Set (`held_out_organic`, `seed=1337`, `24` unseen shapes, `Q = 120`)

All 120 queries apply rotations (`19°..283°`), scale (`0.65x..1.35x`), and shift (`±8 px`). `Geo60 v3`, `Hu Moments (stabilized)`, `PCA-32×32`, and `Fourier 2D` all saturate at `1.0000` (`[1.0000, 1.0000]`; rule-of-three upper error bound `~12.5%` on `24` clusters), `Fourier Multi-Contour` scores `0.9833` (`TIE`), `ORB` `0.5583` (`SIG`), and unaligned `Dense 32×32` `0.1333` (`SIG`).

---

## Tier 2 — External Standard Dataset (MPEG-7 CE-Shape-1 Part B), `N=50,000` Funnel & Occlusion Curve

> **Zero-Shot & Literature Context:**
> 1. **Zero-shot evaluation:** The `Geo60 v3.0.0` encoder, Dual-Plane partition (`512 B + 512 B`), and funnel parameters were **frozen prior to downloading MPEG-7** (zero tuning on MPEG-7 classes).
> 2. **MPEG-7 literature context:** Elastic/dynamic-programming shape matchers (CSS, Shape Context, IDSC + DP) historically reach **`~75%–85%` Bullseye** on MPEG-7, but require **`ms/pair`** non-metric alignment (`~10^5×` slower than `ns/pair` fixed-vector SIMD scans). Among fixed-vector descriptors without elastic alignment, `66%–71%` Bullseye and `91%–94%` Top-1 LOO represent the standard linear-scan regime.

![MPEG-7 CE-Shape-1 Part B Benchmark](assets/mpeg7_benchmark.svg)

### 1. MPEG-7 Retrieval Results (`N = 1,400` · 70-Class Cluster Bootstrap 95% CIs)

*(Standard MPEG-7 protocol: **Bullseye `Recall@40`** includes self out of 20 class members; **`Top-1 LOO`** excludes self. Official GIFs: [Temple University](https://dabi.temple.edu/external/shape/MPEG7/MPEG7dataset.zip).)*

| Method | Bytes | Bullseye `R@40` (95% CI) | Paired $\Delta$ (`Geo60 − Base`) | `Top-1 LOO` (95% CI) | Paired $\Delta$ (`Geo60 − Base`) |
|---|---:|---|---|---|---|
| `Fourier 2D Contour int8` (`i8`) | **64 B** | **0.7138** `[0.6636, 0.7666]` | `-0.0536 [-0.0944, -0.0159]` (`SIG`) | **0.9364** `[0.9079, 0.9621]` | `-0.0250 [-0.0450, -0.0057]` (`SIG`) |
| `Fourier 2D Contour` (`f32`) | 256 B | 0.7136 `[0.6635, 0.7655]` | `-0.0534 [-0.0942, -0.0156]` (`SIG`) | 0.9350 `[0.9064, 0.9614]` | `-0.0236 [-0.0443, -0.0021]` (`SIG`) |
| **`Geo60 v3 Flat` (`Z_240 u8`)** | **1024 B** | **0.6602** `[0.6031, 0.7179]` | *reference* | **0.9114** `[0.8771, 0.9407]` | *reference* |
| `Fourier Multi-Contour + Holes` (`f32`) | 512 B | 0.6176 `[0.5521, 0.6883]` | **`+0.0426 [+0.0059, +0.0787]` (`SIG`)** | 0.8693 `[0.8321, 0.9050]` | **`+0.0421 [+0.0150, +0.0714]` (`SIG`)** |
| `PCA-32×32` (`f32`) | 4096 B | 0.5480 `[0.4858, 0.6167]` | **`+0.1122 [+0.0742, +0.1522]` (`SIG`)** | 0.8893 `[0.8486, 0.9243]` | `+0.0221 [-0.0064, +0.0507]` (`TIE`) |
| `Hu Moments` (stabilized `f64`) | 56 B | 0.3887 `[0.3431, 0.4343]` | **`+0.2715 [+0.2215, +0.3181]` (`SIG`)** | 0.5536 `[0.4793, 0.6193]` | **`+0.3579 [+0.2979, +0.4229]` (`SIG`)** |

### 2. Dual-Plane Funnel Selectivity at Real Scale (`N = 1,400` and `N = 50,000` with Real Distractors)

To test funnel selectivity far beyond 36 archetypes, we audited **`1,400` MPEG-7 queries** both against MPEG-7 alone (`N = 1,400`) and embedded inside **`48,600` real system-font glyph distractors (`N = 50,000` total**, `seed = 2026`, audited summary in [`data/funnel_50k_audit.json`](data/funnel_50k_audit.json); deterministic distractor generator in [`generate_distractors_50k.py`](generate_distractors_50k.py)):

| Scale & Reference | Funnel `K` | % of `N` | `Plane 0` Flat-NN `Recall@K` | `Tiered` `Top-1 LOO` ($\Delta$ vs. Flat) | `Tiered` Bullseye `R@40` ($\Delta$ vs. Flat) |
|---|---:|---:|---:|---|---|
| `N = 1,400` (`Flat LOO=0.9114`, `Bull=0.6602`) | `K = 16` | `1.14%` | **0.9936** | **0.9136 (`+0.0021`)** | `0.5220` *(cap@16)* |
| `N = 1,400` | `K = 40` | `2.86%` | **0.9993** | **0.9114 (`+0.0000`)** | **0.6670 (`+0.0068`)** |
| **`N = 50,000`** (`Flat LOO=0.8329`, `Bull=0.5099`) | **`K = 16`** | **`0.032%`** | **0.9750** | **0.8407 (`+0.0079`)** | *N/A (`K < 40`)* |
| **`N = 50,000`** | **`K = 32`** | **`0.064%`** | **0.9914** | **0.8350 (`+0.0021`)** | *N/A (`K < 40`)* |
| **`N = 50,000`** | **`K = 64`** | **`0.128%`** | **0.9964** | **0.8329 (`+0.0000`)** | **0.5255 (`+0.0156`)** |
| **`N = 50,000`** | **`K = 128`** | **`0.256%`** | **1.0000** | **0.8329 (`+0.0000`)** | **0.5159 (`+0.0061`)** |
| **`N = 50,000`** | **`K = 256`** | **`0.512%`** | **1.0000** | **0.8329 (`+0.0000`)** | **0.5114 (`+0.0016`)** |

At **`0.032%` selectivity (`K = 16` of `50,000`)**, `Plane 0 (512 B)` captures the exact Flat `1024 B` nearest neighbor **`97.50%`** of the time with **`0` degradation** in `Top-1 LOO` (`+0.79 pp`), reaching **`1.0000` (`1,400/1,400`)** exact Flat-NN capture by `K = 128` (`0.256%`).

### 3. Progressive Border Occlusion Curve (`0% → 40%` · 36 Clusters × 4 Sides = `144` Queries/Level · Paired 95% CIs)

![Progressive Border Occlusion Curve](assets/occlusion_curve.svg)

| Occlusion | **`Geo60 v3`** (95% CI) | `Fourier MC` ($\Delta_{\text{G60}}$, 95% CI) | `Fourier 2D` ($\Delta_{\text{G60}}$) | `Fourier 2D i8` ($\Delta_{\text{G60}}$) | `PCA-32×32` ($\Delta_{\text{G60}}$) | `Hu Stab` ($\Delta_{\text{G60}}$) |
|---:|---|---|---|---|---|---|
| **`0%`** | `0.9722` `[.92, 1.00]` | `0.9722` (`+0.0000` `TIE`) | `0.8056` (`+0.1667` **`SIG`**) | `0.8056` (`+0.1667` **`SIG`**) | `1.0000` (`-0.0278` `TIE`) | `1.0000` (`-0.0278` `TIE`) |
| **`10%`** | `0.7708` `[.65, .88]` | **`0.9306`** (`-0.1597` **`SIG`**) | `0.7708` (`+0.0000` `TIE`) | `0.7986` (`-0.0278` `TIE`) | `0.4792` (`+0.2917` **`SIG`**) | `0.1875` (`+0.5833` **`SIG`**) |
| **`20%`** | **`0.5694`** `[.45, .68]` | `0.5139` (`+0.0556` `TIE`) | `0.3125` (`+0.2569` **`SIG`**) | `0.3125` (`+0.2569` **`SIG`**) | `0.1944` (`+0.3750` **`SIG`**) | `0.0972` (`+0.4722` **`SIG`**) |
| **`30%`** | **`0.2986`** `[.19, .40]` | `0.2083` (`+0.0903` `TIE`) | `0.1528` (`+0.1458` **`SIG`**) | `0.1528` (`+0.1458` **`SIG`**) | `0.1389` (`+0.1597` **`SIG`**) | `0.0833` (`+0.2153` **`SIG`**) |
| **`40%`** | **`0.1458`** `[.07, .24]` | `0.0833` (`+0.0625` `TIE`) | `0.0903` (`+0.0556` `TIE`) | `0.0903` (`+0.0556` `TIE`) | `0.0903` (`+0.0556` `TIE`) | `0.0486` (`+0.0972` **`SIG`**) |

At `10%` occlusion, `Fourier Multi-Contour` significantly outperforms `Geo60 v3` (`-0.1597`, `SIG`). At `20%–30%` occlusion, **`Geo60 v3` is statistically comparable to `Fourier Multi-Contour` (paired 95% CIs cross `0`, `TIE`) while significantly outperforming `Fourier 2D (f32/int8)`, `PCA-32×32`, and stabilized `Hu Moments` (`SIG`)**.

---

## Apples-to-Apples C/AVX2 Search Throughput (`avx2_bandwidth_bench.c`, Pre-Indexed Catalogs)

Compiled with `gcc -O3 -march=native -mavx2 -Wall -Wextra` (1 CPU thread, AMD Ryzen 7 5700X with 32 MiB L3, verified `err = 0` on `Z_240` and `int8`, `max_abs_err <= 3.4e-6` on `float32`):

| Scale & Regime | Mode & Kernel | Active Footprint | p50 (ms) | `ns / cmp` | QPS | Effective BW |
|---|---|---:|---:|---:|---:|---:|
| **`N = 50,000`** (L3) | `Flat` **`int8` 64 B (`F2D int8`)** | **3.052 MiB** | **0.069** | **1.4 ns** | **14,521.1** | **46.47 GB/s** |
| **`N = 50,000`** (L3) | `Tiered K=16` **`Z_240` (`512+512 B u8`)** | **24.422 MiB** | **0.856** | **17.1 ns** | **1,168.3** | **29.92 GB/s** |
| **`N = 50,000`** (L3) | `Tiered K=16` `int8` (`512+512 B i8`) | 24.422 MiB | 0.879 | 17.6 ns | 1,137.3 | 29.12 GB/s |
| **`N = 50,000`** (DRAM) | `Tiered K=16` `f32` (`2048+2048 B f32`) | 97.688 MiB | 3.485 | 69.7 ns | 286.9 | 29.39 GB/s |
| **`N = 50,000`** (DRAM) | `Flat` `Z_240` / `int8` / `f32` (`D=1024`) | `48.8 / 48.8 / 195.3 MiB` | `2.842 / 2.031 / 6.888` | `56.8 / 40.6 / 137.8` | `352 / 492 / 145` | `18.0 / 25.2 / 29.7 GB/s` |
| **`N = 200,000`** (L3) | `Flat` **`int8` 64 B (`F2D int8`)** | **12.207 MiB** | **0.269** | **1.3 ns** | **3,713.1** | **47.53 GB/s** |
| **`N = 200,000`** (DRAM) | `Tiered K=16` **`Z_240` (`512+512 B u8`)** | **97.664 MiB** | **4.425** | **22.1 ns** | **226.0** | **23.14 GB/s** |
| **`N = 200,000`** (DRAM) | `Tiered K=16` `int8` (`512+512 B i8`) | 97.664 MiB | 4.089 | 20.4 ns | 244.5 | 25.04 GB/s |
| **`N = 200,000`** (DRAM) | `Tiered K=16` `f32` (`2048+2048 B f32`) | 390.656 MiB | 13.178 | 65.9 ns | 75.9 | 31.08 GB/s |
| **`N = 200,000`** (DRAM) | `Flat` `Z_240` / `int8` / `f32` (`D=1024`) | `195.3 / 195.3 / 781.3 MiB` | `12.391 / 9.155 / 27.816` | `62.0 / 45.8 / 139.1` | `81 / 109 / 36` | `16.5 / 22.4 / 29.5 GB/s` |

- **Architectural gain (`Flat → Tiered K=16`):** `N = 50k`: `Z_240 = 3.32×` · `int8 = 2.31×` · `f32 = 1.98×` | `N = 200k` (DRAM-bound): `Z_240 = 2.80×` · `int8 = 2.24×` · `f32 = 2.11×`.
- **Representation ratio at equal `Tiered K=16`:** `N = 50k`: `Z_240 vs. int8 = 1.03×`, **`vs. f32 = 4.07×`** | `N = 200k`: `Z_240 vs. int8 = 0.92×`, **`vs. f32 = 2.98×`**.

---

## Signature Contract & Known Failure Modes

> *Full tables and `SHA-256` digests are published in [VERIFIED_GEO60_AUDIT.md](VERIFIED_GEO60_AUDIT.md).*

- **Format & Determinism:** `1024` `uint8` bytes in `[0, 239]` partitioned into two `512 B` cache-aligned planes (`Plane 0` + `Plane 1`), deterministic across `x86_64`, `ARM64`, and browser JS/WASM with zero random seed.
- **Zero-`DIV` Exact Metric:** circular L1 distance $D_0 + D_1 = \sum_{j=0}^{511} d_{\mathbb{Z}_{240}}(a_j, b_j) + \sum_{j=512}^{1023} d_{\mathbb{Z}_{240}}(a_j, b_j)$ with bit-exact parity (`err = 0`) across C/AVX2, ARM NEON, Python, and JS.
- **Measured Failure Modes:**
  1. **Morphological hole closure (`Test 4`):** `R@1 = 1.00` at `k = 9 px` and `25 px` (`0/5` collapsed), dropping to **`0.60` at `k = 45 px` and `75 px`** (`2/5` sealed holes collapse into their solid twin).
  2. **Severe partial occlusion (`>25–30%`), extreme downsampling (`< 16×16` px), and perspective warp** degrade 2D similarity invariance.
  3. **Off-grid quantization bound (`±0.75°`):** not intended for sub-degree metrology.
