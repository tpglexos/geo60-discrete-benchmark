# Verified Geo60 Benchmark Audit (`VERIFIED_GEO60_AUDIT` — Release `v3.0.0`)

**Author:** Tomás Perez Gorojovsky  
**Release:** `v3.0.0` (Dual-Plane Balanced LOD `512 B + 512 B`, L3-Resident Tiered `K=16` Search)  
**Audited Run Date (UTC):** `2026-12-08`  
**Deterministic Seed:** `seed=42` (base catalog) · `seed=1337` (`held_out_organic`)  
**Reference Hardware & Software:** AMD Ryzen 7 5700X (8 cores: L1d 32 KiB/core, L2 512 KiB/core, L3 32 MiB) · Python `3.12.3` · OpenCV `4.13.0` · NumPy `2.4.3` · Linux `x86_64` (CPU-Only, 1 thread for latency benchmarks)

---

## 1. Cryptographic Integrity Seal (`SHA-256` Digests)

All `.npz` datasets below contain opaque pre-encoded `1024 B uint8` signatures in $\mathbb{Z}_{240}$ (`[0..239]`, partitioned into `Plane 0` `512 B` + `Plane 1` `512 B`) evaluated live with zero hardcoded metrics by [`run_reproducible_bench.py`](run_reproducible_bench.py):

- **Historical v1 Baseline Seal (`geo60_benchmark_report.json`):** `be942efb79617ce972eb4f0f7d9ebbc45577f2ca59a1f002cadf2ef745aec454`

| Public Verified Artifact (`v3.0.0` Release) | `SHA-256` Digest |
|---|---|
| `data/geo60_eval_signatures.npz` | `63b1949c3aeb842101774112eb24997ac495415840a293f852653b021266bdbc` |
| `data/geo60_heldout_signatures.npz` | `dc2a5824e6104edd8ad4f336bf8b6138b8bc9615cabb0cfa6f4d28346fd1d874` |
| `LICENSE` (MIT) | `68512a2ce547eeecaa9f174087010b48b61f8be1b366070842b61ea39e8427d8` |
| `requirements.txt` | `0e4bfdff91b63667aa23ed89bf8893e8cb03cbf1410ee8b98915882eed9d09fc` |
| `avx2_bandwidth_bench.c` | `297304aed516f65e7fb2874cf24237c19e3aa4aa10ad00818bfd4e58a1785a46` |
| `run_reproducible_bench.py` | `7f49d65f603f4f01833b3c04e8efc65f8dcfedd662636b964457537531a3f0d3` |
| `generate_charts.py` | `a6da4665e36e052ca5c4930d9d7cfc83f75e8ee5d3d213586afbd146597b90ff` |
| `README.md` | `4fa4cbdfb6868af32edc3421f819a4bc158aca904d5820ae6cc4e7481ea74aba` |
| `WRITEUP.md` | `e2e1ce41db52b55b83e76c02146ed97389c02c6a3c23ab94f8dfd3228c3f5bf6` |
| `NOTICE.md` | `8d731a48f0287b94443a2e100d9b2208e0608ce63ac57f9fcfb68b52bede974f` |
| `demo.html` | `adfb063f0955f68fd5f6435071761ba09a96b6b09028e7bfa06d78a836db15c6` |
| `index.html` (byte-identical mirror of `demo.html`) | `adfb063f0955f68fd5f6435071761ba09a96b6b09028e7bfa06d78a836db15c6` |
| `assets/cache_wall_n3_n6.svg` | `4981fce6eace52385580055a4a449e9df3857aaf20147a771840f85cce786041` |
| `assets/l1_lut_speedup.svg` | `72ae4458685316326613b802ad1ea3309aafa7eea69e74a376835b420f062a4d` |
| `assets/invariance_comparison.svg` | `91e90d9c3e5e9ea9a697b1c16e7728deea2cca81646febce3a6ea6712d38f48d` |
| `assets/z240_circle_comparison.svg` | `7e020cc3648cd2d436d34c31a6ae3d802ed255aa1c9d144391b367bdbfafd312` |

---

## 2. Test 1 — Zero-Drift $\mathbb{Z}[\zeta_{12}]$ Arithmetic & Aperiodic Topology Scaling (`N_3 → N_6`)

- **100,000 chained `+30°` rotations (exact $C_{12}$ lattice):**
  - `Z12_exact`: `residual_L2 = 0.000e+00`, `norm_drift = 0.000e+00` (`121.62 ms`)
  - `float32`: `residual_L2 = 6.231e-08`, `norm_drift = 6.019e-08` (`172.43 ms`)
  - `float64`: `residual_L2 = 2.428e-11`, `norm_drift = 8.882e-16` (`15.19 ms`)
- **7,143 closed 14-edge circuits (`100,002` edges):** `Z12_exact = 0.000e+00` vs. `float32 = 5.960e-08`.
- **Aperiodic Spectre topology scaling (`N_3 → N_6`):** `272,791` tiles + `742,556` dual edges occupy `4,528.8 KB` (`Z[zeta_12]`) vs. `29,836.5 KB` (`float32` materialized polygons, `6.59×`).

---

## 3. Test 2 & C/AVX2 Memory / L3 Bandwidth Audit (`N = 50,000 × 1024`, 1 CPU Thread)

Compiled with `gcc -O3 -march=native -mavx2 -Wall -Wextra avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm` (`Tiered K=16 Parity: idx=37123 dist=155 (err=0 vs Scalar/Flat)`, `int8 dot err = 0`):

| AVX2 Kernel (`N = 50,000 × 1024`) | Active Footprint | p50 (ms) | ns / comp | p95 (ms) | QPS | Effective Bandwidth |
|---|---:|---:|---:|---:|---:|---:|
| **AVX2 $\mathbb{Z}_{240}$ Tiered `K=16` (`512+512 B`, L3)** | **24.422 MiB** | **0.889** | **17.8 ns** | `1.131` | **1,125.1** | **26.83 GiB/s (28.81 GB/s)** |
| **AVX2 `int8` dot** (`maddubs` + `madd`) | 48.828 MiB | 1.934 | 38.7 ns | `2.391` | 516.9 | 24.65 GiB/s (26.47 GB/s) |
| **AVX2 $\mathbb{Z}_{240}$ Flat `1024 B`** (`subs`+`min`+`sad`) | 48.828 MiB | 2.583 | 51.7 ns | `3.076` | 387.1 | 18.46 GiB/s (19.82 GB/s) |
| **AVX2 `float32` dot** (`fmadd_ps`, 4× RAM) | 195.312 MiB | 6.831 | 136.6 ns | `7.720` | 146.4 | 27.92 GiB/s (29.98 GB/s) |

Bit-exact cross-platform parity (`err = 0`) verified across C/AVX2, ARM NEON (`z240_l1_512_neon`), Python (`search_z240_lut256` & `search_z240_branchless_u8`), and browser JS (`demo.html` / `index.html`).

---

## 4. Test 3 — Live Base Catalog Evaluation (`36` Archetypes · `360` Queries/Regime · 1,000-Resample Cluster Bootstrap)

| Regime (`Q = 360`) | Method | Bytes | Recall@1 | 95% CI (36-Cluster Bootstrap) | MRR | ROC-AUC | Cohen's $d$ |
|---|---|---:|---:|---|---:|---:|---:|
| **Scale Extreme** | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 0.9999 | +2.09 |
| **Scale Extreme** | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.9444** | `[0.8611, 1.0000]` | **0.9722** | **0.9973** | **+3.04** |
| **Scale Extreme** | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9194 | `[0.8306, 0.9861]` | 0.9583 | 0.9961 | +1.17 |
| **Scale Extreme** | PCA-32×32 (`f32`) | 4096 B | 0.7611 | `[0.6806, 0.8362]` | 0.7964 | 0.9006 | +1.67 |
| **Scale Extreme** | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9842 | +1.03 |
| **Arbitrary Rotation** | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.9444** | `[0.8611, 1.0000]` | **0.9722** | **0.9978** | **+3.03** |
| **Arbitrary Rotation** | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9444 | `[0.8611, 1.0000]` | 0.9722 | 0.9987 | +1.17 |
| **Arbitrary Rotation** | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9868 | +1.04 |
| **Arbitrary Rotation** | PCA-32×32 (`f32`) | 4096 B | 0.6667 | `[0.5528, 0.7750]` | 0.7215 | 0.8814 | +1.54 |
| **Arbitrary Rotation** | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2472 | `[0.1667, 0.3445]` | 0.3525 | 0.6799 | +0.67 |
| **Hard Negatives** (global) | **Geo60 v3 (`Z_240 u8`, live `.npz`)** | **512+512 B** | **0.8750** | `[0.6772, 1.0000]` | **0.9375** | **1.0000** | **+6.12** |
| **Hard Negatives** (global) | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.8694 | `[0.6688, 1.0000]` | 0.9338 | 1.0000 | +2.68 |
| **Hard Negatives** (`star_vs_polygon`, `Q=180`) | Geo60 v3 vs. Fourier MC vs. Fourier 2D | 1024 / 512 / 256 B | `0.9167 / 0.9167 / 0.9167` | `[0.7500, 1.0000]` | — | `1.0000` | `+6.76 / +4.74 / +3.72` |
| **Hard Negatives** (`hole_topology`, `Q=180`) | **Geo60 v3** vs. Fourier MC vs. Fourier 2D | 1024 / 512 / 256 B | **`0.8333`** / `0.8222` / `0.0000` | `[0.5000, 1.0000]` | — | `1.0000 / 1.0000 / 0.5000` | `+5.97 / +4.59 / +0.00` |

---

## 5. Test 4 — Off-Grid Angular Stress (`Q = 360`) & Morphological Failure Probe

- **$\mathbb{Z}_{240}$ angular quantization ($\Delta\theta = 1.5^\circ$):** max error across 36,000 continuous angles = `0.7500°` (mean `0.3750°`); exact (`0.00°`) at $C_5 = 72^\circ$, $C_8 = 45^\circ$, $C_{12} = 30^\circ$; bounded (`+0.50°`) at `17°` and `23°`.
- **Combined rasterized off-grid stress (`Q = 360`):** **Geo60 v3 `0.9444 [0.8611, 1.0000]` (`MRR 0.9722`, `AUC 0.9978`, `d = +3.02`)**, Fourier Multi-Contour `0.9444 [0.8611, 1.0000]` (`d = +1.17`), Fourier 2D `0.7500`, PCA-32×32 `0.6778`, ORB `0.3611`, Dense `int8/f32` `0.2361`, Hu `0.1861`.
- **Morphological hole-closure probe (live from `.npz`):**
  - `k = 9 px`: `0/5` collapsed · `R@1 = 1.00` (`score_gt = 0.9980` vs. `score_solid = 0.8240`)
  - `k = 25 px`: `0/5` collapsed · `R@1 = 1.00` (`score_gt = 0.9882` vs. `score_solid = 0.8255`)
  - `k = 45 px`: `2/5` collapsed · `R@1 = 0.60` (`score_gt = 0.9214` vs. `score_solid = 0.8944`)
  - `k = 75 px`: `2/5` collapsed · `R@1 = 0.60` (`score_gt = 0.8994` vs. `score_solid = 0.8889`)

---

## 6. Test 5 — Out-of-Sample Held-Out Set (`held_out_organic`, `seed=1337`, `24` Unseen Shapes, `Q = 120`)

| Method (`held_out_organic`, `Q = 120`) | Bytes | Recall@1 | 95% CI (24-Cluster Bootstrap) | MRR | ROC-AUC | Cohen's $d$ |
|---|---:|---:|---|---:|---:|---:|
| **Geo60 v3 (`Z_240 u8`, live held-out `.npz`)** | **512+512 B** | **1.0000** | **`[1.0000, 1.0000]`** | **1.0000** | **1.0000** | **+2.23** |
| PCA-32×32 (`f32`) | 4096 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 1.0000 | +3.34 |
| Fourier 2D Contour (`f32`) | 256 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 0.9997 | +1.40 |
| Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9833 | `[0.9583, 1.0000]` | 0.9917 | 0.9924 | +1.06 |
| Hu Moments (`f64`) | 56 B | 0.9667 | `[0.9083, 1.0000]` | 0.9723 | 0.9891 | +7.14 |
| ORB + BFMatcher | 5825 B | 0.5583 | `[0.4167, 0.6917]` | 0.7104 | 0.9435 | +1.95 |
| Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.1333 | `[0.0667, 0.1917]` | 0.2590 | 0.6051 | +0.36 |

---

## 7. Test 6 — Dual-Plane Balanced LOD Funnel Audit (`K = 16`, `D_total = D_0 + D_1`)

| Regime | Queries | Plane 0 `Recall@16` | Tiered `K=16` (`D0+D1`) `R@1` | Flat `1024 B` `R@1` | Degradation |
|---|---:|---:|---:|---:|---:|
| `scale_extreme` | 360 | **1.0000** | **0.9722** | 0.9722 | **0.0000** |
| `rot_arbitrary` | 360 | **1.0000** | **0.9722** | 0.9722 | **0.0000** |
| `hard_negatives` | 360 | **1.0000** | **0.9583** | 0.9583 | **0.0000** |
| `off_grid_stress` | 360 | **1.0000** | **0.9722** | 0.9722 | **0.0000** |
| `held_out_organic` | 120 | **1.0000** | **1.0000** | 1.0000 | **0.0000** |
