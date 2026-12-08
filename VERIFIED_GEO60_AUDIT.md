# Verified Geo60 Benchmark Audit (`VERIFIED_GEO60_AUDIT` — Release v2)

**Author:** Tomás Perez Gorojovsky  
**Audited Run Date (UTC):** `2026-12-08`  
**Deterministic Seed:** `seed=42` (base catalog) · `seed=1337` (`held_out_organic`)  
**Reference Hardware & Software:** AMD Ryzen 7 5700X (8 cores: L1d 32 KiB/core, L2 512 KiB/core, L3 32 MiB) · Python `3.12.3` · OpenCV `4.13.0` · NumPy `2.4.3` · Linux `x86_64` (CPU-Only, 1 thread for latency benchmarks)

---

## 1. Cryptographic Integrity Seal (`SHA-256` Digests)

All `.npz` datasets below contain opaque pre-encoded `1024 B uint8` signatures in $\mathbb{Z}_{240}$ (`[0..239]`) evaluated live with zero hardcoded metrics by [`run_reproducible_bench.py`](run_reproducible_bench.py):

- **Historical v1 Baseline Seal (`geo60_benchmark_report.json`):** `be942efb79617ce972eb4f0f7d9ebbc45577f2ca59a1f002cadf2ef745aec454`

| Public Verified Artifact (v2 Release) | `SHA-256` Digest |
|---|---|
| `data/geo60_eval_signatures.npz` | `1738aae5f6db8697c1c1b936f32499576250aa565d400933e705d47908174236` |
| `data/geo60_heldout_signatures.npz` | `7dff1bd49e5427c63bfcc474c057ff7fa522a1fe02b5e039461909a7637bb922` |
| `LICENSE` (MIT) | `68512a2ce547eeecaa9f174087010b48b61f8be1b366070842b61ea39e8427d8` |
| `requirements.txt` | `0e4bfdff91b63667aa23ed89bf8893e8cb03cbf1410ee8b98915882eed9d09fc` |
| `avx2_bandwidth_bench.c` | `b59eaec55694f594928355c80de037b8096a90517aa0eddc57496f09753a617e` |
| `run_reproducible_bench.py` | `21444284f7f0e69d2cf96141ac61a9a871557816cd381d8eb8e1bc14d56ec3be` |
| `generate_charts.py` | `33b5a260830899e999f58a42f63245abb42486a92d4d0d9e9f0803f8fff8c07c` |
| `README.md` | `0525ff3f61e1fd5368aa97eaca3916b98ffabd17d1039d744764f815906e6fd1` |
| `WRITEUP.md` | `3aa645954d1c5711221045ca1eb13f72abdd3074a7027837a95f25aa08d8924a` |
| `NOTICE.md` | `8d731a48f0287b94443a2e100d9b2208e0608ce63ac57f9fcfb68b52bede974f` |
| `demo.html` | `4a6475827bcc00da54e94c4d673fc7c10d346daaed7700a3799c92fa8e52fdef` |
| `index.html` (byte-identical mirror of `demo.html`) | `4a6475827bcc00da54e94c4d673fc7c10d346daaed7700a3799c92fa8e52fdef` |
| `assets/cache_wall_n3_n6.svg` | `4981fce6eace52385580055a4a449e9df3857aaf20147a771840f85cce786041` |
| `assets/l1_lut_speedup.svg` | `006fe7a1c1adf56072967d33ccdc0cbfc3a1f0ac16b711b03571555cb846ed03` |
| `assets/invariance_comparison.svg` | `03e822902942a547106755e60d3f3e65a6b8574890be45756ff085fbd2aa1c0c` |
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

## 3. Test 2 & C/AVX2 DRAM Bandwidth Audit (`N = 50,000 × 1024`, 1 CPU Thread)

Compiled with `gcc -O3 -march=native -mavx2 avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm` (`Z_240 L1 err = 0`, `int8 dot err = 0`, `float32 max_abs_err = 4.91e-06`):

| AVX2 Kernel (`N = 50,000 × 1024`) | Footprint | p50 (ms) | ns / comp | p95 / p99 (ms) | QPS | DRAM Bandwidth |
|---|---:|---:|---:|---|---:|---:|
| **AVX2 `int8` dot** (`maddubs` + `madd`) | **48.828 MiB** | **1.895** | **37.9 ns** | `2.246 / 2.323` | **527.7** | **25.16 GiB/s (27.02 GB/s)** |
| **AVX2 $\mathbb{Z}_{240}$ circular L1** (`subs`+`min`+`sad`) | **48.828 MiB** | **2.546** | **50.9 ns** | `2.967 / 3.063` | **392.7** | **18.73 GiB/s (20.11 GB/s)** |
| **AVX2 $\mathbb{Z}_{240}$ fused top-1** | **48.828 MiB** | **1.917** | **38.4 ns** | — | **521.6** | **~24.9 GiB/s** |
| **AVX2 `float32` dot** (`fmadd_ps`, 4× RAM) | 195.312 MiB | 6.799 | 136.0 ns | `7.454 / 7.494` | 147.1 | 28.05 GiB/s (30.12 GB/s) |

Bit-exact cross-platform parity (`err = 0`) verified across C/AVX2, Python (`search_z240_lut256` & `search_z240_branchless_u8`), and Node/JS (`3,960` catalog pairs from regenerated v2 `.npz` files).

---

## 4. Test 3 — Live Base Catalog Evaluation (`36` Archetypes · `360` Queries/Regime · 1,000-Resample Cluster Bootstrap)

| Regime (`Q = 360`) | Method | Bytes | Recall@1 | 95% CI (36-Cluster Bootstrap) | MRR | ROC-AUC | Cohen's $d$ |
|---|---|---:|---:|---|---:|---:|---:|
| **Scale Extreme** | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 0.9999 | +2.09 |
| **Scale Extreme** | **Geo60 v2 (`Z_240 u8`, live `.npz`)** | **1024 B** | **0.9361** | `[0.8528, 1.0000]` | **0.9654** | **0.9966** | **+3.14** |
| **Scale Extreme** | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9194 | `[0.8306, 0.9861]` | 0.9583 | 0.9961 | +1.17 |
| **Scale Extreme** | PCA-32×32 (`f32`) | 4096 B | 0.7611 | `[0.6806, 0.8362]` | 0.7964 | 0.9006 | +1.67 |
| **Scale Extreme** | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9842 | +1.03 |
| **Arbitrary Rotation** | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9444 | `[0.8611, 1.0000]` | 0.9722 | 0.9987 | +1.17 |
| **Arbitrary Rotation** | **Geo60 v2 (`Z_240 u8`, live `.npz`)** | **1024 B** | **0.9389** | `[0.8556, 1.0000]` | **0.9677** | **0.9971** | **+3.15** |
| **Arbitrary Rotation** | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9868 | +1.04 |
| **Arbitrary Rotation** | PCA-32×32 (`f32`) | 4096 B | 0.6667 | `[0.5528, 0.7750]` | 0.7215 | 0.8814 | +1.54 |
| **Arbitrary Rotation** | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2472 | `[0.1667, 0.3445]` | 0.3525 | 0.6799 | +0.67 |
| **Hard Negatives** (global) | **Geo60 v2 (`Z_240 u8`, live `.npz`)** | **1024 B** | **0.8750** | `[0.6772, 1.0000]` | **0.9375** | **1.0000** | **+5.66** |
| **Hard Negatives** (global) | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.8694 | `[0.6688, 1.0000]` | 0.9338 | 1.0000 | +2.68 |
| **Hard Negatives** (`star_vs_polygon`, `Q=180`) | Geo60 v2 vs. Fourier MC vs. Fourier 2D | 1024 / 512 / 256 B | `0.9167 / 0.9167 / 0.9167` | `[0.7500, 1.0000]` | — | `1.0000` | `+6.13 / +4.74 / +3.72` |
| **Hard Negatives** (`hole_topology`, `Q=180`) | **Geo60 v2** vs. Fourier MC vs. Fourier 2D | 1024 / 512 / 256 B | **`0.8333`** / `0.8222` / `0.0000` | `[0.5000, 1.0000]` | — | `1.0000 / 1.0000 / 0.5000` | `+5.30 / +4.59 / +0.00` |

---

## 5. Test 4 — Off-Grid Angular Stress (`Q = 360`) & Morphological Failure Probe

- **$\mathbb{Z}_{240}$ angular quantization ($\Delta\theta = 1.5^\circ$):** max error across 36,000 continuous angles = `0.7500°` (mean `0.3750°`); exact (`0.00°`) at $C_5 = 72^\circ$, $C_8 = 45^\circ$, $C_{12} = 30^\circ$; bounded (`+0.50°`) at `17°` and `23°`.
- **Combined rasterized off-grid stress (`Q = 360`):** Fourier Multi-Contour `0.9444 [0.8611, 1.0000]` (`d = +1.17`), **Geo60 v2 `0.9389 [0.8556, 1.0000]` (`MRR 0.9677`, `AUC 0.9972`, `d = +3.15`)**, Fourier 2D `0.7500`, PCA-32×32 `0.6778`, ORB `0.3611`, Dense `int8/f32` `0.2361`, Hu `0.1861`.
- **Morphological hole-closure probe (live from `.npz`):**
  - `k = 9 px`: `0/5` collapsed · `R@1 = 1.00` (`score_gt = 0.9997` vs. `score_solid = 0.8214`)
  - `k = 25 px`: `0/5` collapsed · `R@1 = 1.00` (`score_gt = 0.9969` vs. `score_solid = 0.8224`)
  - `k = 45 px`: `2/5` collapsed · `R@1 = 0.60` (`score_gt = 0.9371` vs. `score_solid = 0.8823`)
  - `k = 75 px`: `2/5` collapsed · `R@1 = 0.60` (`score_gt = 0.9281` vs. `score_solid = 0.8870`)

---

## 6. Test 5 — Out-of-Sample Held-Out Set (`held_out_organic`, `seed=1337`, `24` Unseen Shapes, `Q = 120`)

| Method (`held_out_organic`, `Q = 120`) | Bytes | Recall@1 | 95% CI (24-Cluster Bootstrap) | MRR | ROC-AUC | Cohen's $d$ |
|---|---:|---:|---|---:|---:|---:|
| **Geo60 v2 (`Z_240 u8`, live held-out `.npz`)** | **1024 B** | **1.0000** | **`[1.0000, 1.0000]`** | **1.0000** | **1.0000** | **+3.00** |
| PCA-32×32 (`f32`) | 4096 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 1.0000 | +3.34 |
| Fourier 2D Contour (`f32`) | 256 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 0.9997 | +1.40 |
| Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9833 | `[0.9583, 1.0000]` | 0.9917 | 0.9924 | +1.06 |
| Hu Moments (`f64`) | 56 B | 0.9667 | `[0.9083, 1.0000]` | 0.9723 | 0.9891 | +7.14 |
| ORB + BFMatcher | 5825 B | 0.5583 | `[0.4167, 0.6917]` | 0.7104 | 0.9435 | +1.95 |
| Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.1333 | `[0.0667, 0.1917]` | 0.2590 | 0.6051 | +0.36 |
