# Verified Geo60 Benchmark Audit (`VERIFIED_GEO60_AUDIT` — Release `v3.1.0`)

**Author:** Tomás Perez Gorojovsky  
**Release:** `v3.1.0` (Tier 2 External MPEG-7 CE-Shape-1 Part B `N=1,400` · Progressive Occlusion Curve `0%→40%` · Stabilized Hu Baseline · Paired Cluster Bootstrap · Apples-to-Apples `N=50k` L3 & `N=200k` DRAM Tiered `K=16`)  
**Audited Run Date (UTC):** `2026-12-08`  
**Deterministic Seed:** `seed=42` (base catalog) · `seed=1337` (`held_out_organic`)  
**Reference Hardware & Software:** AMD Ryzen 7 5700X (8 cores: L1d 32 KiB/core, L2 512 KiB/core, L3 32 MiB) · Python `3.12.3` · OpenCV `4.13.0` · NumPy `2.4.3` · Linux `x86_64` (CPU-Only, 1 thread for latency benchmarks)

---

## 1. Cryptographic Integrity Seal (`SHA-256` Digests)

All `.npz` datasets below contain opaque pre-encoded `1024 B uint8` signatures in $\mathbb{Z}_{240}$ (`[0..239]`, partitioned into `Plane 0` `512 B` + `Plane 1` `512 B`) evaluated live with zero hardcoded metrics by [`run_reproducible_bench.py`](run_reproducible_bench.py) and [`benchmark_mpeg7.py`](benchmark_mpeg7.py):

- **Historical v1 Baseline Seal (`geo60_benchmark_report.json`):** `be942efb79617ce972eb4f0f7d9ebbc45577f2ca59a1f002cadf2ef745aec454`

| Public Verified Artifact (`v3.1.0` Release) | `SHA-256` Digest |
|---|---|
| `data/geo60_eval_signatures.npz` | `63b1949c3aeb842101774112eb24997ac495415840a293f852653b021266bdbc` |
| `data/geo60_heldout_signatures.npz` | `dc2a5824e6104edd8ad4f336bf8b6138b8bc9615cabb0cfa6f4d28346fd1d874` |
| `data/mpeg7_geo60_v3.npz` | `203926d76931cc47cd3da14df1b4871e524f83b720aca7b184c6ed55ef4b6d05` |
| `LICENSE` (MIT) | `68512a2ce547eeecaa9f174087010b48b61f8be1b366070842b61ea39e8427d8` |
| `requirements.txt` | `0e4bfdff91b63667aa23ed89bf8893e8cb03cbf1410ee8b98915882eed9d09fc` |
| `avx2_bandwidth_bench.c` | `252c4c14f13dc327b646572c69cbbfa1b6949cc6f0fadd8463d558b2dfbd15d9` |
| `run_reproducible_bench.py` | `5a9076f8ed00cc324a4a5d72007e732d348ee2c1b832128b374d8669a5cbf5cc` |
| `benchmark_mpeg7.py` | `319a8d8d8d7cb6eca2ff20800aaece130afb5d3fe7ecb91c21cda360a954e8b2` |
| `generate_charts.py` | `332d8efee263a2a9d95c37ea10c9408760e6efedbc10c495cd6274da606a2b37` |
| `README.md` | `31999eb21a10c58bfbdcfe17c06ff5a3fcc56f846a7bd91e35532cc6c1b001c1` |
| `WRITEUP.md` | `e2e1ce41db52b55b83e76c02146ed97389c02c6a3c23ab94f8dfd3228c3f5bf6` |
| `NOTICE.md` | `8d731a48f0287b94443a2e100d9b2208e0608ce63ac57f9fcfb68b52bede974f` |
| `demo.html` | `adfb063f0955f68fd5f6435071761ba09a96b6b09028e7bfa06d78a836db15c6` |
| `index.html` (byte-identical mirror of `demo.html`) | `adfb063f0955f68fd5f6435071761ba09a96b6b09028e7bfa06d78a836db15c6` |
| `assets/cache_wall_n3_n6.svg` | `4981fce6eace52385580055a4a449e9df3857aaf20147a771840f85cce786041` |
| `assets/l1_lut_speedup.svg` | `fd16b3777a07f5bf50ca6471b293d5adfebe9fa593c12497c1684f9483121400` |
| `assets/invariance_comparison.svg` | `ec9206f1979d6dbaa3e912110028269c6727c705163dfdcbe92d9f16cb39aa67` |
| `assets/mpeg7_benchmark.svg` | `3a1542709bb6ea0d29a51e5311de2aa9d3610373080db37771a4c5ea0bf55d67` |
| `assets/occlusion_curve.svg` | `9baf118e7e4d275acde55a249edd7de97ab7ca00dea7a38085171eba70ad6d43` |
| `assets/z240_circle_comparison.svg` | `7e020cc3648cd2d436d34c31a6ae3d802ed255aa1c9d144391b367bdbfafd312` |

---

## 2. Test 1 — Zero-Drift $\mathbb{Z}[\zeta_{12}]$ Arithmetic & Aperiodic Topology Scaling (`N_3 → N_6`)

- **100,000 chained `+30°` rotations (exact $C_{12}$ lattice):**
  - `Z12_exact`: `residual_L2 = 0.000e+00`, `norm_drift = 0.000e+00` (`117.53 ms`)
  - `float32`: `residual_L2 = 6.231e-08`, `norm_drift = 6.019e-08` (`164.60 ms`)
  - `float64`: `residual_L2 = 2.428e-11`, `norm_drift = 8.882e-16` (`14.76 ms`)
- **7,143 closed 14-edge circuits (`100,002` edges):** `Z12_exact = 0.000e+00` vs. `float32 = 5.960e-08`.
- **Aperiodic Spectre topology scaling (`N_3 → N_6`):** `272,791` tiles + `742,556` dual edges occupy `4,528.8 KB` (`Z[zeta_12]`) vs. `29,836.5 KB` (`float32` materialized polygons, `6.59×`).

---

## 3. Apples-to-Apples C/AVX2 Bandwidth Audit (`N = 50,000` L3 & `N = 200,000` DRAM, 1 CPU Thread)

Compiled with `gcc -O3 -march=native -mavx2 -Wall -Wextra avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm` (`Z_240 err = 0`, `int8 err = 0`, `float32 max_abs_err <= 3.40e-06`, `Tiered K=16 parity err = 0`):

### 3A. `N = 50,000` (L3-resident Plane 0 = `24.4 MiB`)

| Mode & Kernel (`N = 50,000 × 1024`) | Active Footprint | p50 (ms) | ns / cmp | p95 / p99 (ms) | QPS | Effective BW |
|---|---:|---:|---:|---|---:|---:|
| `Flat`   **`Z_240` L1 (`1024 B u8`)** | 48.828 MiB | 2.221 | 44.4 ns | `2.806 / 2.969` | 450.2 | 21.47 GiB/s (23.05 GB/s) |
| `Flat`   **`int8` dot (`1024 B i8`)** | 48.828 MiB | 2.159 | 43.2 ns | `2.693 / 2.887` | 463.1 | 22.08 GiB/s (23.71 GB/s) |
| `Flat`   **`float32` dot (`4096 B f32`)** | 195.312 MiB | 7.529 | 150.6 ns | `8.387 / 8.408` | 132.8 | 25.33 GiB/s (27.20 GB/s) |
| `Tiered K=16` **`Z_240` L1 (`512+512 B u8`)** | **24.422 MiB** | **1.063** | **21.3 ns** | `1.498 / 1.582` | **941.1** | **22.44 GiB/s (24.10 GB/s)** |
| `Tiered K=16` **`int8` dot (`512+512 B i8`)** | **24.422 MiB** | **0.927** | **18.5 ns** | `1.215 / 1.312` | **1,078.3** | **25.72 GiB/s (27.61 GB/s)** |
| `Tiered K=16` **`float32` dot (`2048+2048 B f32`)** | 97.688 MiB | 3.446 | 68.9 ns | `4.381 / 4.486` | 290.2 | 27.68 GiB/s (29.72 GB/s) |

- **Architectural gain (`Flat → Tiered K=16`):** `Z_240 = 2.09×` · `int8 = 2.33×` · `f32 = 2.18×`.
- **Representation ratio at equal `Tiered K=16`:** `Z_240 vs. int8 = 0.87×` · `Z_240 vs. f32 = 3.24×`.

### 3B. `N = 200,000` (DRAM-bound Plane 0 = `97.7 MiB > 32 MiB L3`)

| Mode & Kernel (`N = 200,000 × 1024`) | Active Footprint | p50 (ms) | ns / cmp | p95 / p99 (ms) | QPS | Effective BW |
|---|---:|---:|---:|---|---:|---:|
| `Flat`   **`Z_240` L1 (`1024 B u8`)** | 195.312 MiB | 10.187 | 50.9 ns | `10.591 / 10.637` | 98.2 | 18.72 GiB/s (20.10 GB/s) |
| `Flat`   **`int8` dot (`1024 B i8`)** | 195.312 MiB | 10.057 | 50.3 ns | `10.637 / 10.813` | 99.4 | 18.96 GiB/s (20.36 GB/s) |
| `Flat`   **`float32` dot (`4096 B f32`)** | 781.250 MiB | 30.682 | 153.4 ns | `33.174 / 33.448` | 32.6 | 24.87 GiB/s (26.70 GB/s) |
| `Tiered K=16` **`Z_240` L1 (`512+512 B u8`)** | **97.664 MiB** | **5.414** | **27.1 ns** | `6.211 / 6.300` | **184.7** | **17.62 GiB/s (18.92 GB/s)** |
| `Tiered K=16` **`int8` dot (`512+512 B i8`)** | **97.664 MiB** | **5.002** | **25.0 ns** | `5.950 / 6.023` | **199.9** | **19.07 GiB/s (20.47 GB/s)** |
| `Tiered K=16` **`float32` dot (`2048+2048 B f32`)** | 390.656 MiB | 16.162 | 80.8 ns | `20.153 / 20.412` | 61.9 | 23.61 GiB/s (25.35 GB/s) |

- **Architectural gain (`Flat → Tiered K=16`):** `Z_240 = 1.88×` · `int8 = 2.01×` · `f32 = 1.90×`.
- **Representation ratio at equal `Tiered K=16`:** `Z_240 vs. int8 = 0.92×` · `Z_240 vs. f32 = 2.99×`.

---

## 4. Test 3 & Test 4 — Live Base Catalog Evaluation (`36` Archetypes · `360` Queries/Regime · Paired Cluster Bootstrap)

- **Baseline Audit Notes:**
  - `Hu Moments (56 B f64)` stabilized via `|h_i| < 1e-10 → 0.0` before $-\operatorname{sign}(h_i)\log_{10}|h_i|$ (`0.9250–1.0000` on clean `256×256` masks; collapses to `3/36 = 0.0833` under `20%` border occlusion).
  - `Dense 32×32` is intentionally rotation-sensitive (`1.0000` on unrotated `scale_extreme`, `0.1333–0.2472` under rotation).
- **Per-Archetype Failure Analysis:** 100% of Geo60 misses in `scale_extreme` (`20/360`), `rot_arbitrary` (`20/360`), `off_grid_stress` (`20/360`), and `hard_negatives` (`45/360`) occur exclusively on `sq_solid ↔ diamond_sq` (exact geometric equivalence of a square rotated `45°`).

| Regime (`Q = 360`) | Method | Recall@1 | 95% CI | Paired $\Delta$ (Geo60 − Base, 95% CI) | MRR | AUC | $d$ |
|---|---|---:|---|---|---:|---:|---:|
| **Scale Extreme** | Dense 32×32 `int8` / `f32` | 1.0000 | `[1.0000, 1.0000]` | `-0.0556 [-0.1389, +0.0000]` (TIE) | 1.0000 | 0.9999 | +2.09 |
| | **Geo60 v3 (`512+512 B u8`)** | **0.9444** | `[0.8611, 1.0000]` | *reference* | **0.9722** | **0.9973** | **+3.04** |
| | Hu Moments (stabilized `f64`) | 0.9250 | `[0.8778, 0.9667]` | `+0.0194 [-0.0444, +0.0694]` (TIE) | 0.9503 | 0.9637 | +1.60 |
| | Fourier Multi-Contour (`512 B`) | 0.9194 | `[0.8306, 0.9861]` | `+0.0250 [+0.0000, +0.0612]` (TIE) | 0.9583 | 0.9961 | +1.17 |
| | PCA-32×32 (`f32`) | 0.7611 | `[0.6806, 0.8362]` | `+0.1833 [+0.0833, +0.2861]` (SIG) | 0.7964 | 0.9006 | +1.67 |
| | Fourier 2D Contour (`256 B`) | 0.7500 | `[0.6111, 0.8889]` | `+0.1944 [+0.0556, +0.3611]` (SIG) | 0.8264 | 0.9842 | +1.03 |
| **Arbitrary Rotation** | Hu Moments (stabilized `f64`) | 0.9833 | `[0.9556, 1.0000]` | `-0.0389 [-0.1000, +0.0000]` (TIE) | 0.9917 | 0.9972 | +1.64 |
| | **Geo60 v3 (`512+512 B u8`)** | **0.9444** | `[0.8611, 1.0000]` | *reference* | **0.9722** | **0.9978** | **+3.03** |
| | Fourier Multi-Contour (`512 B`) | 0.9444 | `[0.8611, 1.0000]` | `+0.0000 [+0.0000, +0.0000]` (TIE) | 0.9722 | 0.9987 | +1.17 |
| | Fourier 2D Contour (`256 B`) | 0.7500 | `[0.6111, 0.8889]` | `+0.1944 [+0.0556, +0.3611]` (SIG) | 0.8264 | 0.9868 | +1.04 |
| | PCA-32×32 (`f32`) | 0.6667 | `[0.5528, 0.7750]` | `+0.2778 [+0.1694, +0.3944]` (SIG) | 0.7215 | 0.8814 | +1.54 |
| | Dense 32×32 `int8` / `f32` | 0.2472 | `[0.1667, 0.3445]` | `+0.6972 [+0.5722, +0.8001]` (SIG) | 0.3525 | 0.6799 | +0.67 |
| **Hard Negatives** | Hu Moments (stabilized `f64`) | 0.9306 | `[0.8197, 1.0000]` | `-0.0556 [-0.1494, +0.0000]` (TIE) | 0.9653 | 1.0000 | +1.34 |
| | **Geo60 v3 (`512+512 B u8`)** | **0.8750** | `[0.6772, 1.0000]` | *reference* | **0.9375** | **1.0000** | **+6.12** |
| | Fourier Multi-Contour (`512 B`) | 0.8694 | `[0.6688, 1.0000]` | `+0.0056 [+0.0000, +0.0174]` (TIE) | 0.9338 | 1.0000 | +2.68 |
| | PCA-32×32 (`f32`) | 0.6972 | `[0.5123, 0.8321]` | `+0.1778 [+0.0393, +0.3509]` (SIG) | 0.7393 | 0.7888 | +0.90 |
| | Fourier 2D Contour (`256 B`) | 0.4583 | `[0.2500, 0.7500]` | `+0.4167 [+0.0951, +0.6667]` (SIG) | 0.6146 | 0.6973 | +1.24 |
| **Off-Grid Stress** | Hu Moments (stabilized `f64`) | 0.9722 | `[0.9222, 1.0000]` | `-0.0278 [-0.0750, +0.0000]` (TIE) | 0.9861 | 0.9970 | +1.64 |
| | **Geo60 v3 (`512+512 B u8`)** | **0.9444** | `[0.8611, 1.0000]` | *reference* | **0.9722** | **0.9978** | **+3.02** |
| | Fourier Multi-Contour (`512 B`) | 0.9444 | `[0.8611, 1.0000]` | `+0.0000 [+0.0000, +0.0000]` (TIE) | 0.9722 | 0.9985 | +1.17 |
| | Fourier 2D Contour (`256 B`) | 0.7500 | `[0.6111, 0.8889]` | `+0.1944 [+0.0556, +0.3611]` (SIG) | 0.8264 | 0.9857 | +1.04 |
| | PCA-32×32 (`f32`) | 0.6778 | `[0.5667, 0.7862]` | `+0.2667 [+0.1639, +0.3750]` (SIG) | 0.7302 | 0.8778 | +1.52 |
| | Dense 32×32 `int8` / `f32` | 0.2361 | `[0.1500, 0.3389]` | `+0.7083 [+0.5833, +0.8111]` (SIG) | 0.3337 | 0.6792 | +0.68 |

- **Morphological hole-closure probe:** `k = 9 px: 1.00 (0/5)` · `k = 25 px: 1.00 (0/5)` · `k = 45 px: 0.60 (2/5)` · `k = 75 px: 0.60 (2/5)`.

---

## 5. Test 5 — Out-of-Sample Held-Out Set (`held_out_organic`, `seed=1337`, `24` Shapes, `Q = 120`)

| Method (`held_out_organic`, `Q = 120`) | Bytes | Recall@1 | 95% CI | Paired $\Delta$ vs. Geo60 (95% CI) | MRR | AUC | $d$ |
|---|---:|---:|---|---|---:|---:|---:|
| **Geo60 v3 (`512+512 B u8`)** | **512+512 B** | **1.0000** | `[1.0000, 1.0000]` | *reference* | **1.0000** | **1.0000** | +2.23 |
| Hu Moments (stabilized `f64`) | 56 B | 1.0000 | `[1.0000, 1.0000]` | `+0.0000 [+0.0000, +0.0000]` (TIE) | 1.0000 | 0.9999 | +1.92 |
| PCA-32×32 (`f32`) | 4096 B | 1.0000 | `[1.0000, 1.0000]` | `+0.0000 [+0.0000, +0.0000]` (TIE) | 1.0000 | 1.0000 | +3.34 |
| Fourier 2D Contour (`f32`) | 256 B | 1.0000 | `[1.0000, 1.0000]` | `+0.0000 [+0.0000, +0.0000]` (TIE) | 1.0000 | 0.9997 | +1.40 |
| Fourier Multi-Contour (`f32`) | 512 B | 0.9833 | `[0.9583, 1.0000]` | `+0.0167 [+0.0000, +0.0417]` (TIE) | 0.9917 | 0.9924 | +1.06 |
| ORB + BFMatcher | 5825 B | 0.5583 | `[0.4167, 0.6917]` | `+0.4417 [+0.3083, +0.5833]` (SIG) | 0.7104 | 0.9435 | +1.95 |
| Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.1333 | `[0.0667, 0.1917]` | `+0.8667 [+0.8083, +0.9333]` (SIG) | 0.2590 | 0.6051 | +0.36 |

---

## 6. Test 6 — Dual-Plane Balanced LOD Funnel Audit (`Plane 0` `Recall@1/2/4/8/16`)

*Note: On 36 base archetypes (24 held-out), `K=16` covers 44.4% (66.7%) of the catalog and is a funnel sanity check, not a recall guarantee at `N = 50,000` distinct classes.*

| Regime | $N$ | $Q$ | P0 `R@1` | P0 `R@2` | P0 `R@4` | P0 `R@8` | P0 `R@16` | Tiered `K=16` `R@1` | Flat `1024 B` `R@1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scale_extreme` | 36 | 360 | 0.9722 | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.9722 | 0.9722 |
| `rot_arbitrary` | 36 | 360 | 0.9722 | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.9722 | 0.9722 |
| `hard_negatives` | 36 | 360 | 0.9583 | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.9583 | 0.9583 |
| `off_grid_stress` | 36 | 360 | 0.9722 | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 0.9722 | 0.9722 |
| `held_out_organic` | 24 | 120 | **1.0000** | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

---

## 7. Tier 2 — External Standard Dataset: MPEG-7 CE-Shape-1 Part B (`N = 1,400`) & Occlusion Curve

Evaluated live by [`benchmark_mpeg7.py`](benchmark_mpeg7.py) against official Temple University MPEG-7 CE-Shape-1 Part B silhouettes (`70` classes × `20` instances = `1,400` masks standardized to `256×256`):

### 7A. MPEG-7 Retrieval (70-Class Cluster Bootstrap 95% CIs)

| Method | Bytes | Bullseye `R@40` (95% CI) | Paired $\Delta$ (`Geo60 − Base`) | `Top-1 LOO` (95% CI) | Paired $\Delta$ (`Geo60 − Base`) |
|---|---:|---|---|---|---|
| `Fourier 2D Contour` (`f32`) | 256 B | **0.7136** `[0.6635, 0.7655]` | `-0.0534 [-0.0942, -0.0156]` (`SIG`) | **0.9350** `[0.9064, 0.9614]` | `-0.0236 [-0.0443, -0.0021]` (`SIG`) |
| **`Geo60 v3 Flat` (`Z_240 u8`)** | **1024 B** | **0.6602** `[0.6031, 0.7179]` | *reference* | **0.9114** `[0.8771, 0.9407]` | *reference* |
| `Fourier Multi-Contour + Holes` (`f32`) | 512 B | 0.6176 `[0.5521, 0.6883]` | `+0.0426 [+0.0059, +0.0787]` (`SIG`) | 0.8693 `[0.8321, 0.9050]` | `+0.0421 [+0.0150, +0.0714]` (`SIG`) |
| `PCA-32×32` (`f32`) | 4096 B | 0.5480 `[0.4858, 0.6167]` | `+0.1122 [+0.0742, +0.1522]` (`SIG`) | 0.8893 `[0.8486, 0.9243]` | `+0.0221 [-0.0064, +0.0507]` (`TIE`) |
| `Hu Moments` (stabilized `f64`) | 56 B | 0.3887 `[0.3431, 0.4343]` | `+0.2715 [+0.2215, +0.3181]` (`SIG`) | 0.5536 `[0.4793, 0.6193]` | `+0.3579 [+0.2979, +0.4229]` (`SIG`) |

### 7B. Dual-Plane Funnel Selectivity at `N = 1,400`

| Funnel `K` | % of `N=1,400` | `Plane 0` Flat-NN `Recall@K` | `Plane 0` Class `Recall@K` | `Tiered` `Top-1 LOO` ($\Delta$ vs. Flat) | `Tiered` Bullseye ($\Delta$ vs. Flat) |
|---:|---:|---:|---:|---|---|
| `K = 16` | `1.14%` | `0.9936` | `0.5220` | `0.9136 (+0.0021)` | `0.5220 (cap@16)` |
| `K = 40` | `2.86%` | `0.9993` | `0.6670` | `0.9114 (+0.0000)` | `0.6670 (+0.0068)` |
| `K = 64` | `4.57%` | `0.9993` | `0.7257` | `0.9114 (+0.0000)` | `0.6650 (+0.0048)` |
| `K = 128` | `9.14%` | `1.0000` | `0.8050` | `0.9114 (+0.0000)` | `0.6612 (+0.0010)` |

### 7C. Progressive Border Occlusion Curve (`0% → 40%`, `36` Archetypes × `4` Sides = `144` Queries/Level)

| Occlusion | `Geo60 v3` (`1 KB u8`) | `Fourier MC` (`512 B`) | `Fourier 2D` (`256 B`) | `PCA-32×32` (`4 KB`) | `Hu Stab` (`56 B f64`) |
|---:|---:|---:|---:|---:|---:|
| `0%` | `0.9722` | `0.9722` | `0.8056` | `1.0000` | `1.0000` |
| `10%` | `0.7708` | `0.9306` | `0.7708` | `0.4792` | `0.1875` |
| `20%` | `0.5694` | `0.5139` | `0.3125` | `0.1944` | `0.0972` |
| `30%` | `0.2986` | `0.2083` | `0.1528` | `0.1389` | `0.0833` |
| `40%` | `0.1458` | `0.0833` | `0.0903` | `0.0903` | `0.0486` |
