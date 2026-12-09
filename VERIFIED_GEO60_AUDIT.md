# Verified Geo60 Benchmark Audit (`VERIFIED_GEO60_AUDIT` — Release `v3.2.0`)

**Author:** Tomás Perez Gorojovsky  
**Release:** `v3.2.0` (Pareto Frontier with `Fourier 2D int8 (64 B)` · Real `N=50,000` Distractor Funnel · MPEG-7 CE-Shape-1 `N=1,400` · Paired-CI Occlusion Curve)  
**Audited Run Date (UTC):** `2026-12-08`  
**Deterministic Seed:** `seed=42` (base catalog) · `seed=1337` (`held_out_organic`) · `seed=2026` (`N=50,000` distractors)  
**Reference Hardware & Software:** AMD Ryzen 7 5700X (8 cores: L1d 32 KiB/core, L2 512 KiB/core, L3 32 MiB) · Python `3.12.3` · OpenCV `4.13.0` · NumPy `2.4.3` · Linux `x86_64` (CPU-Only, 1 thread for latency benchmarks)

---

## 1. Cryptographic Integrity Seal (`SHA-256` Digests)

All `.npz` datasets below contain opaque pre-encoded `1024 B uint8` signatures in $\mathbb{Z}_{240}$ (`[0..239]`, partitioned into `Plane 0` `512 B` + `Plane 1` `512 B`) evaluated live with zero hardcoded metrics by [`run_reproducible_bench.py`](run_reproducible_bench.py) and [`benchmark_mpeg7.py`](benchmark_mpeg7.py):

- **Historical v1 Baseline Seal (`geo60_benchmark_report.json`):** `be942efb79617ce972eb4f0f7d9ebbc45577f2ca59a1f002cadf2ef745aec454`

| Public Verified Artifact (`v3.2.0` Release) | `SHA-256` Digest |
|---|---|
| `data/geo60_eval_signatures.npz` | `63b1949c3aeb842101774112eb24997ac495415840a293f852653b021266bdbc` |
| `data/geo60_heldout_signatures.npz` | `dc2a5824e6104edd8ad4f336bf8b6138b8bc9615cabb0cfa6f4d28346fd1d874` |
| `data/mpeg7_geo60_v3.npz` | `203926d76931cc47cd3da14df1b4871e524f83b720aca7b184c6ed55ef4b6d05` |
| `data/funnel_50k_audit.json` | `1c5e7e2ef8d0467e922d1579dc3b06095a2d9e3575ab488f2263d1b6889d160c` |
| `LICENSE` (MIT) | `68512a2ce547eeecaa9f174087010b48b61f8be1b366070842b61ea39e8427d8` |
| `requirements.txt` | `0e4bfdff91b63667aa23ed89bf8893e8cb03cbf1410ee8b98915882eed9d09fc` |
| `avx2_bandwidth_bench.c` | `9d8f5f39d3fe5098c6ae0b981c16b42f3ac46d52c2a45c978430b443412bb536` |
| `run_reproducible_bench.py` | `d7b585ffb0282f3506c6d5982c045c5735db5a6fa77a657bc0932ae9840d49cd` |
| `benchmark_mpeg7.py` | `2e05f6cd86d9fa05e901b8d8632d3e86560a1766b79b1288042c1a5ed672b2af` |
| `generate_distractors_50k.py` | `26c5a0ab1e00f693a424c7a7ef5911035354e689a781ec2df5b74a9a9dd040e0` |
| `generate_charts.py` | `17aca06ca9a62183afc572be08a13b5e79f7f1728d80e4da651dd9ec58912716` |
| `README.md` | `8ba374f4dcaf8b711ed8ae8a8bb4372d47c7088ada4a39299a02f15d0e8987a9` |
| `WRITEUP.md` | `e2e1ce41db52b55b83e76c02146ed97389c02c6a3c23ab94f8dfd3228c3f5bf6` |
| `NOTICE.md` | `8d731a48f0287b94443a2e100d9b2208e0608ce63ac57f9fcfb68b52bede974f` |
| `demo.html` | `adfb063f0955f68fd5f6435071761ba09a96b6b09028e7bfa06d78a836db15c6` |
| `index.html` (byte-identical mirror of `demo.html`) | `adfb063f0955f68fd5f6435071761ba09a96b6b09028e7bfa06d78a836db15c6` |
| `assets/cache_wall_n3_n6.svg` | `4981fce6eace52385580055a4a449e9df3857aaf20147a771840f85cce786041` |
| `assets/l1_lut_speedup.svg` | `fd16b3777a07f5bf50ca6471b293d5adfebe9fa593c12497c1684f9483121400` |
| `assets/invariance_comparison.svg` | `8773f6513346382b5a3821f49997fab0a58889325f048d8921d470ccade6ea9c` |
| `assets/mpeg7_benchmark.svg` | `3a1542709bb6ea0d29a51e5311de2aa9d3610373080db37771a4c5ea0bf55d67` |
| `assets/occlusion_curve.svg` | `b71f0424ad6eec4434e2c1d9d785fc96f4cca44b2386df25d6721d4483270a65` |
| `assets/pareto_frontier.svg` | `3c9a942b05624e2907f97a93c63db223e20f12f9d2c2a56c8edd4563621ccb11` |
| `assets/z240_circle_comparison.svg` | `7e020cc3648cd2d436d34c31a6ae3d802ed255aa1c9d144391b367bdbfafd312` |

---

## 2. Test 1 — Zero-Drift $\mathbb{Z}[\zeta_{12}]$ Arithmetic & Aperiodic Topology Scaling (`N_3 → N_6`)

- **100,000 chained `+30°` rotations (exact $C_{12}$ lattice):** `Z12_exact = 0.000e+00` vs. `float32 = 6.231e-08`, `float64 = 2.428e-11`.
- **7,143 closed 14-edge circuits (`100,002` edges):** `Z12_exact = 0.000e+00` vs. `float32 = 5.960e-08`.
- **Aperiodic Spectre topology scaling (`N_3 → N_6`):** `272,791` tiles + `742,556` dual edges occupy `4,528.8 KB` (`Z[zeta_12]`) vs. `29,836.5 KB` (`float32` materialized polygons, `6.59×`).

---

## 3. Apples-to-Apples C/AVX2 Search Throughput (`N = 50,000` L3 & `N = 200,000` DRAM, 1 CPU Thread)

All QPS measure pre-indexed catalog search (`gcc -O3 -march=native -mavx2 -Wall -Wextra`, `Z_240 err = 0`, `int8 err = 0`, `float32 max_abs_err <= 3.40e-06`, `Tiered K=16 parity err = 0`):

| Scale & Regime | Mode & Kernel | Active Footprint | p50 (ms) | `ns / cmp` | p95 / p99 (ms) | QPS | Effective BW |
|---|---|---:|---:|---:|---|---:|---:|
| **`N = 50,000`** (L3) | `Flat` **`int8` 64 B (`F2D int8`)** | **3.052 MiB** | **0.069** | **1.4 ns** | `0.079 / 0.089` | **14,521.1** | **46.47 GB/s** |
| **`N = 50,000`** (L3) | `Tiered K=16` **`Z_240` (`512+512 B u8`)** | **24.422 MiB** | **0.856** | **17.1 ns** | `1.106 / 1.116` | **1,168.3** | **29.92 GB/s** |
| **`N = 50,000`** (L3) | `Tiered K=16` `int8` (`512+512 B i8`) | 24.422 MiB | 0.879 | 17.6 ns | `1.065 / 1.095` | 1,137.3 | 29.12 GB/s |
| **`N = 50,000`** (DRAM) | `Tiered K=16` `f32` (`2048+2048 B f32`) | 97.688 MiB | 3.485 | 69.7 ns | `3.993 / 4.074` | 286.9 | 29.39 GB/s |
| **`N = 50,000`** (DRAM) | `Flat` `Z_240` / `int8` / `f32` (`D=1024`) | `48.8 / 48.8 / 195.3 MiB` | `2.842 / 2.031 / 6.888` | `56.8 / 40.6 / 137.8` | — | `352 / 492 / 145` | `18.0 / 25.2 / 29.7 GB/s` |
| **`N = 200,000`** (L3) | `Flat` **`int8` 64 B (`F2D int8`)** | **12.207 MiB** | **0.269** | **1.3 ns** | `0.274 / 0.274` | **3,713.1** | **47.53 GB/s** |
| **`N = 200,000`** (DRAM) | `Tiered K=16` **`Z_240` (`512+512 B u8`)** | **97.664 MiB** | **4.425** | **22.1 ns** | `4.838 / 5.104` | **226.0** | **23.14 GB/s** |
| **`N = 200,000`** (DRAM) | `Tiered K=16` `int8` (`512+512 B i8`) | 97.664 MiB | 4.089 | 20.4 ns | `4.433 / 4.543` | 244.5 | 25.04 GB/s |
| **`N = 200,000`** (DRAM) | `Tiered K=16` `f32` (`2048+2048 B f32`) | 390.656 MiB | 13.178 | 65.9 ns | `13.262 / 13.278` | 75.9 | 31.08 GB/s |
| **`N = 200,000`** (DRAM) | `Flat` `Z_240` / `int8` / `f32` (`D=1024`) | `195.3 / 195.3 / 781.3 MiB` | `12.391 / 9.155 / 27.816` | `62.0 / 45.8 / 139.1` | — | `81 / 109 / 36` | `16.5 / 22.4 / 29.5 GB/s` |

---

## 4. Tier 1 — Base Catalog (`36` Archetypes) & Held-Out (`24` Shapes) Summary

- **Failure Analysis (`0.9444 = 34/36`):** 100% of Geo60 misses in `scale_extreme`, `rot_arbitrary`, `off_grid_stress`, and `hard_negatives` are `sq_solid ↔ diamond_sq` (same square rotated `45°`).
- **Held-Out Saturation (`24` clusters, `Q = 120`):** `Geo60 v3`, `Hu Stab`, `PCA-32×32`, and `Fourier 2D` all reach `1.0000` (rule-of-three upper error bound `~12.5%`); `Fourier MC = 0.9833` (`TIE`); `ORB = 0.5583` (`SIG`); `Dense 32×32 = 0.1333` (`SIG`, `1.0000` at `0°`).
- **Morphological hole-closure probe:** `k = 9 px: 1.00 (0/5)` · `k = 25 px: 1.00 (0/5)` · `k = 45 px: 0.60 (2/5)` · `k = 75 px: 0.60 (2/5)`.

---

## 5. Tier 2 — Zero-Shot MPEG-7 CE-Shape-1 (`N = 1,400`), `N = 50,000` Funnel & Paired-CI Occlusion Curve

### 5A. MPEG-7 Retrieval (`N = 1,400`, 70-Class Cluster Bootstrap 95% CIs)

| Method | Bytes | Bullseye `R@40` (95% CI) | Paired $\Delta$ (`Geo60 − Base`) | `Top-1 LOO` (95% CI) | Paired $\Delta$ (`Geo60 − Base`) |
|---|---:|---|---|---|---|
| `Fourier 2D Contour int8` (`i8`) | **64 B** | **0.7138** `[0.6636, 0.7666]` | `-0.0536 [-0.0944, -0.0159]` (`SIG`) | **0.9364** `[0.9079, 0.9621]` | `-0.0250 [-0.0450, -0.0057]` (`SIG`) |
| `Fourier 2D Contour` (`f32`) | 256 B | 0.7136 `[0.6635, 0.7655]` | `-0.0534 [-0.0942, -0.0156]` (`SIG`) | 0.9350 `[0.9064, 0.9614]` | `-0.0236 [-0.0443, -0.0021]` (`SIG`) |
| **`Geo60 v3 Flat` (`Z_240 u8`)** | **1024 B** | **0.6602** `[0.6031, 0.7179]` | *reference* | **0.9114** `[0.8771, 0.9407]` | *reference* |
| `Fourier Multi-Contour + Holes` (`f32`) | 512 B | 0.6176 `[0.5521, 0.6883]` | `+0.0426 [+0.0059, +0.0787]` (`SIG`) | 0.8693 `[0.8321, 0.9050]` | `+0.0421 [+0.0150, +0.0714]` (`SIG`) |
| `PCA-32×32` (`f32`) | 4096 B | 0.5480 `[0.4858, 0.6167]` | `+0.1122 [+0.0742, +0.1522]` (`SIG`) | 0.8893 `[0.8486, 0.9243]` | `+0.0221 [-0.0064, +0.0507]` (`TIE`) |
| `Hu Moments` (stabilized `f64`) | 56 B | 0.3887 `[0.3431, 0.4343]` | `+0.2715 [+0.2215, +0.3181]` (`SIG`) | 0.5536 `[0.4793, 0.6193]` | `+0.3579 [+0.2979, +0.4229]` (`SIG`) |

### 5B. Dual-Plane Funnel Selectivity at `N = 50,000` (`data/funnel_50k_audit.json`)

- `Flat 1024 B` reference on `N = 50,000` (`1,400` MPEG-7 + `48,600` real system-font glyph distractors, `seed=2026`): `Top-1 LOO = 0.8329` · `Bullseye R@40 = 0.5099`.

| Funnel `K` | % of `50,000` | `Plane 0` Flat-NN `Recall@K` | `Tiered` `Top-1 LOO` ($\Delta$ vs. Flat) | `Tiered` Bullseye `R@40` ($\Delta$ vs. Flat) |
|---:|---:|---:|---|---|
| `K = 16` | `0.032%` | `0.9750` | `0.8407 (+0.0079)` | *N/A (`K < 40`)* |
| `K = 32` | `0.064%` | `0.9914` | `0.8350 (+0.0021)` | *N/A (`K < 40`)* |
| `K = 64` | `0.128%` | `0.9964` | `0.8329 (+0.0000)` | `0.5255 (+0.0156)` |
| `K = 128` | `0.256%` | `1.0000` | `0.8329 (+0.0000)` | `0.5159 (+0.0061)` |
| `K = 256` | `0.512%` | `1.0000` | `0.8329 (+0.0000)` | `0.5114 (+0.0016)` |

### 5C. Progressive Border Occlusion Curve (`0% → 40%`, 36 Clusters × 4 Sides = `144` Queries/Level, Paired 95% CIs)

| Occlusion | `Geo60 v3` | `Fourier MC` | `Fourier 2D` | `Fourier 2D i8` | `PCA-32×32` | `Hu Stab` |
|---:|---|---|---|---|---|---|
| `0%` | `0.9722` | `0.9722` (`TIE`) | `0.8056` (`SIG`) | `0.8056` (`SIG`) | `1.0000` (`TIE`) | `1.0000` (`TIE`) |
| `10%` | `0.7708` | `0.9306` (`SIG`) | `0.7708` (`TIE`) | `0.7986` (`TIE`) | `0.4792` (`SIG`) | `0.1875` (`SIG`) |
| `20%` | `0.5694` | `0.5139` (`TIE`) | `0.3125` (`SIG`) | `0.3125` (`SIG`) | `0.1944` (`SIG`) | `0.0972` (`SIG`) |
| `30%` | `0.2986` | `0.2083` (`TIE`) | `0.1528` (`SIG`) | `0.1528` (`SIG`) | `0.1389` (`SIG`) | `0.0833` (`SIG`) |
| `40%` | `0.1458` | `0.0833` (`TIE`) | `0.0903` (`TIE`) | `0.0903` (`TIE`) | `0.0903` (`TIE`) | `0.0486` (`SIG`) |
