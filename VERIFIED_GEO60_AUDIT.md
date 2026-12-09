# Verified Geo60 Benchmark Audit (`VERIFIED_GEO60_AUDIT` — Release `v4.0.0` `Geo60-512`)

**Author:** Tomás Perez Gorojovsky  
**Release:** `v4.0.0` (`Geo60-512` Single-Plane `512 B uint8` · `Plane 1` Ablation `v3 → v4` · Real `N=50,000` Pareto Leader · `taskset -c 0` 5-Run Medians)  
**Audited Run Date (UTC):** `2026-12-08`  
**Deterministic Seed:** `seed=42` (base catalog) · `seed=1337` (`held_out_organic`) · `seed=2026` (`N=50,000` distractors)  
**Reference Hardware & Software:** AMD Ryzen 7 5700X (8 cores: L1d 32 KiB/core, L2 512 KiB/core, L3 32 MiB) · Python `3.12.3` · OpenCV `4.13.0` · NumPy `2.4.3` · Linux `x86_64` (CPU-Only, `taskset -c 0` 1 thread for latency benchmarks)

---

## 1. Cryptographic Integrity Seal (`SHA-256` Digests)

All `.npz` datasets below contain opaque pre-encoded `uint8` signatures in $\mathbb{Z}_{240}$ (`[0..239]`) evaluated live with zero hardcoded metrics by [`run_reproducible_bench.py`](run_reproducible_bench.py) and [`benchmark_mpeg7.py`](benchmark_mpeg7.py). Keeping both planes (`0..511` = `Geo60-512`, `0..1023` = `v3` ablation ref) in the `.npz` archives keeps the `Plane 1` ablation 100% reproducible from a single file:

- **Historical v1 Baseline Seal (`geo60_benchmark_report.json`):** `be942efb79617ce972eb4f0f7d9ebbc45577f2ca59a1f002cadf2ef745aec454`

| Public Verified Artifact (`v4.0.0` Release) | `SHA-256` Digest |
|---|---|
| `data/geo60_eval_signatures.npz` | `63b1949c3aeb842101774112eb24997ac495415840a293f852653b021266bdbc` |
| `data/geo60_heldout_signatures.npz` | `dc2a5824e6104edd8ad4f336bf8b6138b8bc9615cabb0cfa6f4d28346fd1d874` |
| `data/mpeg7_geo60_v3.npz` | `203926d76931cc47cd3da14df1b4871e524f83b720aca7b184c6ed55ef4b6d05` |
| `data/funnel_50k_audit.json` | `1c5e7e2ef8d0467e922d1579dc3b06095a2d9e3575ab488f2263d1b6889d160c` |
| `data/pareto_50k_audit.json` | `8dac9c2e35754423c7152595d4f25b968b0e6a6e0cf2749afe4ea780f22470a6` |
| `LICENSE` (MIT) | `68512a2ce547eeecaa9f174087010b48b61f8be1b366070842b61ea39e8427d8` |
| `requirements.txt` | `0e4bfdff91b63667aa23ed89bf8893e8cb03cbf1410ee8b98915882eed9d09fc` |
| `avx2_bandwidth_bench.c` | `5e0ca1b9f57b7d40d081361c9523ac364e4388cd583246955d37548ff4463dbc` |
| `run_reproducible_bench.py` | `fa571c1d45db824a5277323535d1c4d59f7df900b87276b8e6b54585397cf512` |
| `benchmark_mpeg7.py` | `6f07f022ee87419145c899879a4ab0f579dc3224ea5abcd9ea5e5cdf9f780485` |
| `generate_distractors_50k.py` | `26c5a0ab1e00f693a424c7a7ef5911035354e689a781ec2df5b74a9a9dd040e0` |
| `generate_charts.py` | `ad6cb0a6c2887103b5cc7c5b423930f6caef7bba0e0f5ef6b3781baf3977fbe4` |
| `README.md` | `aae2464efc304808465bd70e19d40b7165926079b1cb57a28d475c14f5be3d91` |
| `WRITEUP.md` | `e2e1ce41db52b55b83e76c02146ed97389c02c6a3c23ab94f8dfd3228c3f5bf6` |
| `NOTICE.md` | `8d731a48f0287b94443a2e100d9b2208e0608ce63ac57f9fcfb68b52bede974f` |
| `demo.html` | `adfb063f0955f68fd5f6435071761ba09a96b6b09028e7bfa06d78a836db15c6` |
| `index.html` (byte-identical mirror of `demo.html`) | `adfb063f0955f68fd5f6435071761ba09a96b6b09028e7bfa06d78a836db15c6` |
| `assets/cache_wall_n3_n6.svg` | `4981fce6eace52385580055a4a449e9df3857aaf20147a771840f85cce786041` |
| `assets/l1_lut_speedup.svg` | `8dfd614a75ff16e77abd0fb973044fbc789b29ba36bf2f0bfd82d009785b2352` |
| `assets/invariance_comparison.svg` | `477928811c70fbe48342dbe7885da1d480413e7108577c7d3723bd96cdc9138a` |
| `assets/mpeg7_benchmark.svg` | `9bf4a1330ca805ff263f7e1b6474516911f217a27342452cf6a0f4b0104174cd` |
| `assets/occlusion_curve.svg` | `5fa3400233a1883fd52053b12384c338846a5efc1635dc6889322245a2779750` |
| `assets/pareto_frontier.svg` | `835669ea98d4400fa32a8147692f05f2170dbbd95c0decabb16c2f3b5523c682` |
| `assets/z240_circle_comparison.svg` | `7e020cc3648cd2d436d34c31a6ae3d802ed255aa1c9d144391b367bdbfafd312` |

---

## 2. Test 1 — Zero-Drift $\mathbb{Z}[\zeta_{12}]$ Arithmetic & Aperiodic Topology Scaling (`N_3 → N_6`)

- **100,000 chained `+30°` rotations (exact $C_{12}$ lattice):** `Z12_exact = 0.000e+00` vs. `float32 = 6.231e-08`, `float64 = 2.428e-11`.
- **7,143 closed 14-edge circuits (`100,002` edges):** `Z12_exact = 0.000e+00` vs. `float32 = 5.960e-08`.
- **Aperiodic Spectre topology scaling (`N_3 → N_6`):** `272,791` tiles + `742,556` dual edges occupy `4,528.8 KB` (`Z[zeta_12]`) vs. `29,836.5 KB` (`float32` materialized polygons, `6.59×`).

---

## 3. Taskset-Pinned C/AVX2 Search Throughput (`taskset -c 0`, 5 Independent Runs, Median `[min, max]`)

Compiled with `gcc -O3 -march=native -mavx2 -Wall -Wextra avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm` (`Z_240 err = 0`, `int8 err = 0`, `float32 max_abs_err <= 3.40e-06`). All QPS measure matching over pre-indexed catalogs:

| Scale | Kernel | RAM Activa | `ms` median `[min, max]` | `ns/cmp` median `[min, max]` | `QPS` median `[min, max]` |
|---|---|---:|---|---|---|
| **`N = 50,000`** | `Flat int8 64 B (F2D)` | `3.052 MiB` | `0.073 [0.068, 0.099]` | `1.5 [1.4, 2.0]` | `13,729 [10,127, 14,667]` |
| **`N = 50,000`** | `Flat int8 128 B (FMC)` | `6.104 MiB` | `0.123 [0.117, 0.152]` | `2.5 [2.3, 3.0]` | `8,124 [6,592, 8,560]` |
| **`N = 50,000`** | **`Flat Z_240 512 B (Geo60-512)`** | **`24.414 MiB`** | **`0.898 [0.865, 1.073]`** | **`18.0 [17.3, 21.5]`** | **`1,114 [932, 1,156]`** |
| **`N = 50,000`** | `Flat Z_240 1024 B (v3 abl.)` | `48.828 MiB` | `2.210 [2.152, 2.586]` | `44.2 [43.0, 51.7]` | `452 [387, 465]` |
| **`N = 50,000`** | `Flat int8 1024 B` | `48.828 MiB` | `2.114 [2.032, 2.449]` | `42.3 [40.6, 49.0]` | `473 [408, 492]` |
| **`N = 50,000`** | `Flat f32 4096 B` | `195.312 MiB` | `7.519 [6.763, 7.764]` | `150.4 [135.3, 155.3]` | `133 [129, 148]` |
| **`N = 50,000`** | `Tiered Z_240 K=16` | `24.422 MiB` | `1.045 [0.929, 1.236]` | `20.9 [18.6, 24.7]` | `957 [809, 1,077]` |
| **`N = 50,000`** | `Tiered int8 K=16` | `24.422 MiB` | `0.841 [0.792, 1.033]` | `16.8 [15.8, 20.7]` | `1,189 [968, 1,263]` |
| **`N = 50,000`** | `Tiered f32 K=16` | `97.688 MiB` | `3.477 [3.375, 3.699]` | `69.5 [67.5, 74.0]` | `288 [270, 296]` |
| **`N = 200,000`** | `Flat int8 64 B (F2D)` | `12.207 MiB` | `0.296 [0.292, 0.301]` | `1.5 [1.5, 1.5]` | `3,376 [3,320, 3,430]` |
| **`N = 200,000`** | `Flat int8 128 B (FMC)` | `24.414 MiB` | `0.671 [0.616, 0.688]` | `3.4 [3.1, 3.4]` | `1,490 [1,454, 1,624]` |
| **`N = 200,000`** | **`Flat Z_240 512 B (Geo60-512)`** | **`97.656 MiB`** | **`4.546 [4.505, 4.589]`** | **`22.7 [22.5, 22.9]`** | **`220 [218, 222]`** |
| **`N = 200,000`** | `Flat Z_240 1024 B (v3 abl.)` | `195.312 MiB` | `9.449 [9.298, 9.686]` | `47.2 [46.5, 48.4]` | `106 [103, 108]` |
| **`N = 200,000`** | `Flat int8 1024 B` | `195.312 MiB` | `9.187 [8.807, 9.707]` | `45.9 [44.0, 48.5]` | `109 [103, 114]` |
| **`N = 200,000`** | `Flat f32 4096 B` | `781.250 MiB` | `28.771 [28.630, 29.308]` | `143.9 [143.1, 146.5]` | `35 [34, 35]` |
| **`N = 200,000`** | `Tiered Z_240 K=16` | `97.664 MiB` | `4.548 [4.387, 5.214]` | `22.7 [21.9, 26.1]` | `220 [192, 228]` |
| **`N = 200,000`** | `Tiered int8 K=16` | `97.664 MiB` | `4.208 [4.089, 4.215]` | `21.0 [20.4, 21.1]` | `238 [237, 245]` |
| **`N = 200,000`** | `Tiered f32 K=16` | `390.656 MiB` | `13.657 [13.288, 14.833]` | `68.3 [66.4, 74.2]` | `73 [67, 75]` |

---

## 4. Tier 1 — Complete Base Catalog (`36` Archetypes) & Held-Out (`24` Shapes) Audit

| Regime (`Q`) | `Geo60-512` (512 B) | `Geo60 v3` (1024 B) | `FMC f32` (512 B) | `FMC i8` (128 B) | `F2D f32` (256 B) | `F2D i8` (64 B) | `PCA-32` (4 KB) | `Dense i8` (1 KB) | `Hu Stab` (56 B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scale_extreme` (`360`) | **0.9444** | 0.9444 | 0.9194 | 0.9278 | 0.7500 | 0.7500 | 0.7611 | **1.0000** | 0.9250 |
| `rot_arbitrary` (`360`) | **0.9444** | 0.9444 | 0.9444 | 0.9444 | 0.7500 | 0.7500 | 0.6667 | 0.2472 | **0.9833** |
| `hard_negatives` (`360`) | **0.8750** | 0.8750 | 0.8694 | 0.8694 | 0.4583 | 0.4583 | 0.6972 | 0.5306 | **0.9306** |
| └ `star_vs_polygon` (`180`) | **0.9167** | 0.9167 | 0.9167 | 0.9167 | 0.9167 | 0.9167 | 0.6222 | — | **0.9500** |
| └ `hole_topology` (`180`) | **0.8333** | 0.8333 | 0.8222 | 0.8222 | **0.0000** | **0.0000** | 0.7722 | — | **0.9111** |
| `off_grid_stress` (`360`) | **0.9444** | 0.9444 | 0.9444 | 0.9444 | 0.7500 | 0.7500 | 0.6778 | 0.2361 | **0.9722** |
| `held_out_organic` (`120`) | **1.0000** | 1.0000 | 0.9833 | 0.9833 | 1.0000 | 1.0000 | 1.0000 | 0.1333 | 1.0000 |

- **Failure Analysis:** 100% of Geo60 misses in Tier 1 (`34/36 = 0.9444`) are `sq_solid ↔ diamond_sq` (exact `45°` rotational equivalence of a square).
- **Morphological hole-closure probe:** `k = 9 px: 1.00 (0/5)` · `k = 25 px: 1.00 (0/5)` · `k = 45 px: 0.60 (2/5)` · `k = 75 px: 0.60 (2/5)`.
- **Statistical Power:** `held_out_organic` (`0` errors / `24` clusters) is saturated (rule-of-three upper error bound `~12.5%`).

---

## 5. Tier 2 — Zero-Shot MPEG-7 (`N = 1,400`), Real-Scale `N = 50,000` & Occlusion Curve

### 5A. MPEG-7 Retrieval (`N = 1,400`, 70-Class Paired Bootstrap vs. `Geo60-512`)

| Method | Bytes | Bullseye `R@40` (95% CI) | Paired $\Delta$ (`Geo60-512 − Base`) | `Top-1 LOO` (95% CI) | Paired $\Delta$ (`Geo60-512 − Base`) |
|---|---:|---|---|---|---|
| **`Geo60-512` (`v4.0.0`, primary)** | **512 B** | **0.6670** `[0.6115, 0.7228]` | *primary* | **0.9393** `[0.9150, 0.9607]` | *primary* |
| `Geo60 v3 Flat` (`1024 B`, ablation) | 1024 B | 0.6602 `[0.6031, 0.7179]` | `+0.0068 [-0.0015, +0.0161]` (`TIE`) | 0.9114 `[0.8771, 0.9407]` | **`+0.0279 [+0.0143, +0.0421]` (`SIG`)** |
| `Fourier 2D Contour int8` (`i8`) | **64 B** | **0.7138** `[0.6636, 0.7666]` | `-0.0468 [-0.0836, -0.0113]` (`SIG`) | 0.9364 `[0.9079, 0.9621]` | `+0.0029 [-0.0150, +0.0222]` (`TIE`) |
| `Fourier 2D Contour` (`f32`) | 256 B | 0.7136 `[0.6635, 0.7655]` | `-0.0466 [-0.0825, -0.0115]` (`SIG`) | 0.9350 `[0.9064, 0.9614]` | `+0.0043 [-0.0143, +0.0250]` (`TIE`) |
| `PCA-32×32` (`f32`) | 4096 B | 0.5480 `[0.4858, 0.6167]` | **`+0.1190 [+0.0778, +0.1604]` (`SIG`)** | 0.8893 `[0.8486, 0.9243]` | **`+0.0500 [+0.0236, +0.0807]` (`SIG`)** |
| `Fourier MC int8` (`i8`) | **128 B** | 0.6170 `[0.5521, 0.6886]` | **`+0.0500 [+0.0105, +0.0886]` (`SIG`)** | 0.8707 `[0.8329, 0.9050]` | **`+0.0686 [+0.0414, +0.0993]` (`SIG`)** |
| `Fourier MC f32` (`f32`) | 512 B | 0.6176 `[0.5521, 0.6883]` | **`+0.0494 [+0.0097, +0.0884]` (`SIG`)** | 0.8693 `[0.8321, 0.9050]` | **`+0.0700 [+0.0421, +0.1007]` (`SIG`)** |
| `Hu Moments` (stabilized `f64`) | 56 B | 0.3887 `[0.3431, 0.4343]` | **`+0.2782 [+0.2293, +0.3225]` (`SIG`)** | 0.5536 `[0.4793, 0.6193]` | **`+0.3857 [+0.3229, +0.4529]` (`SIG`)** |

### 5B. Real-Scale Accuracy at `N = 50,000` (`data/pareto_50k_audit.json`)

| Contender (`1,400` MPEG-7 + `48,600` Real Glyph Distractors, `seed=2026`) | Bytes | `Top-1 LOO` | Bullseye `R@40` |
|---|---:|---:|---:|
| **`Geo60-512` (`Z_240 u8`, `v4.0.0` primary)** | **512 B** | **0.8800** | **0.5310** |
| `Fourier 2D Contour int8` (`i8`) | 64 B | 0.8450 | 0.4722 |
| `Geo60 v3 Tiered K=16` (`512+512 B`) | 1024 B | 0.8407 | *N/A (`K<40`)* |
| `Geo60 v3 Tiered K=64` (`512+512 B`) | 1024 B | 0.8329 | 0.5255 |
| `Geo60 v3 Flat` (`1024 B`, ablation ref) | 1024 B | 0.8329 | 0.5099 |
| `Fourier Multi-Contour int8` (`i8`) | 128 B | 0.7907 | 0.4594 |
| `Fourier Multi-Contour f32` (`f32`) | 512 B | 0.7900 | 0.4605 |

### 5C. Progressive Border Occlusion (`0% → 40%`, 36 Clusters × 4 Sides = `144` Queries/Level)

| Occlusion | `Geo60-512` (512 B) | `Geo60 1024B` (v3) | `FMC i8` (128 B) | `FMC f32` (512 B) | `F2D i8` (64 B) | `F2D f32` (256 B) | `PCA-32` | `Hu Stab` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0%` | `0.9444` | `0.9444` | `0.9444` | `0.9444` | `0.8056` | `0.8056` | `1.0000` | `1.0000` |
| `10%` | `0.7569` | `0.7708` | **`0.9375`** (`SIG`) | `0.9028` (`SIG`) | `0.7986` | `0.7708` | `0.4792` | `0.1875` |
| `20%` | `0.5347` | `0.5694` | `0.5278` (`TIE`) | `0.5139` (`TIE`) | `0.3125` (`SIG`) | `0.3125` (`SIG`) | `0.1944` (`SIG`) | `0.0972` (`SIG`) |
| `30%` | **`0.3333`** | `0.2986` | `0.2083` (`TIE`) | `0.2083` (`TIE`) | `0.1528` (`SIG`) | `0.1528` (`SIG`) | `0.1389` (`SIG`) | `0.0833` (`SIG`) |
| `40%` | `0.1042` | `0.1458` | `0.0833` (`TIE`) | `0.0833` (`TIE`) | `0.0903` (`TIE`) | `0.0903` (`TIE`) | `0.0903` (`TIE`) | `0.0486` (`SIG`) |
