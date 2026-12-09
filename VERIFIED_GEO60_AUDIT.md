# Verified Geo60 Benchmark Audit (`VERIFIED_GEO60_AUDIT` — Release `v4.0.1` `Geo60-512`)

**Author:** Tomás Perez Gorojovsky  
**Release:** `v4.0.1` (`Geo60-512` Pareto-Optimal Single-Plane `512 B uint8` · Virgin Zero-Shot Kimia-99 · `512 B` Byte-Matched Controls · `N=50k` Paired 95% CIs · `Flat int8 512 B` Parity)  
**Audited Run Date (UTC):** `2026-12-08`  
**Deterministic Seed:** `seed=42` (base catalog) · `seed=1337` (`held_out_organic`) · `seed=2026` (`N=50,000` distractors)  
**Reference Hardware & Software:** AMD Ryzen 7 5700X (8 cores: L1d 32 KiB/core, L2 512 KiB/core, L3 32 MiB) · Python `3.12.3` · OpenCV `4.13.0` · NumPy `2.4.3` · Linux `x86_64` (CPU-Only, `taskset -c 0` 1 thread for latency benchmarks)

---

## 1. Cryptographic Integrity Seal (`SHA-256` Digests)

All `.npz` datasets below contain opaque pre-encoded `uint8` signatures in $\mathbb{Z}_{240}$ (`[0..239]`) evaluated live with zero hardcoded metrics by [`run_reproducible_bench.py`](run_reproducible_bench.py) and [`benchmark_mpeg7.py`](benchmark_mpeg7.py):

- **Historical v1 Baseline Seal (`geo60_benchmark_report.json`):** `be942efb79617ce972eb4f0f7d9ebbc45577f2ca59a1f002cadf2ef745aec454`

| Public Verified Artifact (`v4.0.1` Release) | `SHA-256` Digest |
|---|---|
| `data/geo60_eval_signatures.npz` | `63b1949c3aeb842101774112eb24997ac495415840a293f852653b021266bdbc` |
| `data/geo60_heldout_signatures.npz` | `dc2a5824e6104edd8ad4f336bf8b6138b8bc9615cabb0cfa6f4d28346fd1d874` |
| `data/mpeg7_geo60_v3.npz` | `203926d76931cc47cd3da14df1b4871e524f83b720aca7b184c6ed55ef4b6d05` |
| `data/kimia_geo60_v4.npz` | `d55a26c65335e04689f2d7b78f071331286eb9effd73fb4e37360f34ce6898f0` |
| `data/funnel_50k_audit.json` | `1c5e7e2ef8d0467e922d1579dc3b06095a2d9e3575ab488f2263d1b6889d160c` |
| `data/pareto_50k_audit.json` | `a9a23044d06bd6a212046c555debef01b0cb7d4ada61506a8e5b087a665b68f1` |
| `LICENSE` (MIT) | `68512a2ce547eeecaa9f174087010b48b61f8be1b366070842b61ea39e8427d8` |
| `requirements.txt` | `0e4bfdff91b63667aa23ed89bf8893e8cb03cbf1410ee8b98915882eed9d09fc` |
| `avx2_bandwidth_bench.c` | `c1e6f11516e89a00f4c0241fe33f0a6b2d0a8d2a0fa27a6d7985eebb624e87d2` |
| `run_reproducible_bench.py` | `fa571c1d45db824a5277323535d1c4d59f7df900b87276b8e6b54585397cf512` |
| `benchmark_mpeg7.py` | `6f07f022ee87419145c899879a4ab0f579dc3224ea5abcd9ea5e5cdf9f780485` |
| `generate_distractors_50k.py` | `26c5a0ab1e00f693a424c7a7ef5911035354e689a781ec2df5b74a9a9dd040e0` |
| `generate_charts.py` | `ad6cb0a6c2887103b5cc7c5b423930f6caef7bba0e0f5ef6b3781baf3977fbe4` |
| `README.md` | `75ae3a3e0e50baf0ba41b4fbc5f3f6ee0c977a142abb7c00a374c6a4b7513c4a` |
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

| Scale | Kernel | RAM | `ms` median `[min, max]` | `ns/cmp` median `[min, max]` | `QPS` median `[min, max]` |
|---|---|---:|---|---|---|
| **`N = 50,000`** | `Flat int8 64 B (F2D)` | `3.052 MiB` | `0.065 [0.063, 0.072]` | `1.3 [1.3, 1.4]` | `15,432 [13,960, 15,802]` |
| **`N = 50,000`** | `Flat int8 128 B (FMC)` | `6.104 MiB` | `0.110 [0.109, 0.119]` | `2.2 [2.2, 2.4]` | `9,050 [8,395, 9,211]` |
| **`N = 50,000`** | **`Flat Z_240 512 B (Geo60-512)`** | **`24.414 MiB`** | **`0.836 [0.748, 0.883]`** | **`16.7 [15.0, 17.7]`** | **`1,196 [1,133, 1,337]`** |
| **`N = 50,000`** | `Flat int8 512 B (parity)` | `24.414 MiB` | `0.667 [0.614, 0.744]` | `13.3 [12.3, 14.9]` | `1,499 [1,344, 1,630]` |
| **`N = 50,000`** | `Flat Z_240 1024 B (v3 abl.)` | `48.828 MiB` | `2.122 [2.052, 2.200]` | `42.4 [41.0, 44.0]` | `471 [455, 487]` |
| **`N = 50,000`** | `Flat int8 1024 B` | `48.828 MiB` | `2.066 [1.889, 2.221]` | `41.3 [37.8, 44.4]` | `484 [450, 529]` |
| **`N = 50,000`** | `Flat f32 4096 B` | `195.312 MiB` | `6.709 [6.358, 7.078]` | `134.2 [127.2, 141.6]` | `149 [141, 157]` |
| **`N = 50,000`** | `Tiered Z_240 K=16` | `24.422 MiB` | `0.851 [0.781, 0.974]` | `17.0 [15.6, 19.5]` | `1,175 [1,027, 1,280]` |
| **`N = 50,000`** | `Tiered int8 K=16` | `24.422 MiB` | `0.706 [0.610, 0.772]` | `14.1 [12.2, 15.4]` | `1,417 [1,295, 1,640]` |
| **`N = 50,000`** | `Tiered f32 K=16` | `97.688 MiB` | `3.283 [3.122, 3.632]` | `65.7 [62.4, 72.6]` | `305 [275, 320]` |
| **`N = 200,000`** | `Flat int8 64 B (F2D)` | `12.207 MiB` | `0.269 [0.262, 0.279]` | `1.3 [1.3, 1.4]` | `3,724 [3,579, 3,822]` |
| **`N = 200,000`** | `Flat int8 128 B (FMC)` | `24.414 MiB` | `0.592 [0.563, 0.685]` | `3.0 [2.8, 3.4]` | `1,689 [1,459, 1,775]` |
| **`N = 200,000`** | **`Flat Z_240 512 B (Geo60-512)`** | **`97.656 MiB`** | **`4.465 [4.308, 4.760]`** | **`22.3 [21.5, 23.8]`** | **`224 [210, 232]`** |
| **`N = 200,000`** | `Flat int8 512 B (parity)` | `97.656 MiB` | `4.166 [4.094, 4.268]` | `20.8 [20.5, 21.3]` | `240 [234, 244]` |
| **`N = 200,000`** | `Flat Z_240 1024 B (v3 abl.)` | `195.312 MiB` | `9.068 [8.749, 9.376]` | `45.3 [43.7, 46.9]` | `110 [107, 114]` |
| **`N = 200,000`** | `Flat int8 1024 B` | `195.312 MiB` | `8.736 [8.552, 9.001]` | `43.7 [42.8, 45.0]` | `115 [111, 117]` |
| **`N = 200,000`** | `Flat f32 4096 B` | `781.250 MiB` | `27.444 [25.775, 29.081]` | `137.2 [128.9, 145.4]` | `36 [34, 39]` |
| **`N = 200,000`** | `Tiered Z_240 K=16` | `97.664 MiB` | `4.419 [4.327, 4.576]` | `22.1 [21.6, 22.9]` | `226 [219, 231]` |
| **`N = 200,000`** | `Tiered int8 K=16` | `97.664 MiB` | `4.027 [3.965, 5.825]` | `20.1 [19.8, 29.1]` | `248 [172, 252]` |
| **`N = 200,000`** | `Tiered f32 K=16` | `390.656 MiB` | `13.453 [12.822, 13.921]` | `67.3 [64.1, 69.6]` | `74 [72, 78]` |

---

## 4. Virgin Zero-Shot Benchmark — Kimia-99 (`data/kimia_geo60_v4.npz`, `9` Classes × `11` Shapes = `99`)

| Method (`Kimia-99`, LOO `Top-1..Top-10`, 9-class paired bootstrap vs `Geo60-512`) | Bytes | `Top-1 LOO` | `Recall@10` (`hits/990`) | Paired $\Delta$ (`Recall@10`, 95% CI) | Rank 1..10 Hits |
|---|---:|---:|---|---|---|
| **`Geo60-512` (`Z_240 u8`, frozen v4)** | **512 B** | **0.9697** | **0.7828** (`775/990`) | *primary* | `[96,88,91,86,88,74,75,66,60,51]` |
| `Fourier 2D int8` (`64 B i8`) | 64 B | 0.9596 | 0.7596 (`752/990`) | `+0.0232 [-0.0576,+0.1081]` (`TIE`) | `[95,89,88,87,86,78,70,68,57,34]` |
| `Geo60 v3 Flat` (`1024 B`, abl.) | 1024 B | 0.9394 | 0.7525 (`745/990`) | **`+0.0303 [+0.0051,+0.0566]` (`SIG`)** | `[93,92,89,84,80,79,69,55,56,48]` |
| `Fourier MC int8` (`128 B i8`) | 128 B | 0.9495 | 0.6727 (`666/990`) | **`+0.1101 [+0.0030,+0.2020]` (`SIG`)** | `[94,84,82,76,72,59,53,53,50,43]` |
| `PCA-32×32` (`f32`) | 4096 B | 0.9091 | 0.6374 (`631/990`) | **`+0.1455 [+0.0474,+0.2808]` (`SIG`)** | `[90,88,84,78,65,69,53,52,33,19]` |
| `Hu Moments` (stabilized `f64`) | 56 B | 0.7879 | 0.4485 (`444/990`) | **`+0.3343 [+0.1697,+0.4798]` (`SIG`)** | `[78,71,63,53,41,38,28,21,30,21]` |

---

## 5. Tier 1 & Tier 2 — MPEG-7 (`N = 1,400`), `512 B` Controls, `N = 50,000` Paired CIs & Occlusion

### 5A. MPEG-7 (`N = 1,400`, including `512 B` Byte-Matched Controls)

| Method | Bytes | Bullseye `R@40` | Paired $\Delta$ vs `Geo60-512` | `Top-1 LOO` | Paired $\Delta$ vs `Geo60-512` |
|---|---:|---:|---|---:|---|
| **`Geo60-512` (`v4`, primary)** | **512 B** | **0.6670** | *primary* | **0.9393** | *primary* |
| `Fourier 2D int8` (`64 B i8`) | 64 B | **0.7138** | `-0.0468 [-0.0836,-0.0113]` (`SIG`) | 0.9364 | `+0.0029 [-0.0150,+0.0222]` (`TIE`) |
| `Fourier 2D int8` (`512 B i8`, ctrl) | **512 B** | 0.7136 | `-0.0467 [-0.0835,-0.0115]` (`SIG`) | 0.9364 | `+0.0029 [-0.0150,+0.0222]` (`TIE`) |
| `Geo60 v3 Flat` (`1024 B`, abl.) | 1024 B | 0.6602 | `+0.0068 [-0.0015,+0.0161]` (`TIE`) | 0.9114 | **`+0.0279 [+0.0143,+0.0421]` (`SIG`)** |
| `Fourier MC int8` (`128 B i8`) | 128 B | 0.6170 | **`+0.0500 [+0.0105,+0.0886]` (`SIG`)** | 0.8707 | **`+0.0686 [+0.0414,+0.0993]` (`SIG`)** |
| `Fourier MC int8` (`512 B i8`, ctrl) | **512 B** | 0.6173 | **`+0.0497 [+0.0101,+0.0883]` (`SIG`)** | 0.8707 | **`+0.0686 [+0.0414,+0.0993]` (`SIG`)** |
| `PCA-32×32` (`f32`) | 4096 B | 0.5480 | **`+0.1190 [+0.0778,+0.1604]` (`SIG`)** | 0.8893 | **`+0.0500 [+0.0236,+0.0807]` (`SIG`)** |
| `Hu Moments` (stabilized `f64`) | 56 B | 0.3887 | **`+0.2782 [+0.2293,+0.3225]` (`SIG`)** | 0.5536 | **`+0.3857 [+0.3229,+0.4529]` (`SIG`)** |

### 5B. Real-Scale `N = 50,000` with 70-Class Paired 95% CIs (`data/pareto_50k_audit.json`)

| Contender (`1,400` MPEG-7 + `48,600` Glyph Distractors, `seed=2026`) | Bytes | `Top-1 LOO` | Paired $\Delta$ (`LOO`, 95% CI) | Bullseye `R@40` | Paired $\Delta$ (`Bullseye`, 95% CI) |
|---|---:|---:|---|---:|---|
| **`Geo60-512` (`Z_240 u8`, primary)** | **512 B** | **0.8800** | *primary* | **0.5310** | *primary* |
| `Fourier 2D int8` (`64 B i8`) | 64 B | 0.8450 | **`+0.0350 [+0.0043,+0.0686]` (`SIG`)** | 0.4722 | **`+0.0588 [+0.0187,+0.0943]` (`SIG`)** |
| `Fourier 2D int8` (`512 B i8`, ctrl) | **512 B** | 0.8421 | **`+0.0379 [+0.0064,+0.0729]` (`SIG`)** | 0.4717 | **`+0.0593 [+0.0189,+0.0946]` (`SIG`)** |
| `Geo60 v3 Flat` (`1024 B`, abl.) | 1024 B | 0.8329 | **`+0.0471 [+0.0300,+0.0679]` (`SIG`)** | 0.5099 | **`+0.0211 [+0.0131,+0.0300]` (`SIG`)** |
| `Fourier MC int8` (`128 B i8`) | 128 B | 0.7907 | **`+0.0893 [+0.0550,+0.1264]` (`SIG`)** | 0.4594 | **`+0.0715 [+0.0349,+0.1057]` (`SIG`)** |
| `Fourier MC int8` (`512 B i8`, ctrl) | **512 B** | 0.7921 | **`+0.0879 [+0.0529,+0.1264]` (`SIG`)** | 0.4591 | **`+0.0719 [+0.0352,+0.1060]` (`SIG`)** |

### 5C. Tier 1 (`36` Archetypes + `24` Held-Out) & Progressive Border Occlusion (`0% → 40%`)

- **Tier 1 (`Geo60-512` = `Geo60 v3`):** `scale_extreme = 0.9444`, `rot_arbitrary = 0.9444`, `hard_negatives = 0.8750` (`star = 0.9167`, `hole_topology = 0.8333`), `off_grid_stress = 0.9444`, `held_out_organic = 1.0000` (saturated, rule-of-three bound `~12.5%`). 100% of Tier-1 misses are `sq_solid ↔ diamond_sq`.
- **Morphological hole-closure probe:** `k = 9 px: 1.00 (0/5)` · `k = 25 px: 1.00 (0/5)` · `k = 45 px: 0.60 (2/5)` · `k = 75 px: 0.60 (2/5)`.
- **Occlusion (`0% → 40%`, `144Q/level`):** `Geo60-512`: `0.9444 / 0.7569 / 0.5347 / 0.3333 / 0.1042`; `Geo60 1024B`: `0.9444 / 0.7708 / 0.5694 / 0.2986 / 0.1458`; `FMC i8`: `0.9444 / 0.9375 (SIG) / 0.5278 (TIE) / 0.2083 (TIE) / 0.0833 (TIE)`; `F2D i8`: `0.8056 / 0.7986 / 0.3125 (SIG) / 0.1528 (SIG) / 0.0903`; `PCA-32`: `1.0000 / 0.4792 / 0.1944 (SIG) / 0.1389 (SIG) / 0.0903`; `Hu Stab`: `1.0000 / 0.1875 / 0.0972 (SIG) / 0.0833 (SIG) / 0.0486 (SIG)`.
