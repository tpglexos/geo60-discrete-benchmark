# Geo60 v4.0.0 (`Geo60-512`) — Deterministic Single-Plane `512 B` `Z_240` Geometric Matching

[![DOI](https://zenodo.org/badge/github/1485864885.svg)](https://doi.org/10.5281/zenodo.24899324)

**Author:** Tomás Perez Gorojovsky  
**Release:** `v4.0.0` (`Geo60-512` Single-Plane `512 B uint8` · `Plane 1` Ablation `v3 → v4` · Real `N=50,000` Pareto Leader · `taskset -c 0` 5-Run Medians)  
**License:** [MIT](LICENSE) (public verification suite, baselines, C/AVX2 & ARM NEON benchmark, SVG charts, and offline HTML5 demo) · **Proprietary encoder:** see [NOTICE.md](NOTICE.md)  
**Requirements:** Python 3.10+ · `numpy` · `opencv-python-headless` · GCC/Clang (optional, for `avx2_bandwidth_bench.c`) · **CPU-Only (Zero GPU)**

---

## When to Use `Geo60-512` vs. When Not To

> **Black-box verification scope:** This public repository audits the **discrete $\mathbb{Z}_{240}$ circular L1 metric**, the **`Plane 1` ablation (`512 B` vs `1024 B`)**, and **bit-exact (`err = 0`) SIMD/JS parity** live over pre-encoded opaque `.npz` descriptors. The proprietary shape encoder remains outside this repository (see [NOTICE.md](NOTICE.md)).

| Scenario / Workload | Recommended Method | Why (Audited Numbers) |
|---|---|---|
| **Solid silhouettes without holes or occlusion, extreme speed** | **`Fourier 2D int8` (`64 B`)** | **`1.5 ns/cmp` (`13,729 QPS` at `N=50k`, `3.05 MiB`)**, `0.7138` Bullseye / `0.9364` Top-1 LOO on MPEG-7 `N=1.4k` — *but scores **`0.0000`** on `hole_topology` and drops to `0.3125` at `20%` occlusion.* |
| **Scale (`N = 50,000+`), internal holes, `20%–30%` occlusion, or FPU-less / bit-exact edge hardware** | **`Geo60-512` (`512 B uint8`)** | **Leads all contenders at `N = 50,000`** (**`0.8800` Top-1 LOO / `0.5310` Bullseye**), ties/edges `Fourier 2D` in MPEG-7 `Top-1 LOO` (**`0.9393`**), handles holes (**`0.8333`**), `24.4 MiB` for `50,000` shapes, **`18.0 ns/cmp` (`1,114 QPS`)**, pure `uint8` (`0` floats, `0` `DIV`, `err = 0` across x86 AVX2 / ARM NEON / JS). |
| **Pure unrotated scale matching (`0°` fixed orientation)** | `Dense 32×32 int8` (`1024 B`) | `1.0000` on `scale_extreme`, but collapses to `0.1333–0.2472` under rotation. |
| **Clean synthetic polygons (no occlusion, no real articulation)** | Stabilized `Hu Moments` (`56 B f64`) | `0.9250–1.0000` on clean polygons, but collapses on MPEG-7 (`0.3887` Bullseye / `0.5536` Top-1 LOO) and at `20%` occlusion (**`0.0972`**, `14/144`). |

![Pareto Frontier: Taskset-Pinned AVX2 Latency vs Multi-Regime Accuracy](assets/pareto_frontier.svg)

---

## Why `v4.0.0` Dropped `Plane 1` (`v3 → v4` Ablation)

In `v3.0.0`, Geo60 used a `1024 B` Dual-Plane layout (`512 B` Plane 0 + `512 B` Plane 1). A controlled ablation across Tier 1, MPEG-7 (`N = 1,400`), `N = 50,000` distractors, and `0%–40%` occlusion showed that **`Plane 1` added high-frequency noise on articulated real shapes while doubling RAM/disk**:

| Benchmark | `Geo60-512` (`v4.0.0`, **`512 B`**) | `Geo60 v3 Flat` (`1024 B`) | Delta (`512 B − 1024 B`) |
|---|---:|---:|---|
| **MPEG-7 `N = 1,400` Top-1 LOO** | **0.9393** `[0.9150, 0.9607]` | 0.9114 `[0.8771, 0.9407]` | **`+0.0279 [+0.0143, +0.0421]` (`SIG`)** |
| **MPEG-7 `N = 1,400` Bullseye `R@40`** | **0.6670** `[0.6115, 0.7228]` | 0.6602 `[0.6031, 0.7179]` | `+0.0068 [-0.0015, +0.0161]` (`TIE`) |
| **Real `N = 50,000` Top-1 LOO** | **0.8800** | 0.8329 | **`+0.0471`** |
| **Real `N = 50,000` Bullseye `R@40`** | **0.5310** | 0.5099 | **`+0.0211`** |
| **Tier 1 (all 5 regimes)** | `0.9444 / 0.8750 / 1.0000` | `0.9444 / 0.8750 / 1.0000` | `0.0000` (exact match) |
| **Storage & `N = 50k` AVX2 Scan** | **`24.4 MiB` · `0.898 ms` (`1,114 QPS`)** | `48.8 MiB` · `2.210 ms` (`452 QPS`) | **`2.0×` less RAM · `2.46×` faster · 0 second stage** |

*(Both `512 B` and `1024 B` are evaluated live from `data/mpeg7_geo60_v3.npz` in `benchmark_mpeg7.py` so this ablation remains 100% reproducible from a single archive.)*

---

## Live Demo, Writeup & 1-Command Reproduction

- **Offline HTML5 Demo (pure JS, zero CDN):** [https://tpglexos.github.io/geo60-discrete-benchmark/](https://tpglexos.github.io/geo60-discrete-benchmark/) ([index.html](index.html) / [demo.html](demo.html)) · **Writeup:** [WRITEUP.md](WRITEUP.md).

```bash
# 1. Full Tier-1 live benchmark (Tests 1–6: paired cluster bootstrap, failure analysis, Recall@1/2/4/8/16)
pip install -r requirements.txt && python3 run_reproducible_bench.py

# 2. Standalone C/AVX2 & ARM NEON benchmark (pin to 1 core with taskset -c 0)
gcc -O3 -march=native -mavx2 -Wall -Wextra avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm
taskset -c 0 /tmp/avx2_bandwidth_bench

# 3. Tier 2 MPEG-7 CE-Shape-1 Part B (download GIFs: https://dabi.temple.edu/external/shape/MPEG7/MPEG7dataset.zip)
python3 benchmark_mpeg7.py --mpeg7-dir /path/to/MPEG7/original

# 4. Anti-leak, MPEG-7 .npz integrity & visual demo unit tests
python3 -m unittest test_public_showcase.py test_visual_demo.py -v
```

---

## Key Audited Results (`v4.0.0` — Full Tables in [VERIFIED_GEO60_AUDIT.md](VERIFIED_GEO60_AUDIT.md))

### 1. Real-Scale Accuracy at `N = 50,000` (`1,400` MPEG-7 + `48,600` Real Glyph Distractors)

Audited in [`data/pareto_50k_audit.json`](data/pareto_50k_audit.json) (deterministic OpenCV fallback generator in [`generate_distractors_50k.py`](generate_distractors_50k.py)):

| Contender (`N = 50,000`, `seed = 2026`) | Bytes | `Top-1 LOO` | Bullseye `R@40` | `N=50k` AVX2 Median (`ns/cmp`) |
|---|---:|---:|---:|---:|
| **`Geo60-512` (`Z_240 u8`, `v4.0.0` primary)** | **512 B** | **0.8800** | **0.5310** | **18.0 ns** (`1,114 QPS`) |
| `Fourier 2D Contour int8` (`i8`) | **64 B** | 0.8450 | 0.4722 | **1.5 ns** (`13,729 QPS`) |
| `Geo60 v3 Tiered K=16` (`512+512 B`) | 1024 B | 0.8407 | *N/A (`K<40`)* | 20.9 ns (`957 QPS`) |
| `Geo60 v3 Flat` (`1024 B`, ablation ref) | 1024 B | 0.8329 | 0.5099 | 44.2 ns (`452 QPS`) |
| `Fourier Multi-Contour int8` (`i8`) | **128 B** | 0.7907 | 0.4594 | **2.5 ns** (`8,124 QPS`) |
| `Fourier Multi-Contour f32` (`f32`) | 512 B | 0.7900 | 0.4605 | — |

### 2. Zero-Shot MPEG-7 CE-Shape-1 Part B (`N = 1,400` · 70-Class Cluster Bootstrap 95% CIs)

![MPEG-7 CE-Shape-1 Part B Benchmark](assets/mpeg7_benchmark.svg)

| Method (`N = 1,400`) | Bytes | Bullseye `R@40` (95% CI) | Paired $\Delta$ vs `Geo60-512` | `Top-1 LOO` (95% CI) | Paired $\Delta$ vs `Geo60-512` |
|---|---:|---|---|---|---|
| **`Geo60-512` (`Z_240 u8`, primary)** | **512 B** | **0.6670** `[0.6115, 0.7228]` | *primary* | **0.9393** `[0.9150, 0.9607]` | *primary* |
| `Fourier 2D Contour int8` (`i8`) | **64 B** | **0.7138** `[0.6636, 0.7666]` | `-0.0468` (`SIG`) | 0.9364 `[0.9079, 0.9621]` | `+0.0029` (`TIE`) |
| `Fourier 2D Contour` (`f32`) | 256 B | 0.7136 `[0.6635, 0.7655]` | `-0.0466` (`SIG`) | 0.9350 `[0.9064, 0.9614]` | `+0.0043` (`TIE`) |
| `Geo60 v3 Flat` (`1024 B`, ablation) | 1024 B | 0.6602 `[0.6031, 0.7179]` | `+0.0068` (`TIE`) | 0.9114 `[0.8771, 0.9407]` | **`+0.0279` (`SIG`)** |
| `PCA-32×32` (`f32`) | 4096 B | 0.5480 `[0.4858, 0.6167]` | **`+0.1190` (`SIG`)** | 0.8893 `[0.8486, 0.9243]` | **`+0.0500` (`SIG`)** |
| `Fourier MC int8` (`i8`) | **128 B** | 0.6170 `[0.5521, 0.6886]` | **`+0.0500` (`SIG`)** | 0.8707 `[0.8329, 0.9050]` | **`+0.0686` (`SIG`)** |
| `Fourier MC f32` (`f32`) | 512 B | 0.6176 `[0.5521, 0.6883]` | **`+0.0494` (`SIG`)** | 0.8693 `[0.8321, 0.9050]` | **`+0.0700` (`SIG`)** |
| `Hu Moments` (stabilized `f64`) | 56 B | 0.3887 `[0.3431, 0.4343]` | **`+0.2782` (`SIG`)** | 0.5536 `[0.4793, 0.6193]` | **`+0.3857` (`SIG`)** |

### 3. Progressive Border Occlusion (`0% → 40%` · 36 Clusters × 4 Sides = `144` Queries/Level)

![Progressive Border Occlusion Curve](assets/occlusion_curve.svg)

At `10%` occlusion, `Fourier MC (f32/int8)` significantly beats Geo60 (`0.9028`/`0.9375` vs `0.7569`, `SIG`). At `20%–30%` occlusion, **`Geo60-512` (`0.5347` / `0.3333`) and `Geo60 1024 B` (`0.5694` / `0.2986`) are statistically comparable (`TIE`) to each other and to `Fourier MC (f32/int8)`, while significantly outperforming `Fourier 2D (f32/int8)` (`0.3125`/`0.1528`), `PCA-32×32` (`0.1944`/`0.1389`), and stabilized `Hu Moments` (`0.0972`/`0.0833`, `SIG`)**.

### 4. Taskset-Pinned AVX2 Throughput (`taskset -c 0`, 5 Independent Runs, Median `[min, max]`)

![L1 LUT & AVX2 Throughput](assets/l1_lut_speedup.svg)

| Scale | Kernel | RAM Activa | `ms` median `[min, max]` | `ns/cmp` median | `QPS` median |
|---|---|---:|---|---:|---:|
| **`N = 50,000`** (L3) | `Flat int8 64 B (F2D)` | `3.052 MiB` | `0.073 [0.068, 0.099]` | `1.5 ns` | `13,729` |
| **`N = 50,000`** (L3) | `Flat int8 128 B (FMC)` | `6.104 MiB` | `0.123 [0.117, 0.152]` | `2.5 ns` | `8,124` |
| **`N = 50,000`** (L3) | **`Flat Z_240 512 B (Geo60-512)`** | **`24.414 MiB`** | **`0.898 [0.865, 1.073]`** | **`18.0 ns`** | **`1,114`** |
| **`N = 50,000`** (L3) | `Tiered Z_240 K=16` / `int8 K=16` | `24.422 MiB` | `1.045 [0.929, 1.236]` / `0.841 [0.792, 1.033]` | `20.9 / 16.8 ns` | `957 / 1,189` |
| **`N = 50,000`** (DRAM) | `Tiered f32 K=16` (`2048+2048 B`) | `97.688 MiB` | `3.477 [3.375, 3.699]` | `69.5 ns` | `288` |
| **`N = 200,000`** (L3) | `Flat int8 64 B (F2D)` / `128 B (FMC)` | `12.2 / 24.4 MiB` | `0.296 [0.292, 0.301]` / `0.671 [0.616, 0.688]` | `1.5 / 3.4 ns` | `3,376 / 1,490` |
| **`N = 200,000`** (DRAM) | **`Flat Z_240 512 B (Geo60-512)`** | **`97.656 MiB`** | **`4.546 [4.505, 4.589]`** | **`22.7 ns`** | **`220`** |
| **`N = 200,000`** (DRAM) | `Tiered Z_240 K=16` / `int8 K=16` | `97.664 MiB` | `4.548 [4.387, 5.214]` / `4.208 [4.089, 4.215]` | `22.7 / 21.0 ns` | `220 / 238` |
| **`N = 200,000`** (DRAM) | `Tiered f32 K=16` (`2048+2048 B`) | `390.656 MiB` | `13.657 [13.288, 14.833]` | `68.3 ns` | `73` |

*(At equal byte width, `Z_240` circular L1 achieves **bandwidth parity** with `AVX2 int8` dot product and sustains **`~3.0×–3.9×`** higher throughput than `float32` by streaming 4× fewer bytes.)*

---

## Methodological & Statistical Notes

1. **Zero-shot MPEG-7 evaluation:** The encoder (`v3.0.0`, DOI [`10.5281/zenodo.24899324`](https://doi.org/10.5281/zenodo.24899324)) was frozen prior to downloading MPEG-7; zero tuning was performed on MPEG-7 classes.
2. **MPEG-7 literature context:** Elastic/DP shape matchers (CSS, Shape Context, IDSC + DP) reach `~75%–85%` Bullseye at `ms/pair` non-metric alignment (`~10^5×` slower than `ns/pair` fixed-vector SIMD scans).
3. **QPS scope:** All QPS figures measure pure **matching/search throughput over offline pre-indexed catalogs** (1 live mask encode vs. `N` catalog comparisons).
4. **`N = 50,000` reproducibility:** Distractor silhouettes depend on locally installed system fonts, and the ~50 MB distractor `.npz` is omitted to stay well under GitHub's `25 MB` file limit; audited metrics are published in [`data/pareto_50k_audit.json`](data/pareto_50k_audit.json) alongside the deterministic OpenCV generator [`generate_distractors_50k.py`](generate_distractors_50k.py).
5. **Statistical power & Tier-1 ceiling:** `held_out_organic` (`24` clusters, `0` errors) is saturated (rule-of-three upper error bound `~12.5%`); `TIE` on `36` clusters indicates no detectable difference at this sample size, not strict equivalence. 100% of Geo60 misses in Tier 1 (`34/36 = 0.9444`) are `sq_solid ↔ diamond_sq` (exact `45°` rotational equivalence of a square).

![Invariance Comparison](assets/invariance_comparison.svg)

Full Tier-1 tables, morphological hole-closure probe (`k = 9..75 px`), $\mathbb{Z}[\zeta_{12}]$ drift proofs, and all `SHA-256` digests are published in [VERIFIED_GEO60_AUDIT.md](VERIFIED_GEO60_AUDIT.md).
