# Geo60 v4.0.1 (`Geo60-512`) — Deterministic Single-Plane `512 B` `Z_240` Geometric Matching

[![DOI](https://zenodo.org/badge/github/1485864885.svg)](https://doi.org/10.5281/zenodo.24899324)

**Author:** Tomás Perez Gorojovsky  
**Release:** `v4.0.1` (`Geo60-512` Pareto-Optimal Single-Plane `512 B uint8` · Virgin Zero-Shot Kimia-99 · `512 B` Byte-Matched Controls · `N=50k` Paired 95% CIs · `Flat int8 512 B` Parity)  
**License:** [MIT](LICENSE) (public verification suite, baselines, C/AVX2 & ARM NEON benchmark, SVG charts, and offline HTML5 demo) · **Proprietary encoder:** see [NOTICE.md](NOTICE.md)  
**Requirements:** Python 3.10+ · `numpy` · `opencv-python-headless` · GCC/Clang (optional, for `avx2_bandwidth_bench.c`) · **CPU-Only (Zero GPU)**

---

## When to Use `Geo60-512` vs. When Not To

> **Black-box verification scope:** This public repository audits the **discrete $\mathbb{Z}_{240}$ circular L1 metric**, the **`Plane 1` ablation (`512 B` vs `1024 B`)**, and **bit-exact (`err = 0`) SIMD/JS parity** live over pre-encoded opaque `.npz` descriptors. The proprietary shape encoder remains outside this repository (see [NOTICE.md](NOTICE.md)).

| Scenario / Workload | Recommended Method | Why (Audited Numbers) |
|---|---|---|
| **Solid silhouettes without holes or occlusion, extreme speed** | **`Fourier 2D int8` (`64 B`)** | **`1.3 ns/cmp` (`15,432 QPS` at `N=50k`, `3.05 MiB`)**, `0.7138` Bullseye / `0.9364` Top-1 LOO on MPEG-7 `N=1.4k` — *but scores **`0.0000`** on `hole_topology` and drops to `0.3125` at `20%` occlusion.* |
| **Holes + occlusion under extreme latency/size budgets** | **`Fourier MC int8` (`128 B`)** | **`2.2 ns/cmp` (`9,050 QPS`, `6.10 MiB`)**, `0.8222` on `hole_topology`, `0.9375` at `10%` occlusion and `TIE` vs `Geo60-512` at `20%–30%` — *trades `-6.9 pp` on MPEG-7 `Top-1 LOO` (`0.8707`) and `-8.9 pp` at `N=50k` (`0.7907`) for `4×` fewer bytes and `~7×` lower latency.* |
| **Scale (`N = 50,000+`), internal holes, `20%–30%` occlusion, or FPU-less / bit-exact edge hardware** | **`Geo60-512` (`512 B uint8`)** | **Pareto-optimal at scale:** `0.8800` Top-1 LOO / `0.5310` Bullseye at `N = 50,000` (`SIG` over all contenders including `512 B` byte-matched Fourier controls), `0.9697` Top-1 / `0.7828` Recall@10 virgin zero-shot on **Kimia-99**, `0.8333` on `hole_topology`, `24.4 MiB` for `50k` shapes, **`16.7 ns/cmp` (`1,196 QPS`)**, pure `uint8` (`0` floats, `0` `DIV`, `err = 0` across AVX2 / ARM NEON / JS). |
| **Pure unrotated scale matching (`0°` fixed orientation)** | `Dense 32×32 int8` (`1024 B`) | `1.0000` on `scale_extreme`, but collapses to `0.1333–0.2472` under rotation. |
| **Clean synthetic polygons (no occlusion, no real articulation)** | Stabilized `Hu Moments` (`56 B f64`) | `0.9250–1.0000` on clean polygons, but drops to `0.3887` Bullseye on MPEG-7, `0.4485` Recall@10 on Kimia-99, and **`0.0972` (`14/144`)** at `20%` occlusion. |

![Pareto Frontier: Taskset-Pinned AVX2 Latency vs Multi-Regime Accuracy](assets/pareto_frontier.svg)

---

## Why `v4.0` Dropped `Plane 1` (`v3 → v4` Ablation)

In `v3.0.0`, Geo60 used a `1024 B` Dual-Plane layout (`512 B` Plane 0 + `512 B` Plane 1). A controlled ablation across Tier 1, MPEG-7 (`N = 1,400`), `N = 50,000` distractors, and virgin zero-shot **Kimia-99** showed that **`Plane 1` provided no accuracy gain across any benchmark and degraded retrieval at scale (`N = 1,400` and `N = 50,000`)** while doubling storage:

| Benchmark | `Geo60-512` (`v4`, **`512 B`**) | `Geo60 v3 Flat` (`1024 B`) | Paired Delta (`512 B − 1024 B`, 95% CI) |
|---|---:|---:|---|
| **Virgin Zero-Shot Kimia-99 `Recall@10`** | **0.7828** (`775/990`) | 0.7525 (`745/990`) | **`+0.0303 [+0.0051, +0.0566]` (`SIG`)** |
| **MPEG-7 `N = 1,400` Top-1 LOO** | **0.9393** `[0.9150, 0.9607]` | 0.9114 `[0.8771, 0.9407]` | **`+0.0279 [+0.0143, +0.0421]` (`SIG`)** |
| **Real `N = 50,000` Top-1 LOO** | **0.8800** `[0.8486, 0.9107]` | 0.8329 | **`+0.0471 [+0.0300, +0.0679]` (`SIG`)** |
| **Real `N = 50,000` Bullseye `R@40`** | **0.5310** `[0.4757, 0.5953]` | 0.5099 | **`+0.0211 [+0.0131, +0.0300]` (`SIG`)** |
| **Tier 1 (all 5 regimes)** | `0.9444 / 0.8750 / 1.0000` | `0.9444 / 0.8750 / 1.0000` | `0.0000` (exact match) |
| **Storage & `N = 50k` AVX2 Scan** | **`24.4 MiB` · `0.836 ms` (`1,196 QPS`)** | `48.8 MiB` · `2.122 ms` (`471 QPS`) | **`2×` less RAM · `2.54×` faster** *(combines 2× fewer bytes + 32 MiB L3 residency)* |

---

## Live Demo, Writeup & 1-Command Reproduction

- **Offline HTML5 Demo (pure JS, zero CDN):** [https://tpglexos.github.io/geo60-discrete-benchmark/](https://tpglexos.github.io/geo60-discrete-benchmark/) ([index.html](index.html) / [demo.html](demo.html)) · **Writeup:** [WRITEUP.md](WRITEUP.md).

```bash
# 1. Full Tier-1 live benchmark (Tests 1–6)
pip install -r requirements.txt && python3 run_reproducible_bench.py

# 2. Standalone C/AVX2 & ARM NEON benchmark (pin to 1 core with taskset -c 0)
gcc -O3 -march=native -mavx2 -Wall -Wextra avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm
taskset -c 0 /tmp/avx2_bandwidth_bench

# 3. Tier 2 MPEG-7 CE-Shape-1 Part B (download GIFs: https://dabi.temple.edu/external/shape/MPEG7/MPEG7dataset.zip)
python3 benchmark_mpeg7.py --mpeg7-dir /path/to/MPEG7/original

# 4. Anti-leak, MPEG-7 & Kimia-99 .npz integrity & visual demo unit tests
python3 -m unittest test_public_showcase.py test_visual_demo.py -v
```

---

## Key Audited Results (`v4.0.1` — Full Tables in [VERIFIED_GEO60_AUDIT.md](VERIFIED_GEO60_AUDIT.md))

### 1. Virgin Zero-Shot Benchmark — Kimia-99 (`9` Classes × `11` Shapes = `99`, LOO `Top-1..Top-10`)

Because MPEG-7 was used to make the binary `512 B vs. 1024 B` selection, **Kimia-99** ([`data/kimia_geo60_v4.npz`](data/kimia_geo60_v4.npz), `40.4 KiB`) serves as the **virgin zero-shot test** of frozen `Geo60-512`:

| Method (`Kimia-99`, 9-class paired bootstrap 95% CI) | Bytes | `Top-1 LOO` | Paired $\Delta$ vs `Geo60-512` | `Recall@10` (`hits / 990`) | Paired $\Delta$ vs `Geo60-512` |
|---|---:|---:|---|---|---|
| **`Geo60-512` (`Z_240 u8`, frozen)** | **512 B** | **0.9697** | *primary* | **0.7828** (`775/990`) | *primary* |
| `Fourier 2D int8` (`i8`) | 64 B | 0.9596 | `+0.0101` (`TIE`) | 0.7596 (`752/990`) | `+0.0232` (`TIE`) |
| `Geo60 v3 Flat` (`1024 B`, ablation) | 1024 B | 0.9394 | `+0.0303` (`TIE`) | 0.7525 (`745/990`) | **`+0.0303` (`SIG`)** |
| `Fourier MC int8` (`i8`) | 128 B | 0.9495 | `+0.0202` (`TIE`) | 0.6727 (`666/990`) | **`+0.1101` (`SIG`)** |
| `PCA-32×32` (`f32`) | 4096 B | 0.9091 | `+0.0606` (`TIE`) | 0.6374 (`631/990`) | **`+0.1455` (`SIG`)** |
| `Hu Moments` (stabilized `f64`) | 56 B | 0.7879 | **`+0.1818` (`SIG`)** | 0.4485 (`444/990`) | **`+0.3343` (`SIG`)** |

### 2. Real-Scale `N = 50,000` & Byte-Matched `512 B` Controls (`70`-Class Paired 95% CIs)

Audited in [`data/pareto_50k_audit.json`](data/pareto_50k_audit.json) (`1,400` MPEG-7 + `48,600` real system-font glyph distractors, `seed=2026`). Scaling `Fourier 2D int8` (`64 B → 512 B`) and `Fourier MC int8` (`128 B → 512 B`) to equal `512 B` changes retrieval by `< 0.003`, confirming the gap at scale is representational rather than byte-budget alone:

| Contender (`N = 50,000`, 70-class paired 95% CI vs `Geo60-512`) | Bytes | `Top-1 LOO` | Paired $\Delta$ (`Geo60-512 − Base`) | Bullseye `R@40` | Paired $\Delta$ (`Geo60-512 − Base`) |
|---|---:|---:|---|---:|---|
| **`Geo60-512` (`Z_240 u8`, primary)** | **512 B** | **0.8800** `[.849,.911]` | *primary* | **0.5310** `[.476,.595]` | *primary* |
| `Fourier 2D int8` (`64 B i8`) | 64 B | 0.8450 | **`+0.0350 [+.004,+.069]` (`SIG`)** | 0.4722 | **`+0.0588 [+.019,+.094]` (`SIG`)** |
| `Fourier 2D int8` (`512 B i8`, ctrl) | **512 B** | 0.8421 | **`+0.0379 [+.006,+.073]` (`SIG`)** | 0.4717 | **`+0.0593 [+.019,+.095]` (`SIG`)** |
| `Geo60 v3 Flat` (`1024 B`, abl.) | 1024 B | 0.8329 | **`+0.0471 [+.030,+.068]` (`SIG`)** | 0.5099 | **`+0.0211 [+.013,+.030]` (`SIG`)** |
| `Fourier MC int8` (`128 B i8`) | 128 B | 0.7907 | **`+0.0893 [+.055,+.126]` (`SIG`)** | 0.4594 | **`+0.0715 [+.035,+.106]` (`SIG`)** |
| `Fourier MC int8` (`512 B i8`, ctrl) | **512 B** | 0.7921 | **`+0.0879 [+.053,+.126]` (`SIG`)** | 0.4591 | **`+0.0719 [+.035,+.106]` (`SIG`)** |

### 3. MPEG-7 (`N = 1,400`) & Progressive Border Occlusion (`0% → 40%`)

![MPEG-7 CE-Shape-1 Part B Benchmark](assets/mpeg7_benchmark.svg)

- **MPEG-7 (`N = 1,400`):** `Geo60-512` achieves **`0.9393` Top-1 LOO** (`TIE` vs `Fourier 2D int8` `0.9364`, `+0.0029 [-.015, +.022]`; `SIG` over `Geo60 v3 1024 B`, `PCA`, `Fourier MC 128/512 B`, and `Hu`) and **`0.6670` Bullseye `R@40`** (`-4.7 pp` `SIG` behind `Fourier 2D int8` `0.7138` on solid silhouettes; `SIG` ahead of `Fourier MC 128/512 B` `0.617`, `PCA` `0.548`, and `Hu` `0.389`).
- **Occlusion (`0% → 40%`, `144Q/level`):** At `10%`, `Fourier MC (f32/int8)` beats Geo60 (`0.9028`/`0.9375` vs `0.7569`, `SIG`). At `20%–30%`, `Geo60-512` (`0.5347`/`0.3333`) is `TIE` vs `Fourier MC (f32/int8)` (`0.5139–0.5278`/`0.2083`) and **`SIG` over `Fourier 2D (f32/int8)` (`0.3125`/`0.1528`), `PCA` (`0.1944`/`0.1389`), and `Hu` (`0.0972`/`0.0833`)**.

![Progressive Border Occlusion Curve](assets/occlusion_curve.svg)

### 4. Taskset-Pinned AVX2 Throughput (`taskset -c 0`, 5 Runs, Median `[min, max]`)

| Scale | Kernel | RAM | `ms` median `[min, max]` | `ns/cmp` | `QPS` |
|---|---|---:|---|---:|---:|
| **`N = 50,000`** (L3) | `Flat int8 64 B (F2D)` / `128 B (FMC)` | `3.1 / 6.1 MiB` | `0.065 [0.063, 0.072]` / `0.110 [0.109, 0.119]` | `1.3 / 2.2` | `15,432 / 9,050` |
| **`N = 50,000`** (L3) | **`Flat Z_240 512 B (Geo60-512)`** | **`24.4 MiB`** | **`0.836 [0.748, 0.883]`** | **`16.7`** | **`1,196`** |
| **`N = 50,000`** (L3) | `Flat int8 512 B (parity)` | `24.4 MiB` | `0.667 [0.614, 0.744]` | `13.3` | `1,499` |
| **`N = 50,000`** (DRAM) | `Tiered f32 K=16` (`2048+2048 B`) | `97.7 MiB` | `3.283 [3.122, 3.632]` | `65.7` | `305` |
| **`N = 200,000`** (L3) | `Flat int8 64 B (F2D)` / `128 B (FMC)` | `12.2 / 24.4 MiB` | `0.269 [0.262, 0.279]` / `0.592 [0.563, 0.685]` | `1.3 / 3.0` | `3,724 / 1,689` |
| **`N = 200,000`** (DRAM) | **`Flat Z_240 512 B (Geo60-512)`** | **`97.7 MiB`** | **`4.465 [4.308, 4.760]`** | **`22.3`** | **`224`** |
| **`N = 200,000`** (DRAM) | `Flat int8 512 B (parity)` | `97.7 MiB` | `4.166 [4.094, 4.268]` | `20.8` | `240` |
| **`N = 200,000`** (DRAM) | `Tiered f32 K=16` (`2048+2048 B`) | `390.7 MiB` | `13.453 [12.822, 13.921]` | `67.3` | `74` |

*(Direct flat `512 B` comparison: `Flat Z_240 512 B` and `Flat int8 512 B` reach **DRAM bandwidth parity** at `N = 200,000` (`4.47 ms` vs `4.17 ms`), with `~20%` arithmetic overhead inside L3 at `N = 50,000`. Given `~15%–20%` run-to-run dispersion, ratios `< 1.2×` are not operationally distinguishable.)*

---

## Methodological & Statistical Notes

1. **Zero-shot honesty:** MPEG-7 was used to make the binary `512 B vs. 1024 B` architecture selection; **Kimia-99** (`data/kimia_geo60_v4.npz`) is the virgin zero-shot test of frozen `Geo60-512` (encoder frozen in `v3.0.0`, DOI [`10.5281/zenodo.24899324`](https://doi.org/10.5281/zenodo.24899324)).
2. **MPEG-7 literature context:** Elastic/DP shape matchers (CSS, Shape Context, IDSC + DP) reach `~75%–85%` Bullseye at `ms/pair` non-metric alignment (`~10^5×` slower than `ns/pair` fixed-vector SIMD scans).
3. **QPS scope:** All QPS figures measure pure **matching/search throughput over offline pre-indexed catalogs** (1 live mask encode vs. `N` catalog comparisons).
4. **`N = 50,000` distractors & reproducibility:** System-font glyph distractors have high hole density (favorable to hole-aware descriptors) and depend on locally installed fonts. Full 50k descriptor archives (~50 MB) are omitted due to GitHub's `25 MB` file limit and can be hosted on Zenodo for external verification; audited 70-class CIs are in [`data/pareto_50k_audit.json`](data/pareto_50k_audit.json).
5. **Statistical power & Tier-1 ceiling:** `held_out_organic` (`24` clusters, `0` errors) is saturated (rule-of-three upper error bound `~12.5%`); `TIE` on `36` clusters indicates no detectable difference at this sample size, not strict equivalence. 100% of Geo60 misses in Tier 1 (`34/36 = 0.9444`) are `sq_solid ↔ diamond_sq`.

Full tables and all `SHA-256` digests are published in [VERIFIED_GEO60_AUDIT.md](VERIFIED_GEO60_AUDIT.md).
