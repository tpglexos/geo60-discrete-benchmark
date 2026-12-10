# Geo60 v4.1 (`Geo60-512`) — Deterministic Single-Plane `512 B` $\mathbb{Z}_{240}$ Geometric Matching

[![Concept DOI](https://zenodo.org/badge/github/1485864885.svg)](https://doi.org/10.5281/zenodo.24899324)  
**Concept DOI (all versions):** [`10.5281/zenodo.24899324`](https://doi.org/10.5281/zenodo.24899324) · **Version `v4.1` DOI:** `[PENDING_ZENODO_V4_1_VERSION_DOI]` *(to be minted upon `v4.1` release tag)*

**Author:** Tomás Perez Gorojovsky  
**Release:** `v4.1` (Methodological Hardening: Hole-Free `N=50k` Distractors · Informative `512 B` Controls (`Zernike MS int8`, `Fourier MS-Weighted int8`) · Holm-Bonferroni Family-Wise Correction · Geo60 `128 B / 256 B / 512 B` Size Curve · Single-Core CPU Encoder Latency & Blackbox SHA-256 Anchor)  
**License:** [MIT](LICENSE) (public verification suite, baselines, C/AVX2 & ARM NEON benchmark, SVG charts, and offline HTML5 demo) · **Proprietary encoder:** see [NOTICE.md](NOTICE.md)  
**Requirements:** Python 3.10+ · `numpy` · `opencv-python-headless` · GCC/Clang (optional, for `avx2_bandwidth_bench.c`) · **CPU-Only (Zero GPU)**

---

## When to Use `Geo60-512` vs. When Not To

> **Black-box verification scope:** This public repository audits the **discrete $\mathbb{Z}_{240}$ circular L1 metric**, the **`128 B / 256 B / 512 B / 1024 B` size & Plane-1 ablations**, and **bit-exact (`err = 0`) SIMD/JS parity** live over pre-encoded opaque `.npz` descriptors. The proprietary shape encoder remains outside this repository (see [NOTICE.md](NOTICE.md)), anchored below via its frozen `v4.1` SHA-256 digest.
>
> **Integer-matching niche clarification:** Deterministic integer matching (`int8` L1 / dot-product SIMD with `0` runtime floats in search) is **not exclusive to Geo60** — `Fourier int8` and `Zernike int8` support exact `int8` L1/dot-product matching as well. `Geo60-512`'s specific niche is combining **hole-aware geometric/topological encoding (`1.410 ms/shape` on 1 CPU core, `1.61×` faster to encode than `Zernike MS 512 B`)** with a compact **`512 B` (`256 B` strided) $\mathbb{Z}_{240}$ `uint8` representation** that runs in L1d/L3 cache with `0` `DIV` and `err = 0` across AVX2 / ARM NEON / JS.

| Scenario / Workload | Recommended Method | Why (Audited `v4.1` Numbers, Holm-Bonferroni Corrected) |
|---|---|---|
| **Best overall fixed-vector accuracy at `512 B int8` (`N = 1.4k` and `N = 50k`, standard or hole-free)** | **`Zernike Multi-Scale int8 L1` (`512 B`)** | **Dominates accuracy at equal `512 B`:** `0.7476` Bullseye / `0.9507` Top-1 LOO on MPEG-7 (`SIG (Holm)` ahead of `Geo60-512` in Bullseye), `0.9043 / 0.6056` at `N=50k` standard (`SIG (Holm)`), `0.8864 / 0.5467` at `N=50k` hole-free (`SIG (Holm)`), and `0.9798 / 0.8141` on Kimia-99 (`TIE`) — *costs `1.61×` higher CPU encoding latency (`2.275 ms` vs `1.410 ms` per shape).* |
| **Solid silhouettes without holes or occlusion, extreme scan speed** | **`Fourier 2D int8` (`64 B`)** | **`1.3 ns/cmp` (`15,432 QPS` at `N=50k`, `3.05 MiB`)**, `0.309 ms` encode, statistical **`TIE`** vs `Geo60-512` at `N=50k` **hole-free** (`0.8479 / 0.4931` vs `0.8536 / 0.4994`, `p_holm = 1.000`) — *but scores **`0.0000`** on `hole_topology` and drops to `0.3125` at `20%` occlusion.* |
| **Partial border occlusion (`>= 10%`) — DO NOT rely on `Geo60-512` alone** | **`Fourier MC int8` (`128 B`)** | **Explicit `Geo60-512` failure regime:** at `10%` border occlusion, `Geo60-512` drops from `0.9444` (Tier 1) / `0.9697` (Kimia-99) to **`0.7569` (`~0.76`)**, losing significantly to `Fourier MC int8` (`0.9375`, `SIG`). At `20%–30%`, `Geo60-512` (`0.5347 / 0.3333`) ties `Fourier MC int8` (`0.5278 / 0.2083`) while beating `Fourier 2D`, `PCA`, and `Hu`. |
| **Scale (`N = 50,000+`) with hole-bearing distractors + fast CPU encoding (`1.41 ms`) + compact `256–512 B` $\mathbb{Z}_{240}$ representation** | **`Geo60-512` (`512 B`) / `Geo60-256` (`256 B`)** | Competitive accuracy across regimes (`0.8800 / 0.5310` at `N=50k` standard: `SIG (Holm)` over `Fourier MC`, `Geo60 v3 1024 B`, and `Fourier 2D` Bullseye; `MOD (unadj.)` over `Fourier 2D` LOO; `TIE` vs `Fourier 2D` under **hole-free** distractors; `TIE` vs best baselines on **Kimia-99**), **`1.410 ms` 1-core encode**, **`16.7 ns/cmp` (`1,196 QPS` scan-only at `N=50k`, `24.4 MiB`)**, pure $\mathbb{Z}_{240}$ `uint8` (`0` `DIV`, `err = 0`). `Geo60-256` (`12.2 MiB`) ties `Geo60-512` in Top-1 LOO across all 4 benchmarks. |
| **Pure unrotated scale matching (`0°` fixed orientation)** | `Dense 32×32 int8` (`1024 B`) | `1.0000` on `scale_extreme`, but collapses to `0.1333–0.2472` under rotation. |
| **Clean synthetic polygons (no occlusion, no real articulation)** | Stabilized `Hu Moments` (`56 B f64`) | `0.058 ms` encode, `0.9250–1.0000` on clean polygons, but drops to `0.3887` Bullseye on MPEG-7, `0.4485` Recall@10 on Kimia-99, and **`0.0972`** at `20%` occlusion. |

*(Positioning note vs. `v4.0.1`: We drop the unqualified `"Pareto-Optimal"` headline. On `v4.1` informative `512 B` controls, **`Zernike Multi-Scale int8 (512 B)`** achieves higher retrieval accuracy at equal `512 B` across MPEG-7 and `N=50k` (both standard and hole-free). `Geo60-512`'s practical trade-off is faster single-core encoding (`1.410 ms` vs `2.275 ms`), competitive zero-shot accuracy on Kimia-99, and strong `N=50k` scale retention over `Fourier MC` and `Geo60 v3 1024 B` — with the `N=50k` gap over `Fourier 2D` concentrated in catalogs whose distractors contain holes.)*

![Pareto Frontier: Taskset-Pinned AVX2 Latency vs Multi-Regime Accuracy](assets/pareto_frontier.svg)

---

## 1. Real-Scale `N = 50,000`: Standard vs. Strict Hole-Free (`euler_number == 1`) Distractors

Audited in [`data/pareto_50k_v41_audit.json`](data/pareto_50k_v41_audit.json) and [`data/pareto_50k_v41_comparison.csv`](data/pareto_50k_v41_comparison.csv) (`1,400` MPEG-7 queries searched LOO against `N = 50,000`, `seed = 2026`, `70`-class paired cluster bootstrap with **`10,000` resamples** and **Holm-Bonferroni step-down correction**, family size `m = 9`, $\alpha = 0.05$).

- **Condition A — Standard Glyph Distractors:** `48,600` distractors from `6,000` base system-font glyphs; **`49.36%` (`23,988/48,600`) contain $\ge 1$ internal hole** (favorable to hole-aware descriptors).
- **Condition B — Strict Hole-Free Distractors (`euler_number == 1`):** `48,600` distractors built exclusively from `2,214` single-component `0`-hole base glyphs with solid contour filling enforced on all warps; **`0.00%` (`0/48,600`) contain holes (`100.00%` verified `euler_number == 1`)**.

### Condition A: `N = 50,000` Standard Glyph Distractors (`49.36%` with holes, Holm-Bonferroni `m = 9`)

| Contender (`N = 50,000` Standard) | Bytes | `Top-1 LOO` | $\Delta$ (`Geo60-512 − Base`) | `p_holm` / Verdict | Bullseye `R@40` | $\Delta$ (`Geo60-512 − Base`) | `p_holm` / Verdict |
|---|---:|---:|---:|---|---:|---:|---|
| **`Geo60-512` (`Z_240 u8`, primary)** | **512 B** | **0.8800** | *primary* | *primary* | **0.5310** | *primary* | *primary* |
| `Geo60-256` (`strided ::2`, size sweep) | 256 B | 0.8736 | `+0.0064` | `0.3420` (`TIE`) | 0.5242 | `+0.0067` | `0.0018` (`SIG (Holm)`) |
| `Geo60-128` (`strided ::4`, size sweep) | 128 B | 0.8507 | `+0.0293` | `0.0018` (`SIG (Holm)`) | 0.5021 | `+0.0289` | `0.0018` (`SIG (Holm)`) |
| `Geo60 v3 Flat` (`1024 B`, ablation) | 1024 B | 0.8329 | `+0.0471` | `0.0018` (`SIG (Holm)`) | 0.5099 | `+0.0211` | `0.0018` (`SIG (Holm)`) |
| **`Zernike Multi-Scale int8 L1` (inf. ctrl)** | **512 B** | **0.9043** | **`-0.0243`** | **`0.0130` (`SIG (Holm)` — Base wins)** | **0.6056** | **`-0.0746`** | **`0.0018` (`SIG (Holm)` — Base wins)** |
| `Fourier MS-Weighted int8 L1` (inf. ctrl) | **512 B** | 0.8914 | `-0.0114` | `0.3420` (`TIE`) | 0.5665 | `-0.0355` | `0.0220` (`SIG (Holm, border CI)`) |
| `Fourier 2D int8` (`64 B i8`) | 64 B | 0.8450 | `+0.0350` | `0.1098` (**`MOD (unadj.)`**) | 0.4722 | `+0.0588` | `0.0066` (`SIG (Holm)`) |
| `Fourier 2D int8` (`512 B` naive ctrl) | 512 B | 0.8421 | `+0.0379` | `0.1096` (**`MOD (unadj.)`**) | 0.4718 | `+0.0592` | `0.0066` (`SIG (Holm)`) |
| `Fourier MC int8` (`128 B i8`) | 128 B | 0.7907 | `+0.0893` | `0.0018` (`SIG (Holm)`) | 0.4594 | `+0.0715` | `0.0018` (`SIG (Holm)`) |
| `Fourier MC int8` (`512 B` naive ctrl) | 512 B | 0.7850 | `+0.0950` | `0.0018` (`SIG (Holm)`) | 0.4627 | `+0.0683` | `0.0018` (`SIG (Holm)`) |

### Condition B: `N = 50,000` Strict Hole-Free Distractors (`0.00%` holes, `48,600/48,600 euler == 1`, Holm-Bonferroni `m = 9`)

| Contender (`N = 50,000` Hole-Free) | Bytes | `Top-1 LOO` | $\Delta$ (`Geo60-512 − Base`) | `p_holm` / Verdict | Bullseye `R@40` | $\Delta$ (`Geo60-512 − Base`) | `p_holm` / Verdict |
|---|---:|---:|---:|---|---:|---:|---|
| **`Geo60-512` (`Z_240 u8`, primary)** | **512 B** | **0.8536** | *primary* | *primary* | **0.4994** | *primary* | *primary* |
| `Geo60-256` (`strided ::2`, size sweep) | 256 B | 0.8493 | `+0.0043` | `1.0000` (`TIE`) | 0.4915 | `+0.0079` | `0.0018` (`SIG (Holm)`) |
| `Geo60-128` (`strided ::4`, size sweep) | 128 B | 0.8257 | `+0.0279` | `0.0018` (`SIG (Holm)`) | 0.4685 | `+0.0309` | `0.0018` (`SIG (Holm)`) |
| `Geo60 v3 Flat` (`1024 B`, ablation) | 1024 B | 0.8021 | `+0.0514` | `0.0018` (`SIG (Holm)`) | 0.4722 | `+0.0272` | `0.0018` (`SIG (Holm)`) |
| **`Zernike Multi-Scale int8 L1` (inf. ctrl)** | **512 B** | **0.8864** | **`-0.0329`** | **`0.0030` (`SIG (Holm)` — Base wins)** | **0.5467** | **`-0.0473`** | **`0.0108` (`SIG (Holm)` — Base wins)** |
| `Fourier MS-Weighted int8 L1` (inf. ctrl) | **512 B** | 0.8686 | `-0.0150` | `0.8247` (`TIE`) | 0.5396 | `-0.0402` | `0.0690` (`MOD (unadj.)`) |
| `Fourier 2D int8` (`64 B i8`) | 64 B | 0.8479 | `+0.0057` | **`1.0000` (`TIE`)** | 0.4931 | `+0.0062` | **`1.0000` (`TIE`)** |
| `Fourier 2D int8` (`512 B` naive ctrl) | 512 B | 0.8479 | `+0.0057` | **`1.0000` (`TIE`)** | 0.4926 | `+0.0068` | **`1.0000` (`TIE`)** |
| `Fourier MC int8` (`128 B i8`) | 128 B | 0.7771 | `+0.0764` | `0.0018` (`SIG (Holm)`) | 0.4493 | `+0.0501` | `0.0110` (`SIG (Holm)`) |
| `Fourier MC int8` (`512 B` naive ctrl) | 512 B | 0.7650 | `+0.0886` | `0.0018` (`SIG (Holm)`) | 0.4492 | `+0.0502` | `0.0120` (`SIG (Holm)`) |

**Key takeaway from the Hole-Free ablation:** Removing internal holes from distractors (`49.36% → 0.00%`) lowers `Geo60-512` by `-2.64 pp` LOO (`0.8800 → 0.8536`) and `-3.16 pp` Bullseye (`0.5310 → 0.4994`), while `Fourier 2D int8` rises (`0.8450 → 0.8479` LOO; `0.4722 → 0.4931` Bullseye). Consequently, **the `v4.0.1` scale advantage of `Geo60-512` over `Fourier 2D int8` disappears into a statistical `TIE` (`+0.57 pp` LOO, `+0.62 pp` Bullseye, `p_holm = 1.0000`) when distractors are strictly hole-free**, whereas `Geo60-512`'s advantage over `Fourier MC int8` (`+7.64 pp` LOO / `+5.01 pp` Bullseye, `SIG (Holm)`) and `Geo60 v3 1024 B` (`+5.14 pp` / `+2.72 pp`, `SIG (Holm)`) persists.

---

## 2. How the `512 B` Controls Were Constructed & Geo60 Size-vs-Accuracy Curve

### Explicit Construction of All Four `512 B int8` Controls (in `run_reproducible_bench.py`)
1. **Naive `v4.0.1` controls (retained for transparency — spend extra bytes on high-frequency noise):**
   - `Fourier 2D int8 (512 B naive ctrl)`: expands `±32` harmonics (`64 B`) to `±256` harmonics over `1,024` contour samples (`_fourier_2d_512b_naive_int8_vec`). Harmonics `k = 33..256` encode mostly pixel-staircase quantization noise, explaining why accuracy shifts by `< 0.003`.
   - `Fourier MC int8 (512 B naive ctrl)`: expands `±32` outer / `±24` hole / `16` topo (`128 B`) to `±128` outer / `±112` hole / `32` topo (`_fourier_mc_512b_naive_int8_vec`), again spending `384 B` on noisy high frequencies.
2. **Informative `v4.1` controls (spend all `512 B` on genuine low/mid-frequency geometric signal):**
   - **`Zernike Multi-Scale int8 L1 (512 B)` (`_zernike_512b_int8_vec`):** orthogonal Zernike moment magnitudes $|Z_{n,m}|$ up to order $n = 24$ (`169` rotation-invariant region/hole-aware moments on a `64×64` $R_g$-normalized unit disk) across 3 complementary channels (binary disk, Gaussian-smoothed disk, normalized Euclidean distance transform = `507 B`) + `5` global topology/shape invariants (hole count, hole area ratio, solidity, circularity, eccentricity) = exact `512 B int8`, matched via exact integer `int8` L1 distance.
   - **`Fourier MS-Weighted int8 L1 (512 B)` (`_fourier_ms_weighted_512b_int8_vec`):** `4` smoothing scales (`k = 0, 5, 11, 21 px` on `128×128`) × `±32` low-frequency harmonics weighted by $w_k = 1 / (1 + 0.12(k-1))$ (`256 B`) + hole-aware `Fourier MC` block (`128 B`) + `64`-bin concentric radial occupancy & `64`-bin interior distance-transform profiles (`128 B`) = exact `512 B int8`, matched via exact integer `int8` L1 distance.

### Geo60 Opaque Size-vs-Accuracy Curve (Zero Encoder Changes)
Evaluated by strided sub-sampling of frozen `Geo60-512` descriptors (`::4` → `128 B`, `::2` → `256 B`, full `512 B`, plus `v3` `1024 B`):

| Geo60 Variant | Bytes (`50k` RAM) | MPEG-7 `LOO / Bull` | Kimia-99 `Top-1 / R@10` | `N=50k` Std `LOO / Bull` | `N=50k` Hole-Free `LOO / Bull` |
|---|---:|---:|---:|---:|---:|
| `Geo60-128` (`::4`) | `128 B` (`6.1 MiB`) | `0.9171 / 0.6475` | `0.9697 / 0.7566` | `0.8507 / 0.5021` | `0.8257 / 0.4685` |
| **`Geo60-256` (`::2`)** | **`256 B` (`12.2 MiB`)** | **`0.9364 / 0.6624`** (`LOO TIE`) | **`0.9697 / 0.7737`** (`TIE`) | **`0.8736 / 0.5242`** (`LOO TIE`) | **`0.8493 / 0.4915`** (`LOO TIE`) |
| **`Geo60-512` (primary)** | **`512 B` (`24.4 MiB`)** | **`0.9393 / 0.6670`** | **`0.9697 / 0.7828`** | **`0.8800 / 0.5310`** | **`0.8536 / 0.4994`** |
| `Geo60 v3 Flat` (abl.) | `1024 B` (`48.8 MiB`) | `0.9114 / 0.6602` | `0.9394 / 0.7525` | `0.8329 / 0.5099` | `0.8021 / 0.4722` |

---

## 3. Virgin Zero-Shot Kimia-99 & MPEG-7 (`N = 1,400`) under Holm-Bonferroni

### 3A. Virgin Zero-Shot Kimia-99 (`9` Classes × `11` = `99`, `data/kimia_v41_holm_audit.json`, Holm `m = 11`)

On **Kimia-99**, `Geo60-512` is **competitive with the best baselines (statistical `TIE` in both Top-1 LOO and Recall@10 against `Zernike Multi-Scale int8 512 B`, `Fourier MS-Weighted int8 512 B`, and `Fourier 2D int8`)**. After Holm-Bonferroni correction across `m = 11` contenders on `9` clusters, previously unadjusted `Recall@10` differences against `Geo60 v3 1024 B` (`p_holm = 0.0936`) and `Fourier MC int8` (`p_holm = 0.3262`) downgrade to moderate unadjusted evidence (`MOD (unadj.)`), while `PCA-32×32` and `Hu Moments` remain `SIG (Holm)`:

| Method (`Kimia-99`, 9-class paired bootstrap, `10,000` resamples) | Bytes | `Top-1 LOO` | `p_holm` / Verdict | `Recall@10` (`hits/990`) | $\Delta$ vs `Geo60-512` | `p_holm` / Verdict |
|---|---:|---:|---|---:|---:|---|
| **`Geo60-512` (`Z_240 u8`, frozen)** | **512 B** | **0.9697** | *primary* | **0.7828** (`775/990`) | *primary* | *primary* |
| `Zernike Multi-Scale int8 L1` (inf. ctrl) | **512 B** | **0.9798** | `1.0000` (`TIE`) | **0.8141** (`806/990`) | `-0.0313` | `1.0000` (`TIE`) |
| `Fourier MS-Weighted int8 L1` (inf. ctrl) | **512 B** | **0.9798** | `1.0000` (`TIE`) | 0.7444 (`737/990`) | `+0.0384` | `1.0000` (`TIE`) |
| `Geo60-256` (`::2`) / `Geo60-128` (`::4`) | `256 / 128 B` | `0.9697 / 0.9697` | `1.0000` (`TIE`) | `0.7737 / 0.7566` | `+0.0091 / +0.0263` | `0.7859 (TIE) / 0.2256 (MOD)` |
| `Fourier 2D int8` (`64 B` / `512 B` naive) | `64 / 512 B` | 0.9596 | `1.0000` (`TIE`) | 0.7596 (`752/990`) | `+0.0232` | `1.0000` (`TIE`) |
| `Geo60 v3 Flat` (`1024 B`, abl.) | 1024 B | 0.9394 | `1.0000` (`TIE`) | 0.7525 (`745/990`) | `+0.0303` | `0.0936` (**`MOD (unadj.)`**) |
| `Fourier MC int8` (`128 B` / `512 B` naive) | `128 / 512 B` | 0.9495 | `1.0000` (`TIE`) | `0.6727 / 0.6717` | `+0.1101 / +0.1111` | `0.3262` (**`MOD (unadj.)`**) |
| `PCA-32×32` (`f32`) | 4096 B | 0.9091 | `0.5479` (`TIE`) | 0.6374 (`631/990`) | `+0.1455` | **`0.0040` (`SIG (Holm)`)** |
| `Hu Moments` (stabilized `f64`) | 56 B | 0.7879 | **`0.0022` (`SIG (Holm)`)** | 0.4485 (`444/990`) | `+0.3343` | **`0.0022` (`SIG (Holm)`)** |

### 3B. MPEG-7 (`N = 1,400`, `data/mpeg7_v41_holm_audit.json`, Holm `m = 13`) & Progressive Occlusion (`0% → 40%`)

![MPEG-7 CE-Shape-1 Part B Benchmark](assets/mpeg7_benchmark.svg)

- **MPEG-7 (`N = 1,400`, Holm-Bonferroni `m = 13`):**
  - `Geo60-512` achieves **`0.9393` Top-1 LOO** (`TIE` vs `Zernike MS int8 512 B` `0.9507` `p_h = 0.325`, `Fourier MS-Weighted int8 512 B` `0.9429` `p_h = 1.0`, `Fourier 2D int8` `0.9364` `p_h = 1.0`, and `Geo60-256` `0.9364` `p_h = 1.0`; **`SIG (Holm)`** over `Geo60-128` `0.9171`, `Geo60 v3 1024 B` `0.9114`, `PCA` `0.8893`, `Fourier MC 128/512 B` `0.8707/0.8593`, and `Hu` `0.5536`, all `p_h = 0.0026`).
  - On **Bullseye `R@40`**, `Geo60-512` (`0.6670`) loses **`SIG (Holm)`** to `Zernike MS int8 512 B` (`0.7476`, `-8.06 pp`, `p_h = 0.0026`), ties `Fourier MS-Weighted int8 512 B` (`0.6952`, `p_h = 0.1172`) and `Geo60 v3 1024 B` (`0.6602`, `p_h = 0.1172`), shows `MOD (unadj.)` differences vs `Fourier 2D` (`0.7138`, `p_h = 0.0882`) and `Fourier MC` (`0.6170`, `p_h = 0.0882`), and beats `Geo60-128`, `PCA` (`0.5480`), and `Hu` (`0.3887`) with **`SIG (Holm)`** (`p_h = 0.0026`).
- **Progressive Border Occlusion (`0% → 40%`, `144Q/level`):** At `10%`, `Geo60-512` drops to **`0.7569`** and loses significantly to `Fourier MC (f32/int8)` (`0.9028`/`0.9375`, `SIG`). At `20%–30%`, `Geo60-512` (`0.5347 / 0.3333`) ties `Fourier MC` (`0.5139–0.5278 / 0.2083`) and beats `Fourier 2D` (`0.3125 / 0.1528`), `PCA` (`0.1944 / 0.1389`), and `Hu` (`0.0972 / 0.0833`).

![Progressive Border Occlusion Curve](assets/occlusion_curve.svg)

---

## 4. CPU Encoding Latency (`encode_ms`) vs. Matching QPS + Blackbox Encoder SHA-256 Anchor

Audited in [`data/encoder_latency_and_seal_v41.json`](data/encoder_latency_and_seal_v41.json) on **`AMD Ryzen 7 5700X 8-Core Processor`** (CPU-only, pinned to 1 thread with `taskset -c 0`, over all `1,400` standardized `256×256` MPEG-7 masks). **Encoding latency is reported separately from offline catalog matching QPS:**

### 4A. Single-Core CPU Encoding Latency (`256×256` silhouettes, `N = 1,400`, `taskset -c 0`)

| Encoder (CPU-Only, 1 Core, `AMD Ryzen 7 5700X`) | Bytes | `encode_ms` Median | `p95` (`ms`) | Throughput (`shapes/s`, 1 core) |
|---|---:|---:|---:|---:|
| `Hu Moments` (stabilized `f64`) | 56 B | `0.058` | `0.072` | `17,175.9` |
| `Fourier 2D int8` (`64 B i8`) | 64 B | `0.309` | `0.396` | `3,236.6` |
| `Fourier MC int8` (`128 B i8`) | 128 B | `0.481` | `3.490` | `2,080.6` |
| **`Geo60-512` (frozen blackbox encoder, `512 B u8`)** | **512 B** | **`1.410`** | **`1.799`** | **`709.1`** |
| `Fourier MS-Weighted int8` (`512 B i8`) | 512 B | `1.445` | `2.850` | `692.2` |
| `PCA-32×32` (`4096 B f32`) | 4096 B | `1.857` | `2.773` | `538.4` |
| `Zernike Multi-Scale int8` (`512 B i8`) | 512 B | `2.275` | `3.051` | `439.6` |

> **End-to-end single-query latency at `N = 50,000` (1 core):** For a live unindexed query mask, `Geo60-512` takes `1.410 ms` (encode) + `0.836 ms` (`N=50k` AVX2 scan) = **`2.246 ms` (~445 end-to-end QPS)**, compared to `2.275 ms` (encode) + `0.667 ms` (`Flat int8 512 B` scan) = **`2.942 ms` (~340 end-to-end QPS)** for `Zernike Multi-Scale int8 (512 B)`.

### 4B. Frozen `v4.1` Blackbox Encoder Cryptographic Anchor (`SHA-256`)

To enable verifiable blackbox evaluation on future blind external datasets without exposing proprietary source code, the frozen encoder artifact that generated `data/mpeg7_geo60_v3.npz` (Plane 0) and `data/kimia_geo60_v4.npz` (verified byte-exact) is cryptographically anchored for `v4.1`:

- **Artifact ID:** `geo60_v4_1_frozen_blackbox_encoder`
- **Primary Frozen Encoder `SHA-256`:** `547ac81239781987f58be81361dccf3372a25dd73289d219ee1dcd92f87e6d1e`
- **Composite Encoder Bundle `SHA-256`:** `8cf38ad2d612da01aef267f50f2a39b2fe8ff5cca0423644afabbeeaad57696e`

### 4C. Taskset-Pinned AVX2 Matching Throughput (Offline Pre-Indexed Catalogs, `taskset -c 0`, 5 Runs)

| Scale | Kernel | RAM | `ms` median `[min, max]` | `ns/cmp` | `QPS` (scan-only) |
|---|---|---:|---|---:|---:|
| **`N = 50,000`** (L3) | `Flat int8 64 B (F2D)` / `128 B (FMC)` | `3.1 / 6.1 MiB` | `0.065 [0.063, 0.072]` / `0.110 [0.109, 0.119]` | `1.3 / 2.2` | `15,432 / 9,050` |
| **`N = 50,000`** (L3) | **`Flat Z_240 512 B (Geo60-512)`** | **`24.4 MiB`** | **`0.836 [0.748, 0.883]`** | **`16.7`** | **`1,196`** |
| **`N = 50,000`** (L3) | `Flat int8 512 B` (`Zernike / FMS parity`) | `24.4 MiB` | `0.667 [0.614, 0.744]` | `13.3` | `1,499` |
| **`N = 50,000`** (DRAM) | `Tiered f32 K=16` (`2048+2048 B`) | `97.7 MiB` | `3.283 [3.122, 3.632]` | `65.7` | `305` |
| **`N = 200,000`** (L3) | `Flat int8 64 B (F2D)` / `128 B (FMC)` | `12.2 / 24.4 MiB` | `0.269 [0.262, 0.279]` / `0.592 [0.563, 0.685]` | `1.3 / 3.0` | `3,724 / 1,689` |
| **`N = 200,000`** (DRAM) | **`Flat Z_240 512 B (Geo60-512)`** | **`97.7 MiB`** | **`4.465 [4.308, 4.760]`** | **`22.3`** | **`224`** |
| **`N = 200,000`** (DRAM) | `Flat int8 512 B` (`Zernike / FMS parity`) | `97.7 MiB` | `4.166 [4.094, 4.268]` | `20.8` | `240` |
| **`N = 200,000`** (DRAM) | `Tiered f32 K=16` (`2048+2048 B`) | `390.7 MiB` | `13.453 [12.822, 13.921]` | `67.3` | `74` |

---

## Live Demo, Writeup & 1-Command Reproduction

- **Offline HTML5 Demo (pure JS, zero CDN):** [https://tpglexos.github.io/geo60-discrete-benchmark/](https://tpglexos.github.io/geo60-discrete-benchmark/) ([index.html](index.html) / [demo.html](demo.html)) · **Writeup:** [WRITEUP.md](WRITEUP.md).

```bash
# 1. Full Tier-1 live benchmark (Tests 1–6)
pip install -r requirements.txt && python3 run_reproducible_bench.py

# 2. Standalone C/AVX2 & ARM NEON benchmark (pin to 1 core with taskset -c 0)
gcc -O3 -march=native -mavx2 -Wall -Wextra avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm
taskset -c 0 /tmp/avx2_bandwidth_bench

# 3. Tier 2 MPEG-7 CE-Shape-1 Part B with Holm-Bonferroni & informative 512 B controls
python3 benchmark_mpeg7.py --mpeg7-dir /path/to/MPEG7/original --out-json data/mpeg7_v41_holm_audit.json

# 4. Deterministic distractor verification (standard and strict hole-free Euler==1)
python3 generate_distractors_50k.py --count 200
python3 generate_distractors_50k.py --count 200 --hole-free

# 5. Anti-leak, MPEG-7, Kimia-99 & v4.1 JSON/CSV audit integrity unit tests
python3 -m unittest test_public_showcase.py test_visual_demo.py -v
```

---

## Methodological & Statistical Notes (`v4.1`)

1. **Multiple-comparison discipline:** Every paired comparison table (MPEG-7 `m=13`, Kimia-99 `m=11`, `N=50k` Standard `m=9`, `N=50k` Hole-Free `m=9`) uses `10,000`-resample paired class-cluster bootstrap with **step-down Holm-Bonferroni correction ($\alpha = 0.05$)**; results whose nominal 95% CI excludes `0` but fail Holm-Bonferroni are explicitly labeled `MOD (unadj.)` rather than `SIG`.
2. **Zero-shot honesty:** MPEG-7 guided the binary `512 B vs. 1024 B` selection; **Kimia-99** (`data/kimia_geo60_v4.npz`) is the virgin zero-shot test of frozen `Geo60-512` (where it is statistically tied with the best baselines).
3. **MPEG-7 literature context:** Elastic/DP shape matchers (CSS, Shape Context, IDSC + DP) reach `~75%–85%` Bullseye at `ms/pair` non-metric alignment (`~10^5×` slower than `ns/pair` fixed-vector SIMD scans).
4. **Distractor topology disclosure:** Standard glyph distractors (`49.36%` with holes) favor hole-aware descriptors; under strict hole-free (`euler_number == 1`, `0.00%` holes) distractors, `Geo60-512` ties `Fourier 2D int8` at `N = 50,000`. All audited `v4.1` JSON/CSV reports are stored under `data/`.
5. **Statistical power & Tier-1 ceiling:** `held_out_organic` (`24` clusters, `0` errors) is saturated (rule-of-three upper error bound `~12.5%`); `TIE` on `9` (Kimia-99) or `36` clusters indicates no detectable difference at that sample size, not strict equivalence.

Full tables and all `SHA-256` digests are published in [VERIFIED_GEO60_AUDIT.md](VERIFIED_GEO60_AUDIT.md).
