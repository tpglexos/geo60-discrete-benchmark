# Deterministic 1 KB `Z_240` Geometric Matching at ~520 QPS on 1 CPU Thread (and How a 60 FPS Terminal Hack Led Here)

**Author:** Tomás Perez Gorojovsky  
**Code & Reproducible Benchmark (MIT):** [`geo60_public_bench/`](README.md) · **Live Zero-Dependency Demo:** [GitHub Pages (`index.html`)](https://tpglexos.github.io/geo60-discrete-benchmark/) · **Zenodo DOI:** [`10.5281/zenodo.24899324`](https://doi.org/10.5281/zenodo.24899324)

---

## TL;DR — What This Solves and Why `r/simd` Should Care

If you need **rotation- and scale-invariant 2D geometric search on CPU-only hardware** (desktop, edge SoCs, ARM NEON / Cortex-A / Cortex-M, RISC-V, or browser WASM), `float32` embeddings burn `4 KB+` per shape (`195.3 MiB` for 50,000 shapes) and choke DRAM bandwidth, while standard `int8` dense grids collapse to `13%–25%` Recall@1 as soon as shapes rotate.

**Geo60** represents each shape as an opaque, deterministic **1 KB (`1024 B uint8`)** vector in **$\mathbb{Z}_{240}$** (`[0..239]`, `1.5°` angular bins) and matches catalogs using a **4-instruction branchless AVX2 circular L1 kernel with zero `float32` and zero integer division (`DIV`)**:

- **~520 QPS on 1 CPU thread (`1.92 ms` fused top-1 / `2.55 ms` full scan over 50,000 shapes = `48.83 MiB`)**, sustaining `20–25 GB/s` effective DRAM bandwidth (`2.67×–3.55×` faster than `AVX2 float32` simply by moving **4× fewer bytes from DRAM**).
- **Bit-exact (`err = 0`) across C/AVX2, Python, and browser JS/WASM** — ideal for embedded robotics, edge vision, and vehicle telemetry where L1/L2 cache budget and cross-platform determinism matter more than chasing GPU FLOPS.
- **Audited live on v2 `.npz` datasets (cluster block bootstrap 95% CIs):** `0.9361` on extreme scale (`0.25x..4x`), `0.9389` on arbitrary rotation & off-grid stress, `0.8750` (`AUC 1.0000`) on hard negatives (`0.8333` on hole topology), and **`1.0000` (`120/120`)** on unseen out-of-sample organic/multi-hole shapes.

---

## 1. Why `Z_240` (`0..239`) Instead of Binary `0..255` Angles?

When systems programmers quantize angles into a single byte (`uint8_t`), the reflex is `0..255` (`1.40625°` per bin) because wraparound is a free `& 0xFF`.

That works fine for powers of two (`90° = 64`, `45° = 32`). The moment geometry involves triangles, hexagons, pentagons, or isometric grids (`30°`, `60°`, `72°`, `120°`), `256` breaks down:

- `30°` in `0..255` is `21.333...`
- `60°` is `42.666...`
- `72°` ($C_5$) is `51.2`
- `120°` ($C_3$) is `85.333...`

Borrowing the divisibility logic of sexagesimal arithmetic (`60 = 2² × 3 × 5`, the same reason Plimpton 322 used base-60 regular numbers for exact geometric ratios), consider **`Z_240`**:

$$240 = \operatorname{lcm}(12, 16, 30, 60)$$

`240` still fits inside a single **`uint8_t`** (`[0..239]`), leaving 16 unused byte values, and gives **exact `1.5°` bins** ($360^\circ / 240$):

- **$C_{12}$ (`30°`)** = `20` (exact, `0.00°` error)
- **$C_8$ (`45°`)** = `30` (exact, `0.00°` error)
- **$C_6$ (`60°`)** = `40` (exact, `0.00°` error)
- **$C_5$ (`72°`)** = `48` (exact, `0.00°` error)
- **$C_4$ (`90°`)** = `60` (exact, `0.00°` error)
- **Arbitrary off-grid angles** (e.g., `17°`, `23°`): strictly bounded to **$\le \pm 0.75^\circ$** quantization error (verified across 36,000 continuous angles: max `0.7500°`, mean `0.3750°`).

![uint8 Angular Quantization: Z_240 vs. Binary Angles 0..255](assets/z240_circle_comparison.svg)

For discrete lattice transformations at multiples of `30°`, this pairs naturally with the cyclotomic ring $\mathbb{Z}[\zeta_{12}]$: a `+30°` rotation is pure integer addition/negation `(-c3, c0, c1 + c3, c2)` with determinant `+1` and `0.000e+00` drift after `100,000` chained steps. *(Fair caveat: a lookup table indexed by `k mod 12` also has zero drift on multiples of `30°`; $\mathbb{Z}[\zeta_{12}]$ adds drift-free vector composition directly on the lattice.)*

---

## 2. The Public SIMD Kernel: Branchless Circular L1 in `Z_240` with Zero `DIV`

The obvious objection to `Z_240` on a CPU is: *"240 isn't a power of two — doesn't modular wraparound force an integer `DIV` or branches?"*

Not for **circular L1 distance** between two `uint8` vectors $a, b \in [0, 239]^{1024}$:

$$d_{\text{circ}}(a, b) = \sum_{j=0}^{1023} \min\bigl(|a_j - b_j|,\; 240 - |a_j - b_j|\bigr)$$

Because every lane is strictly in `[0, 239]`, $|a_j - b_j| \le 239$, so `240 - |a_j - b_j|` never underflows an unsigned byte. In AVX2, the per-lane circular distance takes **4 branchless instructions** on 32 bytes at a time, and `_mm256_sad_epu8` horizontally sums all 32 unsigned bytes directly into four 64-bit accumulators with zero overflow risk (each lane is at most `120`, so `1024 × 120 = 122,880` fits trivially).

Here is the exact public kernel from [`avx2_bandwidth_bench.c`](avx2_bandwidth_bench.c) (MIT):

```c
/* Public Z_240 circular L1 distance batch scan (1024 B uint8 / vector) */
static void scan_z240_l1_avx2(
    const uint8_t *restrict cat,
    const uint8_t *restrict query,
    int32_t *restrict out,
    size_t n_rows
) {
    const __m256i v240  = _mm256_set1_epi8((char)240);
    const __m256i vzero = _mm256_setzero_si256();
    for (size_t i = 0; i < n_rows; ++i) {
        const uint8_t *row = cat + (i << 10);
        if (i + 2 < n_rows) {
            const char *pf = (const char *)(cat + ((i + 2) << 10));
            _mm_prefetch(pf,       _MM_HINT_T0);
            _mm_prefetch(pf + 256, _MM_HINT_T0);
            _mm_prefetch(pf + 512, _MM_HINT_T0);
            _mm_prefetch(pf + 768, _MM_HINT_T0);
        }
        __m256i acc0 = vzero;
        __m256i acc1 = vzero;
        for (size_t j = 0; j < 1024; j += 128) {
            /* 32 lanes: d = |a - q| via saturating unsigned sub */
            __m256i a0 = _mm256_loadu_si256((const __m256i *)(row + j));
            __m256i q0 = _mm256_loadu_si256((const __m256i *)(query + j));
            __m256i d0 = _mm256_or_si256(_mm256_subs_epu8(a0, q0),
                                         _mm256_subs_epu8(q0, a0));
            /* circular wrap: min(d, 240 - d), zero DIV, zero branches */
            __m256i c0 = _mm256_min_epu8(d0, _mm256_subs_epu8(v240, d0));
            acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(c0, vzero));
            /* ... unrolled 4x across 128 bytes/iter (acc0, acc1) ... */
        }
        out[i] = hsum_epi64_avx2(_mm256_add_epi64(acc0, acc1));
    }
}
```

On non-AVX2 scalar targets (or plain JS), the same metric reduces to a `256`-byte lookup table `LUT[abs(a - b)]` resident inside L1d (`32 KiB/core`) right next to the `1 KB` query vector. Both paths produce **exact error `0`** against integer modular reference math.

---

## 3. Respecting the Memory Wall: Honest DRAM Bandwidth Benchmarks

One of the fastest ways to lose credibility on `r/simd` is claiming a `3×` speedup from "clever instructions" when the workload is memory-bound.

[`avx2_bandwidth_bench.c`](avx2_bandwidth_bench.c) benchmarks **three** self-contained AVX2 kernels over `N = 50,000` vectors of dimension `D = 1024` on a single CPU thread (AMD Ryzen 7 5700X, `32 KiB` L1d, `512 KiB` L2, `32 MiB` L3, `gcc -O3 -march=native -mavx2`):

| Kernel AVX2 (`N = 50,000 × 1024`, 1 thread) | Footprint | p50 (ms) | ns / comp | p95 / p99 (ms) | Throughput | Effective DRAM BW |
|---|---:|---:|---:|---|---:|---:|
| **AVX2 `int8` dot** (`maddubs` + `madd`) | **48.828 MiB** | **1.895** | **37.9 ns** | `2.246 / 2.323` | 527.7 QPS | **25.16 GiB/s (27.02 GB/s)** |
| **AVX2 `Z_240` circular L1** (`subs`+`min`+`sad`) | **48.828 MiB** | **2.546** | **50.9 ns** | `2.967 / 3.063` | 392.7 QPS | **18.73 GiB/s (20.11 GB/s)** |
| **AVX2 `Z_240` fused top-1** (no `out[]` store) | **48.828 MiB** | **1.917** | **38.4 ns** | — | 521.6 QPS | **~24.9 GiB/s** |
| **AVX2 `float32` dot** (`fmadd_ps`, 4× RAM) | 195.312 MiB | 6.799 | 136.0 ns | `7.454 / 7.494` | 147.1 QPS | **28.05 GiB/s (30.12 GB/s)** |

Look at the last column — that is the real story:
- **`float32` actually achieves slightly higher raw memory bandwidth** (`30.12 GB/s`).
- Yet **`Z_240` finishes 2.67×–3.55× faster** (`2.546 ms` full scan / `1.917 ms` fused top-1 vs. `6.799 ms`) primarily because it **streams 4× fewer bytes from DRAM/L3** (`48.828 MiB` vs. `195.312 MiB`), landing right alongside `AVX2 int8` dot product (`1.895 ms`) while preserving circular angular semantics.

![L1 LUT and AVX2 Bandwidth Comparison](assets/l1_lut_speedup.svg)

---

## 4. Audited Live Accuracy (v2 `.npz`) & Honest Trade-Offs

To let anyone audit the numbers without exposing proprietary encoder internals (see [`NOTICE.md`](NOTICE.md)), `geo60_public_bench/` evaluates opaque pre-encoded `1024 B uint8` signatures in [`data/geo60_eval_signatures.npz`](data/geo60_eval_signatures.npz) (`36` archetypes, `360` queries/regime) and [`data/geo60_heldout_signatures.npz`](data/geo60_heldout_signatures.npz) (`held_out_organic`, `seed=1337`, `24` unseen shapes, `120` queries) live using **cluster block bootstrap 95% CIs (1,000 resamples)** against a fair hole-aware spectral baseline (**`Fourier Multi-Contour + Holes`, `512 B float32`**):

| Benchmark Regime | `Fourier Multi-Contour + Holes` (`512 B f32`) | **Geo60 v2 (`1024 B Z_240 u8`)** | `PCA-32×32` (`4096 B f32`) | `Dense 32×32 int8` (`1024 B`) |
|---|---:|---:|---:|---:|
| **Extreme scale `0.25x..4x`** (`Q=360`) | 0.9194 `[0.83, 0.99]` | **0.9361** `[0.85, 1.00]` | 0.7611 `[0.68, 0.84]` | **1.0000** `[1.00, 1.00]` |
| **Arbitrary rotation** (`Q=360`) | **0.9444** `[0.86, 1.00]` | 0.9389 `[0.86, 1.00]` | 0.6667 `[0.55, 0.78]` | 0.2472 `[0.17, 0.34]` |
| **Hard negatives** (stars + holes, `Q=360`) | 0.8694 `[0.67, 1.00]` | **0.8750** `[0.68, 1.00]` (`AUC 1.000`) | 0.6972 `[0.51, 0.83]` | 0.5306 `[0.38, 0.68]` |
| **Off-grid stress** (`17°/23°/72°`, `Q=360`) | **0.9444** `[0.86, 1.00]` | 0.9389 `[0.86, 1.00]` | 0.6778 `[0.57, 0.79]` | 0.2361 `[0.15, 0.34]` |
| **Held-out out-of-sample** (`24` unseen shapes, `Q=120`) | 0.9833 `[0.96, 1.00]` | **1.0000** `[1.00, 1.00]` | 1.0000 `[1.00, 1.00]` | 0.1333 `[0.07, 0.19]` |

- **Where `Fourier Multi-Contour (512 B f32)` still wins:** Half the byte footprint (`512 B`) and a `0.55 pp` edge on clean synthetic rotations (`0.9444` vs. `0.9389`) when `float32`, hierarchical contour extraction (`RETR_CCOMP`), and FFTs are acceptable.
- **Where Geo60 v2 (`1024 B uint8`) wins:** Pure integer hot path (`0` floats, `0` DIVs, `0` FFTs), bit-exact parity across C/AVX2, Python, and JS/WASM, `20–25 GB/s` linear SIMD scans, and higher Recall@1 on extreme scale (`0.9361`), hard negatives (`0.8750`, hole topology `0.8333` vs. `0.8222`), and unseen organic/multi-hole shapes (`120/120` vs. `118/120`).
- **Measured failure modes:** Heavy morphological noise sealing internal perforations (`k = 45..75 px` drops hole-topology Recall@1 from `1.00` to `0.60`), severe partial occlusion (`>25–30%`), and off-grid angular quantization bounded at `±0.75°`.

![Invariance and Recall@1 comparison across rotation, extreme scale, hard negatives, and out-of-sample shapes](assets/invariance_comparison.svg)
*Figure 1 — Live Recall@1 comparison across Geo60 v2 (`Z_240 u8`, `1024 B`) and public CPU baselines (`run_reproducible_bench.py`, cluster block bootstrap 95% CIs).*

---

## 5. Backstory: How a 60 FPS Terminal Braille Hack Led Here

This did not start as a SIMD project. It started in early 2026 trying to render smooth 60 FPS procedural graphics inside a Linux terminal using Unicode Braille (`U+2800..U+28FF`, `2×4` subpixels per character cell).

- **March 2026 — Fighting PTY tearing and the `sin()`/`cos()` wall:** At `size=4` font (`627` columns on `1280×720`), standard `\033[2J` clear-screen calls flickered violently; switching to cursor-hide (`\033[?25l`), in-place `\033[H` overwrites, and ordered `4×4` Bayer dithering fixed visual quality, while real-time `float32` trig cratered CPU throughput to `10–15 FPS`.
- **Spring & Summer 2026 — Visual detours:** Discrete MIDI timing streams, 3D Bresenham vector overlays over WebGL CRT shaders, Doom/Quake-style spatial stability tests, Structure-of-Arrays (SoA) memory layouts, and dual-terminal `st` Braille HD SDF captures (`250×150` cells = `500×600` subpixels).

![Visual evolution (Apr – Nov 2026): (A) Terminal perspective grid, (B) discrete 3D chess raycaster, (C) CRT scanline silhouette pass, and (D) real-time browser SDF engine running at 57 FPS](assets/journey_panel_1_terminal_to_sdf.png)
*Figure 2 — Four milestones across 2026: from discrete terminal perspective grids and 3D raycasters to CRT silhouette scanlines and a 57 FPS browser SDF viewport.*

![Geometric abstraction and 2x4 Unicode Braille studio (Nov – Dec 2026): (A) discrete geometry projection, heightmap, tangent normal map, and directional shading; (B) Floyd-Steinberg 2x4 Braille dithering interface](assets/journey_panel_2_geometry_braille.png)
*Figure 3 — Late-2026 pipeline outputs: discrete surface height/normal synthesis (left) alongside the 2×4 Unicode Braille dithering studio (right).*

Across Python, C, JS, and WASM, the same three bugs kept repeating: binary fractions fighting `1/3`/`1/5`/`1/6` geometry, ULP drift in `libm` transcendentals, and 4× memory bloat from `float32`. Switching to exact `Z_240` integer representation resolved all three.

---

## 6. Reproduce in 30 Seconds — and Next Steps on ARM NEON

```bash
# 1. Standalone C/AVX2 DRAM bandwidth benchmark
gcc -O3 -march=native -mavx2 avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm
/tmp/avx2_bandwidth_bench

# 2. Full live Python benchmark suite (36 archetypes + 24 held-out + bootstrap 95% CIs)
pip install -r requirements.txt
python3 run_reproducible_bench.py

# 3. Anti-leak & zero-dependency browser demo test suite
python3 -m unittest test_public_showcase.py test_visual_demo.py -v
```

The same 4-instruction branchless `Z_240` circular L1 kernel maps almost 1:1 onto **ARM NEON** (`vabdq_u8`, `vsubq_u8`, `vminq_u8`, `vpaddlq_u8` / `vpadalq_u8`) and **WASM SIMD128** (`i8x16.sub_sat_u`, `v128.or`, `i8x16.min_u`), opening a clean path toward an ultra-low-power, deterministic **"optical nerve"** for embedded robotics, edge vision, and vehicle telemetry with predictable L1/L2 latency and zero GPU dependencies.
