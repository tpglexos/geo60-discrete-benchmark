# Writeup Outline: From 60 FPS Terminal Braille Grids to Branchless `Z_240` AVX2 Kernels (`r/simd` / Public Blog)

> **Target audience:** Low-level systems, SIMD, and performance engineering readers (`r/simd`, Hacker News, technical blog / `geo60_public_bench` companion post).
> **Tone:** Engineering-first, candid about trade-offs and memory-bandwidth ceilings, reproducible in one command, zero marketing hype.
> **IP Safety Status:** Clean. Covers **only** public conceptual motivation, general engineering history (terminal Braille rendering, SoA/SIMD evolution), standard mathematics ($\mathbb{Z}[\zeta_{12}]$, $\mathbb{Z}_{240}$), and the MIT-licensed public comparison kernel and benchmark suite in `geo60_public_bench/`. Contains zero proprietary encoder, segmentation, feature-extraction, private-format, or internal system details.

---

## Section 1 — The Unlikely Origin: Graphic Design in a Terminal and Hitting the `sin()`/`cos()` Wall
- **Core idea:** How a visual/graphic-design obsession — rendering smooth 60 FPS geometric waves and procedural SDFs inside a terminal using Unicode Braille (`2×4` subpixels per character) — forced a year-long detour into deterministic integer math and SIMD.
- **Key talking points (grounded in the real early milestones):**
  - Pushing monospace terminals beyond text: microscopic `size=4` fonts yielding `627`-column canvases (`1280×720` virtual pixels) and `250×150` Braille HD grids, fixing PTY tearing with in-place `\033[H` overwrites instead of `\033[2J`, and adding ordered `4×4` Bayer dithering to soften hard binary thresholds.
  - Hitting the hard CPU wall: evaluating floating-point `sin()`/`cos()` fields every 16 ms across dense subpixel grids cratered throughput to `10–15 FPS`, initially forcing pre-baked frame caches.
  - The deeper portability headache as the work expanded from Python prototypes to Structure-of-Arrays (SoA) buffers, C, and browser WASM:
    1. Binary fractions (`1/2, 1/4, 1/8`) cannot cleanly represent `1/3`, `1/5`, or `1/6` of a circle without periodic rounding error.
    2. `libm` transcendental calls (`sin`/`cos`/`atan2`) can diverge by ULPs across compilers, CPUs, and JS/WASM runtimes.
    3. Incremental floating-point matrix rotations accumulate drift over thousands of steps.
- **Transition:** Instead of patching float drift and fighting transcendental overhead, what if the angle representation itself was an exact, compact integer?

---

## Section 2 — Why Base 60 and `Z_240` (Instead of `256` Binary Angles)?
- **Core idea:** The mathematical case for sexagesimal quantization (inspired by base-60 exact divisors / Plimpton 322 ratios) scaled to **`Z_240`** inside a single `uint8`.
- **Key talking points:**
  - Why `240`? Because $240 = \operatorname{lcm}(12, 16, 30, 60)$ (also divisible by $5, 8, 10, 15, 20, 24, 40, 48, 80, 120$), while still fitting in a single **unsigned byte** (`[0..239]`).
  - Each bin is exactly **$1.5^\circ$** ($360^\circ / 240$):
    - Exact (`0.00°` error) for $C_5$ ($72^\circ = 48$), $C_8$ ($45^\circ = 30$), $C_{12}$ ($30^\circ = 20$), and cardinal/hexagonal symmetries.
    - Worst-case off-grid angular quantization is strictly bounded to **$\le \pm 0.75^\circ$** (e.g., `17°` and `23°` land within `+0.50°`).
  - Contrast with `uint8` `0..255` (`1.40625°` per bin): power-of-two wraparound is a cheap `& 0xFF`, but `30°`, `60°`, `72°`, and `120°` are all inexact.
  - Exact integer lattice rotations in the cyclotomic ring $\mathbb{Z}[\zeta_{12}]$: a `+30°` step is purely integer addition/negation `(-c3, c0, c1 + c3, c2)` with determinant `+1` and `0.000e+00` drift after 100,000 chained steps (noting candidly that a `k mod 12` lookup table also has zero drift on multiples of `30°`, while $\mathbb{Z}[\zeta_{12}]$ adds drift-free vector composition on the lattice).

---

## Section 3 — The Public SIMD Kernel: Branchless Circular L1 in `Z_240` with Zero `DIV`
- **Core idea:** Computing exact modular circular L1 distance on `[0..239]` at full AVX2 throughput without a single modulo (`%`), integer division (`DIV`), or branch.
- **Key talking points:**
  - The metric on two `1024 B` `uint8` vectors $a, b \in \mathbb{Z}_{240}^{1024}$:
    $$d_{\text{circ}}(a, b) = \sum_{j=0}^{1023} \min\bigl(|a_j - b_j|,\; 240 - |a_j - b_j|\bigr)$$
  - Walking through the 4-instruction AVX2 inner loop in `avx2_bandwidth_bench.c` (32 lanes/op, 4× unrolled = 128 bytes/iter):
    - Unsigned absolute difference via saturating subtraction:
      `d = _mm256_or_si256(_mm256_subs_epu8(a, q), _mm256_subs_epu8(q, a))`
    - Modular wraparound without division:
      `wrap = _mm256_subs_epu8(v240, d)`
    - Circular minimum:
      `cd = _mm256_min_epu8(d, wrap)`
    - Horizontal byte-sum into 64-bit accumulators:
      `acc = _mm256_add_epi64(acc, _mm256_sad_epu8(cd, vzero))`
  - Why `_mm256_sad_epu8(cd, zero)` shines here: zero overflow risk across 1024 bytes (max per lane is `120`), no widening shuffles, low register pressure, and software prefetching (`_mm_prefetch`) two rows ahead.
  - Mentioning the scalar/L1d `LUT[256]` fallback (`256 B` table resident in `32 KiB` L1d alongside the `1 KB` query) for non-AVX2 targets.

---

## Section 4 — Respecting the Memory Wall: Honest DRAM Bandwidth Benchmarks (`avx2_bandwidth_bench.c`)
- **Core idea:** Presenting the `N = 50,000 × 1024` single-thread Ryzen 7 5700X benchmark with full candor — **this is a DRAM/L3 bandwidth story, not magic arithmetic**.
- **Key talking points:**
  - Side-by-side comparison (`gcc -O3 -march=native -mavx2`, 1 thread, verified `err = 0`):
    - **AVX2 `int8` dot product** (`48.828 MiB`): `1.895 ms` p50 (`37.9 ns/comp`, `25.16 GiB/s` / `27.02 GB/s`).
    - **AVX2 `Z_240` circular L1** (`48.828 MiB`): `2.546 ms` p50 full scan (`50.9 ns/comp`, `18.73 GiB/s` / `20.11 GB/s`) and `1.917 ms` fused top-1 (`38.4 ns/comp`).
    - **AVX2 `float32` dot product** (`195.312 MiB`, 4× RAM): `6.799 ms` p50 (`136.0 ns/comp`, `28.05 GiB/s` / `30.12 GB/s`).
  - **The honest takeaway `r/simd` will respect:** `float32` actually reaches slightly higher raw GB/s (`30.1 GB/s`), yet `Z_240` finishes **2.67×–3.55× faster** primarily because it streams **4× fewer bytes from DRAM** while matching `int8` dot-product footprint.
  - L1d (`32 KiB/core`) holds the `1 KB` query (and `256 B` LUT when scalar); the `48.8 MiB` catalog streams sequentially through L3/DRAM.

---

## Section 5 — Cross-Platform Bit-Exact Parity (Python / C / Browser JS & WASM) and Black-Box Reproducibility
- **Core idea:** Proving that integer modular comparison yields **identical bit-for-bit results (`err = 0`)** across C/AVX2, Python/NumPy, and zero-dependency browser JS (`demo.html`), and structuring a benchmark skeptics can audit without exposing proprietary encoder IP.
- **Key talking points:**
  - Separating the **public comparison/verification layer** (MIT-licensed, deterministic, SHA-256 audited, Zenodo DOI) from the **black-box encoder** (pre-encoded `.npz` signatures evaluated live).
  - Statistical rigor upgrades driven by critical review:
    - Replacing naive i.i.d. intervals with **cluster block bootstrap 95% CIs (1,000 resamples)** over 36 archetypes + an unseen out-of-sample `held_out_organic` set (`seed=1337`, 24 new shapes, 120 queries).
    - Adding a fair hole-aware spectral baseline (`Fourier Multi-Contour + Holes`, `512 B float32`).

---

## Section 6 — Honest Trade-Offs, Known Failure Modes, and 1-Command Reproduction
- **Core idea:** Ending with candid engineering boundaries — where `Z_240` integer signatures shine, where `float32` spectral descriptors win, and how readers can compile and run the benchmark locally in 30 seconds.
- **Key talking points:**
  - **Where `Fourier Multi-Contour (512 B f32)` wins or ties:** On clean synthetic templates where `float32`, hierarchical contour extraction, and FFTs are acceptable (`0.9444` vs. `0.8806` Recall@1 under arbitrary rotation on the 36-shape base catalog, at half the byte size).
  - **Where `Z_240` (`1024 B uint8`) makes sense:** Pure integer pipelines with zero `float32` on the hot matching path, bit-exact cross-platform comparison, direct branchless SIMD scanning at `20–27 GB/s`, and strong out-of-sample generalization (`120/120` on `held_out_organic` vs. `118/120`).
  - **Measured failure modes:**
    - Off-grid angular quantization bounded at $\pm 0.75^\circ$ (not for sub-degree metrology).
    - Heavy morphological noise closing internal perforations (`k = 45..75 px` drops Recall@1 from `1.00` to `0.60` / `0.40`).
    - Severe partial occlusion (`>25–30%`) or anisotropic/perspective warp.
  - **1-command reproduction & live browser demo:**
    - `gcc -O3 -march=native -mavx2 avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm && /tmp/avx2_bandwidth_bench`
    - `python3 run_reproducible_bench.py`
    - Zero-dependency interactive demo (`index.html` / GitHub Pages).

---

## Pre-Publication IP Hygiene Checklist
- [x] Zero mention of private file formats, internal orchestrators, or proprietary core architecture.
- [x] Zero description or inference of proprietary encoding, segmentation, phase normalization, HDC projection keys, or internal topological filtering algorithms.
- [x] All benchmark numbers match `geo60_public_bench/README.md` and `VERIFIED_GEO60_AUDIT.md` verbatim.
- [x] Every performance claim explicitly attributes the `2.67×–3.55×` speedup over `float32` to **4× lower DRAM traffic**, not arithmetic magic.
- [x] Trade-offs against `Fourier Multi-Contour + Holes (512 B)` and known failure modes are stated upfront.
