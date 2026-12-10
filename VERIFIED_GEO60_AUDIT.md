# Verified Geo60 Benchmark Audit (`VERIFIED_GEO60_AUDIT` — Release `v4.1` `Geo60-512`)

**Author:** Tomás Perez Gorojovsky  
**Release:** `v4.1` (Methodological Hardening: Strict Hole-Free `N=50k` Distractors · Informative `512 B` Controls (`Zernike MS int8`, `Fourier MS-Weighted int8`) · Holm-Bonferroni Step-Down Correction · Geo60 `128/256/512 B` Size Curve · Single-Core CPU Encoder Latency & Blackbox SHA-256 Anchor)  
**Concept DOI:** [`10.5281/zenodo.24899324`](https://doi.org/10.5281/zenodo.24899324) · **Version `v4.1` DOI:** `[PENDING_ZENODO_V4_1_VERSION_DOI]`  
**Audited Run Date (UTC):** `2026-12-09`  
**Deterministic Seed:** `seed=42` (base catalog & bootstrap) · `seed=1337` (`held_out_organic`) · `seed=2026` (`N=50,000` standard & hole-free distractors)  
**Reference Hardware & Software:** `AMD Ryzen 7 5700X 8-Core Processor` (L1d 32 KiB/core, L2 512 KiB/core, L3 32 MiB) · Python `3.12.3` · OpenCV `4.13.0` · NumPy `2.4.3` · Linux `x86_64` (CPU-Only, `taskset -c 0` 1 thread for latency benchmarks)

---

## 1. Cryptographic Integrity Seal (`SHA-256` Digests)

All `.npz` datasets below contain opaque pre-encoded `uint8` signatures in $\mathbb{Z}_{240}$ (`[0..239]`) evaluated live with zero hardcoded metrics by [`run_reproducible_bench.py`](run_reproducible_bench.py) and [`benchmark_mpeg7.py`](benchmark_mpeg7.py):

- **Historical v1 Baseline Seal (`geo60_benchmark_report.json`):** `be942efb79617ce972eb4f0f7d9ebbc45577f2ca59a1f002cadf2ef745aec454`
- **Frozen `v4.1` Blackbox Encoder Primary `SHA-256` (`geo60_v4_1_frozen_blackbox_encoder`):** `547ac81239781987f58be81361dccf3372a25dd73289d219ee1dcd92f87e6d1e`
- **Frozen `v4.1` Blackbox Encoder Composite Bundle `SHA-256`:** `8cf38ad2d612da01aef267f50f2a39b2fe8ff5cca0423644afabbeeaad57696e`

| Public Verified Artifact (`v4.1` Release) | `SHA-256` Digest |
|---|---|
| `data/geo60_eval_signatures.npz` | `63b1949c3aeb842101774112eb24997ac495415840a293f852653b021266bdbc` |
| `data/geo60_heldout_signatures.npz` | `dc2a5824e6104edd8ad4f336bf8b6138b8bc9615cabb0cfa6f4d28346fd1d874` |
| `data/mpeg7_geo60_v3.npz` | `203926d76931cc47cd3da14df1b4871e524f83b720aca7b184c6ed55ef4b6d05` |
| `data/kimia_geo60_v4.npz` | `d55a26c65335e04689f2d7b78f071331286eb9effd73fb4e37360f34ce6898f0` |
| `data/funnel_50k_audit.json` | `1c5e7e2ef8d0467e922d1579dc3b06095a2d9e3575ab488f2263d1b6889d160c` |
| `data/pareto_50k_audit.json` | `a9a23044d06bd6a212046c555debef01b0cb7d4ada61506a8e5b087a665b68f1` |
| `data/pareto_50k_v41_audit.json` | `351b3e454b8aa09822bc2415dbab32ff3552fbe179ca4a6aacaeeb4ccc3ac4ea` |
| `data/pareto_50k_v41_comparison.csv` | `b097984dd9a31ef9f7c63bac6107f232a80ea272b550e5c97d4c539df3ac5952` |
| `data/mpeg7_v41_holm_audit.json` | `113ef73c46ae6fe9248b932b94613cd105907c45812660ae05fe608a36f1d2ce` |
| `data/kimia_v41_holm_audit.json` | `129dfb67bc549ed76b063e24bdc15176984c3db38f5473be35df25ed89ae36c9` |
| `data/encoder_latency_and_seal_v41.json` | `da299f3101d0da7321fabbb6364f13ea3cd08ea18ee5d67c2890848550530f81` |
| `LICENSE` (MIT) | `68512a2ce547eeecaa9f174087010b48b61f8be1b366070842b61ea39e8427d8` |
| `requirements.txt` | `0e4bfdff91b63667aa23ed89bf8893e8cb03cbf1410ee8b98915882eed9d09fc` |
| `avx2_bandwidth_bench.c` | `c1e6f11516e89a00f4c0241fe33f0a6b2d0a8d2a0fa27a6d7985eebb624e87d2` |
| `run_reproducible_bench.py` | `3cb5282c2515c1910fdf7d298742e9b9b2f1fc815bb8aef2a6d3d55004d87fde` |
| `benchmark_mpeg7.py` | `80764cf925308bd6188fb8822eb65d1046784665e7e3babf4fc48d9e59b86388` |
| `generate_distractors_50k.py` | `8361403919673c9f4d45f9563d773045c0cf8fcf0d5775ec6b231ff8dd5ddd86` |
| `generate_charts.py` | `ad6cb0a6c2887103b5cc7c5b423930f6caef7bba0e0f5ef6b3781baf3977fbe4` |
| `README.md` | `d2cb4141fa2f6e3ba27dd140b8983975376689ef50ac666bcb4feb151a9ad8e4` |
| `WRITEUP.md` | `e2e1ce41db52b55b83e76c02146ed97389c02c6a3c23ab94f8dfd3228c3f5bf6` |
| `NOTICE.md` | `8d731a48f0287b94443a2e100d9b2208e0608ce63ac57f9fcfb68b52bede974f` |
| `test_public_showcase.py` | `0b0a2e3743be32532c8967356b4c5ab0d13b2a13d92bd0162d3ba6ad11eb9640` |
| `test_visual_demo.py` | `9daf08ee6120de7fb3ed6e53bb7efb3852f788c86c9f8680fdf9123bad64db9c` |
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

## 2. Single-Core CPU Encoding Latency (`data/encoder_latency_and_seal_v41.json`)

Measured over all `1,400` standardized `256×256` MPEG-7 silhouettes (`taskset -c 0`, 1 core on `AMD Ryzen 7 5700X 8-Core Processor`, 20-shape warmup), separated from offline catalog matching QPS:

| Encoder | Bytes | `median_ms` | `mean_ms` | `p95_ms` | `p99_ms` | `shapes/s` (1 core) |
|---|---:|---:|---:|---:|---:|---:|
| `Hu Moments stabilized (56 B f64)` | 56 | `0.0582` | `0.0596` | `0.0724` | `0.0866` | `17,175.9` |
| `Fourier 2D int8 (64 B i8)` | 64 | `0.3090` | `0.3085` | `0.3963` | `0.4330` | `3,236.6` |
| `Fourier MC int8 (128 B i8)` | 128 | `0.4806` | `0.8960` | `3.4900` | `7.9831` | `2,080.6` |
| **`Geo60-512 (frozen blackbox encoder, 512 B u8)`** | **512** | **`1.4103`** | **`1.4123`** | **`1.7994`** | **`1.9295`** | **`709.1`** |
| `Fourier MS-Weighted int8 (512 B i8)` | 512 | `1.4447` | `1.6333` | `2.8504` | `5.1166` | `692.2` |
| `PCA-32x32 (4096 B f32)` | 4096 | `1.8573` | `1.9374` | `2.7728` | `3.2959` | `538.4` |
| `Zernike Multi-Scale int8 (512 B i8)` | 512 | `2.2748` | `2.3525` | `3.0512` | `5.3589` | `439.6` |

---

## 3. Real-Scale `N = 50,000` Standard vs. Hole-Free (`data/pareto_50k_v41_audit.json`)

Both conditions evaluate `1,400` MPEG-7 queries LOO against `N = 50,000` (`seed=2026`, `70` classes, `10,000` bootstrap resamples, Holm-Bonferroni `m = 9`, $\alpha = 0.05$):

- **Standard (`49.36%` distractors with holes):** `Geo60-512` (`0.8800` LOO / `0.5310` Bull) vs `Zernike MS 512 B` (`0.9043 / 0.6056`, Base wins `SIG (Holm)` `p_h = 0.0130 / 0.0018`), `Fourier MS-W 512 B` (`0.8914 / 0.5665`, `TIE` / `SIG (Holm, border CI)`), `Fourier 2D 64 B` (`0.8450 / 0.4722`, `MOD (unadj.)` `p_h = 0.1098` / `SIG (Holm)` `p_h = 0.0066`), `Fourier MC 128 B` (`0.7907 / 0.4594`, `SIG (Holm)` `p_h = 0.0018`), `Geo60 v3 1024 B` (`0.8329 / 0.5099`, `SIG (Holm)` `p_h = 0.0018`), `Geo60-256` (`0.8736 / 0.5242`, `TIE` / `SIG (Holm)`), `Geo60-128` (`0.8507 / 0.5021`, `SIG (Holm)`).
- **Strict Hole-Free (`0.00%` holes, `48,600/48,600 euler == 1`):** `Geo60-512` (`0.8536` LOO / `0.4994` Bull) vs `Zernike MS 512 B` (`0.8864 / 0.5467`, Base wins `SIG (Holm)` `p_h = 0.0030 / 0.0108`), `Fourier MS-W 512 B` (`0.8686 / 0.5396`, `TIE` / `MOD (unadj.)`), `Fourier 2D 64 B` (`0.8479 / 0.4931`, **`TIE`** `p_h = 1.0000 / 1.0000`), `Fourier MC 128 B` (`0.7771 / 0.4493`, `SIG (Holm)` `p_h = 0.0018 / 0.0110`), `Geo60 v3 1024 B` (`0.8021 / 0.4722`, `SIG (Holm)` `p_h = 0.0018`), `Geo60-256` (`0.8493 / 0.4915`, `TIE` / `SIG (Holm)`), `Geo60-128` (`0.8257 / 0.4685`, `SIG (Holm)`).

---

## 4. Virgin Zero-Shot Kimia-99 & MPEG-7 (`N = 1,400`) Holm-Bonferroni Summaries

- **Kimia-99 (`data/kimia_v41_holm_audit.json`, `m = 11`, `K = 9`):** `Geo60-512` (`0.9697` Top-1 / `0.7828` R@10) is a statistical `TIE` vs `Zernike MS 512 B` (`0.9798 / 0.8141`, `p_h = 1.0`), `Fourier MS-W 512 B` (`0.9798 / 0.7444`, `p_h = 1.0`), `Geo60-256` (`0.9697 / 0.7737`), and `Fourier 2D` (`0.9596 / 0.7596`); `MOD (unadj.)` on R@10 vs `Geo60 v3 1024 B` (`0.7525`, `p_h = 0.0936`), `Geo60-128` (`0.7566`, `p_h = 0.2256`), and `Fourier MC` (`0.6727`, `p_h = 0.3262`); `SIG (Holm)` over `PCA-32×32` (`R@10 0.6374`, `p_h = 0.0040`) and `Hu` (`0.7879 / 0.4485`, `p_h = 0.0022`).
- **MPEG-7 (`data/mpeg7_v41_holm_audit.json`, `m = 13`, `K = 70`):** `Geo60-512` (`0.9393` LOO / `0.6670` Bull) loses `SIG (Holm)` in Bullseye to `Zernike MS 512 B` (`0.7476`, `p_h = 0.0026`; LOO `0.9507` `TIE`), ties `Fourier MS-W 512 B` (`0.9429 / 0.6952`, `TIE`), shows `MOD (unadj.)` Bullseye gaps vs `Fourier 2D` (`0.7138`, `p_h = 0.0882`) and `Fourier MC` (`0.6170`, `p_h = 0.0882`), and beats `Geo60-128`, `Geo60 v3 1024 B` (LOO), `Fourier MC` (LOO), `PCA`, and `Hu` with `SIG (Holm)` (`p_h = 0.0026`).
- **Progressive Occlusion (`0% → 40%`, `144Q/level`):** At `10%`, `Geo60-512` drops to `0.7569` (losing `SIG` to `Fourier MC` `0.9375`); at `20%–30%`, `Geo60-512` (`0.5347 / 0.3333`) ties `Fourier MC` (`0.5278 / 0.2083`) and beats `Fourier 2D`, `PCA`, and `Hu`.
