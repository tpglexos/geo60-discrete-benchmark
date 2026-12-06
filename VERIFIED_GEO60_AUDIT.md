# Auditoría Verificada de Métricas Geo60 (`VERIFIED_GEO60_AUDIT`)

**Autor:** Tomás Perez Gorojovsky
**Fecha de corrida auditada (UTC):** `2026-12-06T05:31:05.199036+00:00`
**Semilla determinista:** `seed=42`
**Hardware y software de referencia:** AMD Ryzen 7 5700X (8 núcleos: L1d 32 KiB/core, L2 512 KiB/core, L3 32 MiB) · Python `3.12.3` · OpenCV `4.13.0` · NumPy `2.4.3` · Linux `x86_64` (CPU-Only, 1 hilo en mediciones de latencia)

## Sello criptográfico de integridad del reporte JSON original y artefactos públicos

- **Algoritmo:** `SHA-256`
- **Artefacto sellado (corrida íntegra de los 5 experimentos):** `geo60_benchmark_report.json`
- **Digest SHA-256 original:**
  ```text
  be942efb79617ce972eb4f0f7d9ebbc45577f2ca59a1f002cadf2ef745aec454
  ```
- **Digest SHA-256 de la matriz determinista EN VIVO (`Prueba 3` V7, 36 arquetipos · 360 consultas/régimen · Bootstrap 36 clusters + Fourier Multi-Contorno):**
  ```text
  1f3994937640da884710ef8394560325f591801fdc0451406477b9b714bd24aa
  ```
- **Digest SHA-256 del bloque de estrés angular fuera de $C_{12}$ y sonda morfológica (`Prueba 4` V7, `Q = 360` + `20` cierre de huecos):**
  ```text
  896cc2120994a76243411b9f2e2edc4cc1033818be2b1495d92cf40141611f39
  ```
- **Digest SHA-256 del conjunto Held-Out fuera de muestra (`Prueba 5` V7, `held_out_organic`, `seed=1337`, 24 formas nuevas, `Q = 120`, Bootstrap 24 clusters):**
  ```text
  efe3befe03b493fde5c70c5bb2d51538c4ea88abfd4946d9943e4adebacf4b4a
  ```

| Artefacto público verificado (V8.1) | Digest `SHA-256` |
|---|---|
| `LICENSE` (MIT) | `68512a2ce547eeecaa9f174087010b48b61f8be1b366070842b61ea39e8427d8` |
| `requirements.txt` (versiones fijadas) | `0e4bfdff91b63667aa23ed89bf8893e8cb03cbf1410ee8b98915882eed9d09fc` |
| `avx2_bandwidth_bench.c` | `b59eaec55694f594928355c80de037b8096a90517aa0eddc57496f09753a617e` |
| `data/geo60_eval_signatures.npz` | `3de32800c26be88a8f3cb743590e904c9731a2cba2dce28c31fef44fc27539f6` |
| `data/geo60_heldout_signatures.npz` | `530b7b7cc1aa54fbd1fdfe7316669bb8dbbc555b570b1391c75854e60adff94e` |
| `run_reproducible_bench.py` | `21444284f7f0e69d2cf96141ac61a9a871557816cd381d8eb8e1bc14d56ec3be` |
| `generate_charts.py` | `a535234b3aca3156ef8e255049c5506b01481b7bf68986dbb1d1f73b8f76411d` |
| `README.md` | `c69459209c05127694c69b7cdd48ad6cca108cb5a2ca866e3076018df148fbe4` |
| `demo.html` | `064351acbd68c294b8c7856462e341dcfe5414cd2650bcbb56ffcc111753b6c5` |
| `index.html` (idéntico a `demo.html`) | `064351acbd68c294b8c7856462e341dcfe5414cd2650bcbb56ffcc111753b6c5` |
| `assets/cache_wall_n3_n6.svg` | `c1d1854c0bb4a137b677b2637aa60e03842dbc3dd2389ec04c948bfffea9afea` |
| `assets/l1_lut_speedup.svg` | `2d7de211501158827a3b8058dc158024538fa660e4cd5cf17eb0c1794a094210` |
| `assets/invariance_comparison.svg` | `65f96e19e9079606ac9001d258f6e86b395778f2d66376f53c91b2bc564614e3` |

---

## Experimento 1 — Recuperación Geométrica e Invariancia (Geo60 `1024 B` vs. Baselines CPU)

### Huella de memoria por activo

| Método | Bytes / Activo | Relación vs. Geo60 |
|---|---:|---:|
| Geo60 (`Z_240 u8`) | 1024 B | 1.00x |
| Hu Moments (`f64`) | 56 B | 0.05x |
| ORB + BFMatcher | 3448 B | 3.37x |
| Dense 32x32 (`f32`) | 4096 B | 4.00x |

### 1. Escala extrema (`0.25x..4.0x`, `Q = 64` consultas)

| Método | Bytes/Activo | Recall@1 | MRR | ROC-AUC | Margen (`mu_pos - mu_neg`) | Cohen's d |
|---|---:|---:|---:|---:|---:|---:|
| Geo60 (`Z_240 u8`) | 1024 B | 0.9844 | 0.9855 | 0.9885 | +0.4360 | +2.5055 |
| Hu Moments (`f64`) | 56 B | 0.4844 | 0.5896 | 0.7629 | +0.4079 | +2.6252 |
| ORB + BFMatcher | 3448 B | 0.4531 | 0.6303 | 0.8563 | +0.1448 | +1.8696 |
| Dense 32x32 (`f32`) | 4096 B | 1.0000 | 1.0000 | 1.0000 | +0.3296 | +2.1679 |

### 2. Rotaciones $\mathbb{Z}[\zeta_{12}]$ (`30°k`, `Q = 96` consultas)

| Método | Bytes/Activo | Recall@1 | MRR | ROC-AUC | Margen (`mu_pos - mu_neg`) | Cohen's d |
|---|---:|---:|---:|---:|---:|---:|
| Geo60 (`Z_240 u8`) | 1024 B | 0.9792 | 0.9807 | 0.9848 | +0.4480 | +2.5375 |
| Hu Moments (`f64`) | 56 B | 0.5417 | 0.6289 | 0.7591 | +0.4205 | +2.9819 |
| ORB + BFMatcher | 3448 B | 0.6667 | 0.7858 | 0.9166 | +0.2102 | +2.6335 |
| Dense 32x32 (`f32`) | 4096 B | 0.2917 | 0.4167 | 0.6666 | +0.1069 | +0.6855 |

### 3. Rotaciones arbitrarias (`17°..133°`, `Q = 64` consultas)

| Método | Bytes/Activo | Recall@1 | MRR | ROC-AUC | Margen (`mu_pos - mu_neg`) | Cohen's d |
|---|---:|---:|---:|---:|---:|---:|
| Geo60 (`Z_240 u8`) | 1024 B | 0.9844 | 0.9855 | 0.9885 | +0.4470 | +2.5384 |
| Hu Moments (`f64`) | 56 B | 0.3281 | 0.4529 | 0.6671 | +0.2264 | +2.2983 |
| ORB + BFMatcher | 3448 B | 0.5312 | 0.6932 | 0.8761 | +0.1512 | +1.9849 |
| Dense 32x32 (`f32`) | 4096 B | 0.2969 | 0.4294 | 0.6750 | +0.1021 | +0.6635 |

### 4. JPEG + fondo sólido (`q=85,65,45`, `Q = 48` consultas)

| Método | Bytes/Activo | Recall@1 | MRR | ROC-AUC | Margen (`mu_pos - mu_neg`) | Cohen's d |
|---|---:|---:|---:|---:|---:|---:|
| Geo60 (`Z_240 u8`) | 1024 B | 1.0000 | 1.0000 | 1.0000 | +0.4508 | +2.5972 |
| Hu Moments (`f64`) | 56 B | 0.4583 | 0.5647 | 0.7313 | +0.3273 | +2.4726 |
| ORB + BFMatcher | 3448 B | 0.9792 | 0.9896 | 0.9809 | +0.5210 | +5.9672 |
| Dense 32x32 (`f32`) | 4096 B | 1.0000 | 1.0000 | 1.0000 | +0.3259 | +2.1679 |

### 5. Negativos difíciles (estrella vs. polígono, `Q = 30` consultas)

| Método | Bytes/Activo | Recall@1 | MRR | ROC-AUC | Margen (`mu_pos - mu_neg`) | Cohen's d |
|---|---:|---:|---:|---:|---:|---:|
| Geo60 (`Z_240 u8`) | 1024 B | 1.0000 | 1.0000 | 1.0000 | +0.4325 | +13.4674 |
| Hu Moments (`f64`) | 56 B | 0.2333 | 0.3847 | 0.6111 | +0.1195 | +0.4507 |
| ORB + BFMatcher | 3448 B | 0.7333 | 0.8528 | 1.0000 | +0.3319 | +3.1522 |
| Dense 32x32 (`f32`) | 4096 B | 0.7333 | 0.7969 | 0.8733 | +0.1951 | +2.1022 |

### 6. Evaluación EN VIVO ampliada V7 (`36` arquetipos · `360` consultas/régimen · Bootstrap 36 clusters + `Fourier Multi-Contorno 512 B`)

Cero constantes fijas en código: todas las métricas se calculan en vivo con `python3 run_reproducible_bench.py` (`SHA-256 Prueba 3`: `1f3994937640da884710ef8394560325f591801fdc0451406477b9b714bd24aa`), usando Bootstrap por bloque de 1,000 remuestreos sobre los 36 arquetipos base:

| Régimen (`Q = 360`) | Método | Bytes | Recall@1 | IC 95% (Bootstrap 36 clusters) | MRR | ROC-AUC | Cohen's d |
|---|---|---:|---:|---|---:|---:|---:|
| Escala extrema | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 0.9999 | +2.09 |
| Escala extrema | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9194 | `[0.8306, 0.9861]` | 0.9583 | 0.9961 | +1.17 |
| Escala extrema | **Geo60 (`Z_240 u8`, .npz vivo)** | **1024 B** | **0.8917** | `[0.7917, 0.9722]` | 0.9304 | 0.9766 | +2.19 |
| Escala extrema | PCA-32×32 (`f32`) | 4096 B | 0.7611 | `[0.6806, 0.8362]` | 0.7964 | 0.9006 | +1.67 |
| Escala extrema | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9842 | +1.03 |
| Rotación arbitraria | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9444 | `[0.8611, 1.0000]` | 0.9722 | 0.9987 | +1.17 |
| Rotación arbitraria | **Geo60 (`Z_240 u8`, .npz vivo)** | **1024 B** | **0.8806** | `[0.7777, 0.9639]` | 0.9217 | 0.9696 | +2.17 |
| Rotación arbitraria | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9868 | +1.04 |
| Rotación arbitraria | PCA-32×32 (`f32`) | 4096 B | 0.6667 | `[0.5528, 0.7750]` | 0.7215 | 0.8814 | +1.54 |
| Rotación arbitraria | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2472 | `[0.1667, 0.3445]` | 0.3525 | 0.6799 | +0.67 |
| Negativos difíciles (global) | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.8694 | `[0.6688, 1.0000]` | 0.9338 | 1.0000 | +2.68 |
| Negativos difíciles (global) | **Geo60 (`Z_240 u8`, .npz vivo)** | **1024 B** | **0.8556** | `[0.6538, 1.0000]` | 0.9231 | 0.9921 | +2.36 |
| Negativos difíciles (`star_vs_polygon`, `Q=180`) | Geo60 vs. Fourier Multi-Contour vs. Fourier 2D | 1024 / 512 / 256 B | 0.9167 / 0.9167 / 0.9167 | `[0.7500, 1.0000]` | — | 1.0000 | +4.81 / +4.74 / +3.72 |
| Negativos difíciles (`hole_topology`, `Q=180`) | Fourier Multi-Contour vs. Geo60 vs. Fourier 2D | 512 / 1024 / 256 B | 0.8222 / 0.7944 / 0.0000 | `[0.5000, 1.0000]` / `[0.4611, 1.0000]` | — | 1.0000 / 0.9742 / 0.5000 | +4.59 / +1.55 / +0.00 |

### 7. Estrés angular fuera de $C_{12}$ (`Prueba 4` V7, `Q = 360`) y Sonda Morfológica en Vivo

Resultados deterministas (`SHA-256`: `896cc2120994a76243411b9f2e2edc4cc1033818be2b1495d92cf40141611f39`):
- **Resolución $\mathbb{Z}_{240}$ ($\Delta\theta = 1.5^\circ$):** error máximo en barrido continuo de 36.000 ángulos = `0.7500°` (media `0.3750°`). Exacto (`0.00°`) en $C_5 = 72^\circ$ (`48/240`), $C_8 = 45^\circ$ (`30/240`) y $C_{12} = 30^\circ$ (`20/240`); acotado en `17°` (`11/240`, `+0.50°`) y `23°` (`15/240`, `+0.50°`).
- **Estrés rasterizado combinado EN VIVO (`Q = 360`, Bootstrap 36 clusters):** Fourier Multi-Contour `0.9444 [0.8611, 1.0000]` (`d = +1.17`), **Geo60 `0.8778 [0.7806, 0.9556]` (`d = +2.16`)**, Fourier 2D `0.7500 [0.6111, 0.8889]`, PCA-32×32 `0.6778 [0.5667, 0.7862]`, ORB `0.3611`, Dense `int8/f32` `0.2361`, Hu `0.1861`.
- **Sonda de fallo topológico (cierre morfológico en vivo desde `.npz`):** `k=9 px`: `R@1 = 1.00`; `k=25 px`: `R@1 = 1.00`; `k=45 px`: `R@1 = 0.60` (`2/5` huecos sellados mutan al gemelo sólido); `k=75 px`: `R@1 = 0.40`.

### 8. Evaluación Held-Out Fuera de Muestra (`Prueba 5` V7: `held_out_organic`, `seed=1337`, `24` formas nuevas, `Q = 120`)

Resultados en vivo desde `data/geo60_heldout_signatures.npz` (`SHA-256`: `efe3befe03b493fde5c70c5bb2d51538c4ea88abfd4946d9943e4adebacf4b4a`, Bootstrap 24 clusters):

| Método (`held_out_organic`, `Q = 120`) | Bytes | Recall@1 | IC 95% (Bootstrap 24 clusters) | MRR | ROC-AUC | Cohen's d |
|---|---:|---:|---|---:|---:|---:|
| **Geo60 (`Z_240 u8`, .npz held-out vivo)** | **1024 B** | **1.0000** | **`[1.0000, 1.0000]`** | **1.0000** | **1.0000** | **+3.50** |
| PCA-32×32 (`f32`) | 4096 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 1.0000 | +3.34 |
| Fourier 2D Contour (`f32`) | 256 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 0.9997 | +1.40 |
| Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9833 | `[0.9583, 1.0000]` | 0.9917 | 0.9924 | +1.06 |
| Hu Moments (`f64`) | 56 B | 0.9667 | `[0.9083, 1.0000]` | 0.9723 | 0.9891 | +7.14 |
| ORB + BFMatcher | 5825 B | 0.5583 | `[0.4167, 0.6917]` | 0.7104 | 0.9435 | +1.95 |
| Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.1333 | `[0.0667, 0.1917]` | 0.2590 | 0.6051 | +0.36 |

- Sub-regímenes `held_out_organic` (`Q=40` cada uno): en `multi_hole_plate`, **Geo60 logra `1.0000` (`d = +4.24`)** frente a `Fourier Multi-Contour` **`0.9500 [0.8750, 1.0000]` (`d = +2.36`)**; en `organic_spline` y `notched_asym`, Geo60 logra `1.0000` con `d = +3.33 / +3.27` frente a `d = +0.76 / +0.76` de `Fourier Multi-Contour`.

### 9. Benchmark público C/AVX2 de ancho de banda DRAM (`avx2_bandwidth_bench.c`, `N = 50,000 × 1024`)

Compilado con `gcc -O3 -march=native -mavx2 avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm` (1 hilo CPU, verificación `Z_240 L1 err=0`, `int8 dot err=0`, `f32 max_abs_err=4.91e-06`):

| Kernel AVX2 (`N = 50,000 × 1024`) | Memoria | p50 (ms) | ns / comp. | p95 (ms) | p99 (ms) | Mops/s | QPS | Ancho de banda efectivo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AVX2 `int8` dot product (`maddubs`+`madd`) | 48.828 MiB | 1.895 | 37.9 ns | 2.246 | 2.323 | 27,019.6 | 527.7 | 25.16 GiB/s (27.02 GB/s) |
| AVX2 $\mathbb{Z}_{240}$ circular L1 (`u8`) | 48.828 MiB | 2.546 | 50.9 ns | 2.967 | 3.063 | 20,108.2 | 392.7 | 18.73 GiB/s (20.11 GB/s) |
| AVX2 `float32` dot product (`fmadd_ps`) | 195.312 MiB | 6.799 | 136.0 ns | 7.454 | 7.494 | 7,530.1 | 147.1 | 28.05 GiB/s (30.12 GB/s) |

> *Aclaración editorial sobre comparaciones laterales:* (a) en el Experimento 2, las `100,000` rotaciones miden integración matricial incremental en `float32`/`float64` (una tabla discreta indexada por `k mod 12` tampoco deriva en múltiplos de `30°`, pero carece de resolución sub-30°); (b) en el Experimento 5B, `17 B` vs. `112 B` por tesela compara una referencia jerárquica implícita contra vértices explícitos de polígono (una pose mínima sin jerarquía ocupa `~9 B`).

---

## Experimento 2 — Cero Deriva Algebraica ($\mathbb{Z}[\zeta_{12}]$ vs. `float32` y `float64`)

### 2A. Cadena de `100,000` rotaciones elementales `+30°`

| Aritmética | Error residual L2 `\|\|P_final - P_exact\|\|_2` | Deriva de norma `\|\|\|P\|\| - 1\|` | Igualdad algebraica | Tiempo total (ms) |
|---|---:|---:|:---:|---:|
| `Z[zeta_12]` entero exacto | `0.000e+00` | `0.000e+00` | Sí | 81.880 |
| `float32` acumulado | `6.231e-08` | `6.019e-08` | No | 176.581 |
| `float64` acumulado | `2.428e-11` | `8.882e-16` | No | 16.153 |

### 2B. Recorridos cerrados del polígono de 14 lados (`7,143` circuitos = `100,002` aristas)

| Aritmética | Error residual de cierre `\|\|P_final - P_0\|\|_2` | Cierre exacto `(0,0,0,0)` | Tiempo total (ms) |
|---|---:|:---:|---:|
| `Z[zeta_12]` entero exacto | `0.000e+00` | Sí | 93.624 |
| `float32` acumulado | `5.960e-08` | No | 153.588 |
| `float64` acumulado | `6.053e-14` | No | 9.701 |

---

## Experimento 3 — Escalabilidad y Latencia en 1 Núcleo de CPU (`p50`, `p95`, `p99`)

### 3A. Extracción de firma Geo60 y Códec Espacial Braille (aceleración nativa Rust activa)

| Operación | p50 (ms) | p95 (ms) | p99 (ms) | Media (ms) | Throughput (ops/s) |
|---|---:|---:|---:|---:|---:|
| Extracción firma Geo60 (256x256 -> 1024 B) | 1.7678 | 2.1787 | 2.2409 | 1.8024 | 554.8 |
| Braille Encode (128x128 bitmap -> UTF-8) | 0.4391 | 0.4850 | 0.5401 | 0.4454 | 2245.2 |
| Braille Decode (UTF-8 -> 128x128 bitmap) | 0.2961 | 0.3368 | 0.4063 | 0.3028 | 3302.5 |
| Braille Round-trip completo (128x128) | 0.7356 | 0.8112 | 0.9207 | 0.7482 | 1336.5 |

### 3B. Latencia de búsqueda en memoria RAM (`N in {100, 1_000, 10_000, 50_000}`)

| Catálogo (N) | RAM Geo60 (MB) | RAM Dense f32 (MB) | Geo60 p50 (ms) | Geo60 p95 (ms) | Geo60 p99 (ms) | Dense f32 p50 (ms) | Dense f32 p95 (ms) | Dense f32 p99 (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.098 | 0.391 | 0.0531 | 0.0687 | 0.0858 | 0.0082 | 0.0112 | 0.0172 |
| 1,000 | 0.977 | 3.906 | 0.5597 | 0.6704 | 1.5388 | 0.0350 | 0.2252 | 2.0127 |
| 10,000 | 9.766 | 39.062 | 8.7662 | 12.1989 | 17.2858 | 0.3118 | 1.2218 | 1.8361 |
| 50,000 | 48.828 | 195.312 | 79.2176 | 104.0475 | 105.8262 | 6.7221 | 8.8060 | 9.1550 |

---

## Experimento 4 — Descomposición Capas Z y Fidelidad Cóncava (`20` composiciones sintéticas)

| Métrica | Resultado | Detalle |
|---|---:|---|
| Precisión separación `z_index` global | 1.0000 | Z=0: 1.0000 · Z=1: 1.0000 · Z>=2: 1.0000 |
| Preservación de perforaciones (huecos) | 1.0000 | 10/10 anillos perforados preservados |
| Estrella 5 puntas (10 vértices exactos: 5 conv + 5 cónc) | 0.9000 | 18/20 (media: 10.10 total, 5.00 cóncavos) |
| Pentágono regular (5 vértices exactos: 5 conv + 0 cónc) | 0.9000 | 9/10 (media: 5.10 total, 0.00 cóncavos) |
| Latencia descomposición Capas Z (`p50 / p95 / p99`) | 43.55 ms | p95=57.02 ms · p99=61.65 ms |

---

## Experimento 5 — Arquitectura de Caché L1/L2 (`LUT[256]`) y Escalado Aperiódico `N_3 -> N_6`

### 5A.1. Eliminación de `DIV` en hot loop modular (`N = 1,000,000` operaciones)

| Anillo | Variante | LUT (B) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (Mops/s) | Speedup vs `% m` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Z_60` | Operador `% m` (`DIV`) | 0 B | 1.2341 | 1.2939 | 1.3599 | 810.31 | 1.00x |
| `Z_60` | Resta sin ramas (`val - m*(val>=m)`) | 0 B | 0.2023 | 0.2223 | 0.2249 | 4943.15 | 6.10x |
| `Z_60` | `LUT[256]` (`cv2.LUT`, L1d) | 256 B | 0.4035 | 0.4174 | 0.4243 | 2478.31 | 3.06x |
| `Z_60` | `LUT[256]` (NumPy gather, L1d) | 256 B | 2.0245 | 2.0503 | 2.0682 | 493.95 | 0.61x |
| `Z_240` | Operador `% m` (`DIV`) | 0 B | 1.3171 | 1.3923 | 1.4023 | 759.24 | 1.00x |
| `Z_240` | Resta sin ramas (`val - m*(val>=m)`) | 0 B | 0.3472 | 0.3645 | 0.3692 | 2880.18 | 3.79x |
| `Z_240` | `LUT[256]` (`cv2.LUT`, L1d) | 256 B | 0.8028 | 0.8606 | 0.8607 | 1245.64 | 1.64x |
| `Z_240` | `LUT[256]` (NumPy gather, L1d) | 256 B | 2.4231 | 2.4864 | 2.4868 | 412.69 | 0.54x |

### 5A.2. Búsqueda en catálogo `N = 50,000` firmas de 1 KB (`LUT[256]`, SIMD y Kernel Nativo C/AVX2 vs. Dense `float32`)

| Método | RAM (MB) | Ahorro RAM | p50 (ms) | Latencia / comp. | p95 (ms) | p99 (ms) | Throughput (Mops/s) | QPS | Speedup vs Geo60 previo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Geo60 previo (`int16` modular) | 48.828 | 4.00x | 76.797 | 1,535.9 ns | 87.794 | 89.329 | 666.7 | 13.0 | 1.00x |
| Geo60 `LUT[256]` (`uint8`, sin DIV) | 48.828 | 4.00x | 30.970 | 619.4 ns | 31.903 | 31.907 | 1653.2 | 32.3 | 2.48x |
| Geo60 `uint8` branchless SIMD (sin DIV) | 48.828 | 4.00x | 15.124 | 302.5 ns | 15.934 | 16.018 | 3385.4 | 66.1 | 5.08x |
| Vector cuantizado `int8` (`1024 B`, misma RAM) | 48.828 | 4.00x | 7.797 | 155.9 ns | 7.938 | 7.942 | 6566.3 | 128.2 | 9.85x |
| Dense 32x32 `float32` (BLAS SGEMM) | 195.312 | 1.00x | 6.389 | 127.8 ns | 8.657 | 8.692 | 8013.9 | 156.5 | 12.02x |
| **Geo60 C/AVX2 nativo (`1 KB u8`, score batch)** | **48.828** | **4.00x** | **1.970** | **39.4 ns** | **2.497** | **2.586** | **25988.1** | **507.6** | **38.98x** |
| **Geo60 C/AVX2 nativo (`1 KB u8`, top-1 fusionado)** | **48.828** | **4.00x** | **1.917** | **38.4 ns** | **2.503** | **2.543** | **26712.4** | **521.7** | **40.07x** |

### 5B. Generaciones aperiódicas `N_3 -> N_6` — Topología Pura $\mathbb{Z}[\zeta_{12}]$ vs. Polígonos `float32` vs. Rendering SDF

| Gen | Teselas | Aristas duales | Topología `Z[zeta_12]` (B) | Topología (ms) | Topo (ns/tesela) | Polígonos `f32` (KB) | Polígonos `f32` (ms) | `f32` (ns/tesela) | Nivel caché `f32` | Píxeles/SDF 256² (ms) | SDF analítico (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `N_3` | 559 | 1,362 | 9,503 | 2.36 | 4227.8 | 61.1 | 0.31 | 552.8 | L2 (`<=512 KB`) | 2.14 | 364.12 |
| `N_4` | 4,401 | 11,412 | 74,817 | 6.19 | 1407.1 | 481.4 | 1.63 | 370.0 | L2 (`<=512 KB`) | 6.39 | 2414.70 |
| `N_5` | 34,649 | 92,754 | 589,033 | 48.30 | 1393.9 | 3,789.7 | 12.87 | 371.3 | L3 (spills L2) | 38.31 | sub-píxel (>10k) |
| `N_6` | 272,791 | 742,556 | 4,637,447 | 499.93 | 1832.7 | 29,836.5 | 105.68 | 387.4 | L3/DRAM ceiling | 270.24 | sub-píxel (>10k) |
