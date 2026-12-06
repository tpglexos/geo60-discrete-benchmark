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
- **Digest SHA-256 de la matriz determinista de baselines públicos (`Prueba 3`, incluye Fourier 2D, PCA-32×32 e `int8` 1024 B):**
  ```text
  aafe3d77500b9bf01267fa97c362ed385bb9b529d81b817e6fc41b523db1cd23
  ```
- **Digest SHA-256 del bloque de estrés angular fuera de $C_{12}$ (`Prueba 4`: $17^\circ, 23^\circ, C_5=72^\circ$, escala $0.75\times\text{--}1.35\times$, traslación y aliasing):**
  ```text
  651c2a0f3dcbc6bf6980bd61cdcb8da3d66d6f507975e45d11831e211ead1c6c
  ```

| Artefacto público verificado | Digest `SHA-256` |
|---|---|
| `run_reproducible_bench.py` | `3bb51a6507cf8da83ac04114df9f93e762f02829269ec96b95dd80cc2ae785c2` |
| `generate_charts.py` | `852cd15a1d8003785afb9983885641d7b299a9edfda2b672f5f2bec04fe89088` |
| `demo.html` | `864a24647c92ae47d3d565d3c0069831bd98ce9aed11f17f586340e93ec27495` |
| `index.html` (idéntico a `demo.html`) | `864a24647c92ae47d3d565d3c0069831bd98ce9aed11f17f586340e93ec27495` |
| `assets/cache_wall_n3_n6.svg` | `c1d1854c0bb4a137b677b2637aa60e03842dbc3dd2389ec04c948bfffea9afea` |
| `assets/l1_lut_speedup.svg` | `ef4af23154921b338f0a87e2ab69d319352ce667ce5af5006cca0ddf803f8f9f` |
| `assets/invariance_comparison.svg` | `a4290f5f0c4505436c939d356fdff892751ff425b1d7324b7060ddd3e26e0e40` |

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

### 6. Endurecimiento de baselines públicos reproducibles (`Fourier 2D`, `PCA-32x32` y `Dense int8 1024 B`, `12` arquetipos)

Resultados reproducibles localmente con `python3 run_reproducible_bench.py` (`SHA-256`: `aafe3d77500b9bf01267fa97c362ed385bb9b529d81b817e6fc41b523db1cd23`):

| Régimen | Método | Bytes/Activo | Recall@1 | MRR | ROC-AUC | Margen (`mu_pos - mu_neg`) | Cohen's d |
|---|---|---:|---:|---:|---:|---:|---:|
| Escala extrema (`Q = 48`) | Fourier 2D Contour (`f32`) | 256 B | 1.0000 | 1.0000 | 0.9973 | +0.0556 | +1.0201 |
| Escala extrema (`Q = 48`) | Dense 32×32 `int8` (igualdad 1 KB) | 1024 B | 1.0000 | 1.0000 | 1.0000 | +0.3270 | +2.0604 |
| Escala extrema (`Q = 48`) | PCA-32×32 (`f32`) | 4096 B | 0.8125 | 0.8569 | 0.9216 | +0.2601 | +1.8172 |
| Rotación arbitraria (`Q = 48`) | Fourier 2D Contour (`f32`) | 256 B | 1.0000 | 1.0000 | 1.0000 | +0.0565 | +1.0348 |
| Rotación arbitraria (`Q = 48`) | Dense 32×32 `int8` (igualdad 1 KB) | 1024 B | 0.3542 | 0.5003 | 0.7061 | +0.1200 | +0.7568 |
| Rotación arbitraria (`Q = 48`) | PCA-32×32 (`f32`) | 4096 B | 0.7917 | 0.8328 | 0.9184 | +0.2500 | +1.6910 |
| Negativos difíciles (`Q = 24`) | Fourier 2D Contour (`f32`) | 256 B | 1.0000 | 1.0000 | 1.0000 | +0.0199 | +7.3707 |
| Negativos difíciles (`Q = 24`) | Dense 32×32 `int8` (igualdad 1 KB) | 1024 B | 0.7083 | 0.7729 | 0.8438 | +0.1823 | +1.8209 |
| Negativos difíciles (`Q = 24`) | PCA-32×32 (`f32`) | 4096 B | 0.8333 | 0.8653 | 0.9236 | +0.2114 | +2.1527 |

### 7. Estrés angular fuera de $C_{12}$ (`Prueba 4`: $17^\circ, 23^\circ, C_5=72^\circ$, escala $0.75\times\text{--}1.35\times$, traslación y aliasing)

Resultados deterministas (`SHA-256`: `651c2a0f3dcbc6bf6980bd61cdcb8da3d66d6f507975e45d11831e211ead1c6c`):
- **Resolución $\mathbb{Z}_{240}$ ($\Delta\theta = 1.5^\circ$):** error máximo en barrido continuo de 36.000 ángulos = `0.7500°` (media `0.3750°`). Exacto (`0.00°`) en $C_5 = 72^\circ$ (`48/240`, `star_5` corr. cíclica `0.9997`), $C_8 = 45^\circ$ (`30/240`) y $C_{12} = 30^\circ$ (`20/240`); acotado en `17°` (`11/240`, `+0.50°`, corr. raster `0.9893`) y `23°` (`15/240`, `+0.50°`, corr. raster `0.9951`).
- **Estrés rasterizado combinado (`Q = 48`):** `Hu Moments` `R@1 = 0.2500` (`d = +1.47`), `Dense 32x32 f32` `0.3958` (`d = +0.90`), `Dense 32x32 int8 (1024 B)` `0.3958` (`d = +0.90`), `ORB` `0.5208` (`d = +2.04`), `PCA-32x32` `0.8333` (`d = +1.57`), `Fourier 2D` `1.0000` (`margin = +0.0563`, `d = +1.03`).

- **PCA-32×32 (`4096 B`):** alinea bien figuras asimétricas, pero su tensor de inercia se vuelve isotrópico ($\lambda_1 \approx \lambda_2$) en siluetas con simetría rotacional $C_n$ ($n \ge 3$), degradando `Recall@1` a `0.7917–0.8333` con `4×` más RAM que Geo60.
- **Fourier 2D sobre contorno (`256 B`):** invariante exacto sobre un contorno externo simple, pero concentra su energía en $|F_1|$ (margen coseno comprimido a `+0.0199` en estrella vs. pentágono y `d = +1.03` en rotación frente a `+0.4325` / `d = +13.47` en Geo60) y no captura huecos internos.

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
