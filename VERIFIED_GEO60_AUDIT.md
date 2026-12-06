# Auditoría Verificada de Métricas Geo60 (`VERIFIED_GEO60_AUDIT`)

**Autor:** Tomás Perez Gorojovsky
**Fecha de corrida auditada (UTC):** `2026-12-06T05:31:05.199036+00:00`
**Semilla determinista:** `seed=42`
**Hardware y software de referencia:** AMD Ryzen 7 5700X (8 núcleos: L1d 32 KiB/core, L2 512 KiB/core, L3 32 MiB) · Python `3.12.3` · OpenCV `4.13.0` · NumPy `2.4.3` · Linux `x86_64` (CPU-Only, 1 hilo en mediciones de latencia)

## Sello criptográfico de integridad del reporte JSON original

- **Algoritmo:** `SHA-256`
- **Artefacto sellado:** `geo60_benchmark_report.json` (corrida íntegra de los 5 experimentos)
- **Digest SHA-256:**
  ```text
  be942efb79617ce972eb4f0f7d9ebbc45577f2ca59a1f002cadf2ef745aec454
  ```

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

### 5A.2. Búsqueda en catálogo `N = 50,000` firmas de 1 KB (`LUT[256]` vs. `int16` previo vs. Dense `float32`)

| Método | RAM (MB) | Ahorro RAM | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (Mops/s) | QPS | Speedup vs Geo60 previo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Geo60 previo (`int16` modular) | 48.828 | 4.00x | 76.797 | 87.794 | 89.329 | 666.7 | 13.0 | 1.00x |
| Geo60 `LUT[256]` (`uint8`, sin DIV) | 48.828 | 4.00x | 30.970 | 31.903 | 31.907 | 1653.2 | 32.3 | 2.48x |
| Geo60 `uint8` branchless SIMD (sin DIV) | 48.828 | 4.00x | 15.124 | 15.934 | 16.018 | 3385.4 | 66.1 | 5.08x |
| Dense 32x32 `float32` (BLAS SGEMM) | 195.312 | 1.00x | 6.389 | 8.657 | 8.692 | 8013.9 | 156.5 | 12.02x |

### 5B. Generaciones aperiódicas `N_3 -> N_6` — Topología Pura $\mathbb{Z}[\zeta_{12}]$ vs. Polígonos `float32` vs. Rendering SDF

| Gen | Teselas | Aristas duales | Topología `Z[zeta_12]` (B) | Topología (ms) | Topo (ns/tesela) | Polígonos `f32` (KB) | Polígonos `f32` (ms) | `f32` (ns/tesela) | Nivel caché `f32` | Píxeles/SDF 256² (ms) | SDF analítico (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `N_3` | 559 | 1,362 | 9,503 | 2.36 | 4227.8 | 61.1 | 0.31 | 552.8 | L2 (`<=512 KB`) | 2.14 | 364.12 |
| `N_4` | 4,401 | 11,412 | 74,817 | 6.19 | 1407.1 | 481.4 | 1.63 | 370.0 | L2 (`<=512 KB`) | 6.39 | 2414.70 |
| `N_5` | 34,649 | 92,754 | 589,033 | 48.30 | 1393.9 | 3,789.7 | 12.87 | 371.3 | L3 (spills L2) | 38.31 | sub-píxel (>10k) |
| `N_6` | 272,791 | 742,556 | 4,637,447 | 499.93 | 1832.7 | 29,836.5 | 105.68 | 387.4 | L3/DRAM ceiling | 270.24 | sub-píxel (>10k) |
