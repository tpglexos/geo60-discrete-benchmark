# Geo60 — Aritmética Entera Exacta en $\mathbb{Z}[\zeta_{12}] \leftrightarrow \mathbb{Z}_{240}$ y Firmas Geométricas de 1024 Bytes en CPU
[![DOI](https://zenodo.org/badge/github/1485864885.svg)](https://doi.org/10.5281/zenodo.24899324)

**Autor:** Tomás Perez Gorojovsky
**Licencia:** [MIT](LICENSE) (suite pública de verificación, baselines, gráficos, demo y benchmark C/AVX2) · **Codificador propietario:** ver [NOTICE.md](NOTICE.md)
**Requisitos:** Python 3.10+ · `numpy` · `opencv-python-headless` · GCC (opcional, para `avx2_bandwidth_bench.c`) · **CPU-Only (sin GPU)**

> Geometric indexing and shape-matching pipelines on CPU face a concrete three-way trade-off: `float32` embeddings consume 4 KB+ per asset and burn 4× DRAM bandwidth, external-contour descriptors (like 2D Fourier) handle single-boundary rotations well but are completely blind to internal holes (`disk` vs. 1/2/3-hole plates), and PCA-aligned grids break on $C_n$-symmetric shapes ($\lambda_1 \approx \lambda_2$).
> Geo60 packs each shape (outer concavities + internal perforations) into a deterministic **1 KB (`1024 B uint8`)** signature in $\mathbb{Z}_{240}$ ($1.5^\circ$ angular bins, max off-grid quantization $\pm 0.75^\circ$) and performs circular L1 matching with zero integer division (`DIV`).
> Across 50,000 signatures (**48.828 MiB**), the CPU L1d cache holds `LUT[256]` (`256 B`) and the query (`1 KB`) while the index streams sequentially from RAM/L3 at `20–27 GB/s` — matching AVX2 `int8` bandwidth and beating AVX2 `float32` (`195.3 MiB`) by ~2.7×–3.6× primarily by moving **4× fewer bytes from DRAM**.
> Zero-drift algebra (`0.000e+0`) holds strictly on exact $C_{12}$ lattice rotations ($+30^\circ$ in $\mathbb{Z}[\zeta_{12}]$), while arbitrary off-grid rotations are quantized to $\mathbb{Z}_{240}$ steps of $1.5^\circ$.
> Everything below — including all Geo60 scores — is computed **live** from real pre-encoded signatures in [`data/geo60_eval_signatures.npz`](data/geo60_eval_signatures.npz) across 36 archetypes and 360 queries per regime with 95% Wilson confidence intervals, zero hardcoded reference tables.

---

## Tesis arquitectónica y precisión matemática

1. **Red exacta $C_{12}$ ($\mathbb{Z}[\zeta_{12}]$) vs. discretización angular $\mathbb{Z}_{240}$:**
   - La deriva algebraica `0.000e+00` tras 100.000 pasos encadenados corresponde **estrictamente** a rotaciones exactas en la red $C_{12}$ (múltiplos de $+30^\circ$ en el anillo ciclotómico $\mathbb{Z}[\zeta_{12}]$: `(-c3, c0, c1 + c3, c2)`, determinante $+1$, cero `sin`/`cos`).
   - Para orientaciones generales de siluetas rasterizadas, $\mathbb{Z}_{240}$ discretiza el círculo en pasos uniformes de **$1.5^\circ$** ($360^\circ / 240$): resuelve sin error de fase las simetrías $C_5 = 72^\circ$ (`48` pasos exactos), $C_8 = 45^\circ$ (`30` pasos) y $C_{12} = 30^\circ$ (`20` pasos), y acota el error máximo de cuantización a **$\le \pm 0.75^\circ$** en ángulos arbitrarios fuera de red (p. ej. `17°` $\to$ `16.5°`, `+0.50°`; `23°` $\to$ `22.5°`, `+0.50°`).
2. **Jerarquía real de memoria L1d / L3 / DRAM (4× menos bytes que `float32`):**
   - La caché **L1d (`32 KiB/núcleo`)** aloja la tabla `LUT[256]` (`256 B`) y la firma de consulta (`1 KB`).
   - El catálogo de **50.000 firmas (`48.828 MiB`)** no vive en L1: fluye secuencialmente desde RAM/L3. Como prueba el benchmark público [avx2_bandwidth_bench.c](avx2_bandwidth_bench.c), tanto `AVX2 Z_240` (`2.55 ms`, `20.1 GB/s`; `1.92 ms` en top-1 fusionado) como `AVX2 int8 dot` (`1.90 ms`, `27.0 GB/s`) están acotados por ancho de banda DRAM y superan a `AVX2 float32` (`6.80 ms`, `195.3 MiB`, `30.1 GB/s`) **porque transfieren 4× menos bytes desde memoria**.
3. **Topología pura separada del rendering:**
   - La expansión jerárquica aperiódica de `272.791` teselas (`N_6`) con su grafo dual exacto de `742.556` aristas ocupa **4,42 MB** en enteros $\mathbb{Z}[\zeta_{12}]$ (`17 B/tesela`) frente a **29,14 MB** en polígonos `float32` (`112 B/tesela`, `6.59×` más memoria).

---

## Arquitectura de caja negra y evaluación en vivo desde `.npz`

```text
  [ 36 Arquetipos Deterministas + 1,460 Consultas (run_reproducible_bench.py) ]
                                    │
                  ┌─────────────────┴─────────────────┐
                  ▼                                   ▼
   [ Firmas reales Geo60 (1024 B u8) ]    [ 6 Baselines Públicos en Vivo ]
   data/geo60_eval_signatures.npz          • Fourier 2D Contour (256 B)
                  │                        • PCA-32×32 f32 (4096 B)
                  ▼                        • Dense 32×32 int8 (1024 B) & f32
   Distancia L1 circular pública Z_240     • ORB + BFMatcher (~2.9 KB)
   (calculada EN VIVO, 0 constantes fijas) • Hu Moments (56 B)
```

El motor de codificación propietario permanece fuera de este repositorio (ver [NOTICE.md](NOTICE.md)). Sin embargo, **no hay ninguna constante fija ni tabla hardcodeada de resultados**: `run_reproducible_bench.py` carga las firmas reales de `1024 B uint8` desde [data/geo60_eval_signatures.npz](data/geo60_eval_signatures.npz) y calcula en vivo todas las distancias, rankings, ROC-AUC, Cohen's $d$ e Intervalos de Confianza del 95% (Wilson).

---

## Demo interactiva sin dependencias (`index.html` / `demo.html`)

Accedé directo en la raíz de GitHub Pages en **https://tpglexos.github.io/geo60-discrete-benchmark/** (servido desde [index.html](index.html), sincronizado byte a byte con [demo.html](demo.html)), o abrí cualquiera de los dos localmente con doble clic (cero servidor, cero CDN, cero dependencias externas).

---

## Reproducción en 1 comando

```bash
# 1. Suite completa en vivo (Pruebas 1 a 4, 36 arquetipos, 360 consultas/régimen, IC 95% Wilson)
pip install -r requirements.txt
python3 run_reproducible_bench.py

# 2. Benchmark público C/AVX2 de ancho de banda DRAM (Z_240 vs. int8 vs. float32)
gcc -O3 -march=native -mavx2 avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm
/tmp/avx2_bandwidth_bench

# 3. Regenerar gráficos SVG y correr auditoría de tests + 0 fugas IP
python3 generate_charts.py
python3 -m unittest test_public_showcase.py test_visual_demo.py -v
```

---

## Resultados visuales y tablas en vivo (AMD Ryzen 7 5700X · 1 hilo CPU · `seed=42`)

![Cache Wall](assets/cache_wall_n3_n6.svg)

![L1 LUT Speedup](assets/l1_lut_speedup.svg)

![Invariance Comparison](assets/invariance_comparison.svg)

### 1. Evaluación en vivo sobre 36 arquetipos y 360 consultas/régimen (IC 95% Wilson · desde `.npz`)

El catálogo incluye 9 arquetipos con **mismo contorno externo y distinta topología de perforaciones** (`disk` vs. `annulus_1hole` vs. `plate_2holes` vs. `plate_3holes`; `sq_solid` vs. `sq_frame_1hole` vs. `sq_plate_2holes`; `hex_solid` vs. `hex_ring_1hole`), 14 pares polígono/estrella y 13 formas cóncavas/asimétricas. Detalle completo y hashes `SHA-256` en [VERIFIED_GEO60_AUDIT.md](VERIFIED_GEO60_AUDIT.md).

| Régimen (`Q = 360`) | Método | Bytes | Recall@1 | IC 95% (Wilson) | MRR | ROC-AUC | Cohen's $d$ |
|---|---|---:|---:|---|---:|---:|---:|
| **Rotación arbitraria** | **Geo60 (`Z_240 u8`, .npz vivo)** | **1024 B** | **0.8806** | `[0.8430, 0.9101]` | **0.9217** | 0.9696 | **+2.17** |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.7028, 0.7919]` | 0.8264 | **0.9868** | +1.04 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6667 | `[0.6164, 0.7134]` | 0.7215 | 0.8814 | +1.54 |
| | ORB + BFMatcher | 2927 B | 0.4278 | `[0.3777, 0.4794]` | 0.5844 | 0.8893 | +2.42 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2472 | `[0.2055, 0.2943]` | 0.3525 | 0.6799 | +0.67 |
| | Hu Moments (`f64`) | 56 B | 0.2278 | `[0.1875, 0.2738]` | 0.3075 | 0.6151 | +2.25 |
| **Escala extrema** (`0.25x..4.0x`) | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | **1.0000** | `[0.9894, 1.0000]` | **1.0000** | **0.9999** | +2.09 |
| | **Geo60 (`Z_240 u8`, .npz vivo)** | **1024 B** | **0.8917** | `[0.8553, 0.9197]` | **0.9304** | 0.9766 | **+2.19** |
| | PCA-32×32 (`f32`) | 4096 B | 0.7611 | `[0.7145, 0.8023]` | 0.7964 | 0.9006 | +1.67 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.7028, 0.7919]` | 0.8264 | 0.9842 | +1.03 |
| | ORB + BFMatcher | 2927 B | 0.4861 | `[0.4349, 0.5376]` | 0.6210 | 0.8959 | +2.41 |
| | Hu Moments (`f64`) | 56 B | 0.3667 | `[0.3185, 0.4176]` | 0.4402 | 0.6840 | +2.23 |
| **Negativos difíciles** (global) | **Geo60 (`Z_240 u8`, .npz vivo)** | **1024 B** | **0.8556** | `[0.8155, 0.8881]` | **0.9231** | **0.9921** | **+2.36** |
| | PCA-32×32 (`f32`) | 4096 B | 0.6972 | `[0.6479, 0.7424]` | 0.7393 | 0.7888 | +0.90 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.5306 | `[0.4790, 0.5815]` | 0.6104 | 0.7607 | +0.80 |
| | ORB + BFMatcher | 2927 B | 0.5306 | `[0.4790, 0.5815]` | 0.6687 | 0.8974 | +1.83 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.4583 | `[0.4076, 0.5100]` | 0.6146 | 0.6973 | +1.24 |
| | Hu Moments (`f64`) | 56 B | 0.0917 | `[0.0660, 0.1259]` | 0.1667 | 0.5289 | +0.22 |
| **Prueba 4: Estrés fuera de $C_{12}$** | **Geo60 (`Z_240 u8`, .npz vivo)** | **1024 B** | **0.8778** | `[0.8399, 0.9077]` | **0.9158** | 0.9667 | **+2.16** |
| (`17°/23°/72°`, escala, trasl., aliasing) | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.7028, 0.7919]` | 0.8264 | **0.9857** | +1.04 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6778 | `[0.6278, 0.7240]` | 0.7302 | 0.8778 | +1.52 |
| | ORB + BFMatcher | 2927 B | 0.3611 | `[0.3132, 0.4120]` | 0.5258 | 0.8753 | +2.18 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2361 | `[0.1952, 0.2826]` | 0.3337 | 0.6792 | +0.68 |
| | Hu Moments (`f64`) | 56 B | 0.1861 | `[0.1493, 0.2296]` | 0.2650 | 0.6013 | +1.99 |

#### Cuándo Fourier 2D supera a Geo60 (y viceversa)

| Subconjunto evaluado | Geo60 (`1024 B`) | Fourier 2D (`256 B`) | PCA-32×32 (`4096 B`) | Conclusión honesta |
|---|---:|---:|---:|---|
| **27 figuras SIN huecos** (`rot_arbitrary`, `Q=270`) | `0.8963` (`242/270`) | **`1.0000` (`270/270`)** | — | **Gana Fourier 2D:** en contornos simples cerrados sin huecos, la FFT compleja es invariante continua exacta y ocupa 4× menos (`256 B`). |
| **Estrella vs. polígono** (`hard_neg`, `Q=180`) | **`0.9167`** (`d=+4.81`) | **`0.9167`** (`d=+3.72`) | `0.6222` (`d=+1.43`) | **Empate en Recall@1 (`AUC 1.0000`):** Fourier 2D usa 4× menos bytes; Geo60 ofrece mayor separación estadística (`d=+4.81` vs. `+3.72`). |
| **9 figuras CON huecos** (`rot_arbitrary`, `Q=90`) | **`0.9444` (`85/90`)** | `0.2222` (`20/90`) | — | **Gana Geo60:** Fourier 2D solo lee el contorno externo y colapsa `disk`/`annulus`/`plate_2`/`plate_3` en el mismo vector. |
| **Pares trampa de huecos** (`hard_neg`, `Q=180`) | **`0.7944`** (`AUC 0.9742`, `d=+1.55`) | **`0.0000`** (`AUC 0.5000`, `d=+0.00`) | `0.7722` (`AUC 0.8173`, `d=+0.59`) | **Gana Geo60:** Fourier 2D cae a azar puro (`0%`) cuando el borde exterior es idéntico; PCA sufre inestabilidad $C_n$ y cuesta `4×` RAM. |

---

### 2. Comparativa justa de ancho de banda DRAM en C/AVX2 (`avx2_bandwidth_bench.c`, `N = 50,000 × 1024`)

Medición pública, autocontenida y verificada con error `0` (`gcc -O3 -march=native -mavx2`, 1 hilo CPU, Ryzen 7 5700X):

| Kernel AVX2 (`N = 50,000 × 1024`) | Memoria | p50 (ms) | ns / comp. | p95 / p99 (ms) | Mops/s | QPS | Ancho de banda DRAM |
|---|---:|---:|---:|---|---:|---:|---:|
| **AVX2 `int8` dot product** (`maddubs` + `madd`) | **48.828 MiB** | **1.895** | **37.9 ns** | `2.246 / 2.323` | **27,019.6** | **527.7** | **25.16 GiB/s (27.02 GB/s)** |
| **AVX2 $\mathbb{Z}_{240}$ circular L1** (`subs`+`min`+`sad`) | **48.828 MiB** | **2.546** | **50.9 ns** | `2.967 / 3.063` | **20,108.2** | **392.7** | **18.73 GiB/s (20.11 GB/s)** |
| **AVX2 `float32` dot product** (`fmadd_ps`, 4× RAM) | 195.312 MiB | 6.799 | 136.0 ns | `7.454 / 7.494` | 7,530.1 | 147.1 | 28.05 GiB/s (30.12 GB/s) |

> **Lectura arquitectónica honesta:** en cómputo puro sobre `48.828 MiB`, `AVX2 int8 dot` (`1.895 ms`) es más rápido que el batch `Z_240` L1 (`2.546 ms`, o `1.917 ms` / `38.4 ns` en modo `top-1` fusionado sin buffer de escritura) porque `Z_240` ejecuta 6 instrucciones SIMD por bloque de 32 B frente a 4 de `maddubs`. La aceleración de **2.67×–3.55× sobre `float32` (`6.799 ms`)** proviene directamente de **transferir 4× menos bytes desde DRAM/L3**, no de magia aritmética — pero a diferencia del `int8` denso (que cae a `24.7%` bajo rotación), los mismos `1024 B` de Geo60 preservan invariancia rotacional y topológica.

En Python/NumPy puro (`run_reproducible_bench.py`, `N = 50,000`): `int16` modular `72.27 ms` $\to$ `LUT[256]` `25.71 ms` $\to$ `uint8` branchless SIMD `12.69 ms` $\to$ `int8` cuantizado `7.39 ms` (`48.8 MiB`) vs. `float32` BLAS SGEMM `6.16 ms` (`195.3 MiB`).

---

### 3. Cero deriva en $C_{12}$ (`100,000` pasos) y cuantización fuera de red $\mathbb{Z}_{240}$ (`Prueba 4`)

- **Red $C_{12}$ ($\mathbb{Z}[\zeta_{12}]$ exacto):** `100,000` rotaciones `+30°` $\to$ error L2 `0.000e+00` (vs. `float32`: `6.231e-08`; `float64`: `2.428e-11`); `7,143` circuitos cerrados `Tile(1,1)` (`100,002` aristas) $\to$ error `0.000e+00`.
- **Cuantización $\mathbb{Z}_{240}$ ($\Delta\theta = 1.5^\circ$, barrido de `36,000` ángulos):** error máximo `0.7500°` (media `0.3750°`). Exacto (`0.00°`) en $C_5 = 72^\circ$ (`48/240`, `star_5_sharp` corr. cíclica `0.9997`), $C_8 = 45^\circ$ (`30/240`) y $C_{12} = 30^\circ$ (`20/240`); acotado en `17°` (`11/240`, `+0.50°`) y `23°` (`15/240`, `+0.50°`).

---

## Signature Contract & Known Failure Modes

> *El codificador Geo60 se trata aquí como caja negra (ver [NOTICE.md](NOTICE.md)). Esta sección especifica las garantías observables del contrato de 1024 B y sus modos de fallo medidos en vivo.*

### Contrato de la firma (`1024 B uint8` en $\mathbb{Z}_{240}$)

- **Formato y determinismo:** `1024` bytes `uint8` en `[0, 239]`, deterministas entre arquitecturas (`x86_64`/`ARM64`) sin estado ni semilla aleatoria.
- **Métrica exacta sin `DIV`:** distancia L1 circular $\sum_{j=0}^{1023} \min(|a_j - b_j|,\; 240 - |a_j - b_j|)$ con error `0` frente a aritmética modular entera.
- **Invariantes:** traslación 2D, escalado uniforme (`0.25x..4.0x`), rotaciones en el plano (exactas en múltiplos de $1.5^\circ$: $C_5/C_8/C_{12}$; acotadas a $\le \pm 0.75^\circ$ fuera de red) y preservación de concavidades y perforaciones internas (número de Betti $\beta_1$).

### Modos de fallo conocidos y sonda morfológica en vivo (`.npz`)

1. **Cierre topológico de huecos por ruido morfológico (medido en vivo en `Prueba 4`):** al aplicar cierre morfológico creciente sobre las 5 figuras perforadas (`annulus_1hole`, `plate_2holes`, `plate_3holes`, `sq_frame_1hole`, `hex_ring_1hole`), Geo60 mantiene **`100%` Recall@1** mientras los huecos sobreviven (`k = 9 px` y `k = 25 px`, `score_gt = 0.9996 / 0.9986`), pero cae a **`60%` en `k = 45 px`** (cuando 2/5 huecos se sellan y mutan directamente a su gemelo sólido `disk`/`sq_solid`) y a **`40%` en `k = 75 px`**.
2. **Contornos simples sin huecos vs. Fourier 2D:** en catálogos de 1 solo contorno externo sin perforaciones (27 formas en `rot_arbitrary`), **Fourier 2D (`256 B`) logra `100.0%` frente a `89.6%` de Geo60**; si tu dominio jamás contiene huecos internos y solo necesita siluetas simples, Fourier 2D es más compacto y preciso.
3. **Oclusión parcial severa (>25–30%):** desplaza el centroide y el perfil radial, degradando la alineación canónica.
4. **Sub-muestreo extremo (`< 16×16` px) o deformación anisotrópica fuerte:** el aliasing aplana concavidades finas y el contrato no cubre estiramientos no uniformes de relación de aspecto ni proyecciones 3D oblicuas.
5. **Cuantización angular fuera de múltiplos de $1.5^\circ$:** error acotado de hasta $\pm 0.75^\circ$ (no apto como registro sub-grado de metrología fina).
