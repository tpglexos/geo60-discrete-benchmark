# Geo60 — Aritmética Entera Exacta en $\mathbb{Z}[\zeta_{12}] \leftrightarrow \mathbb{Z}_{240}$ y Firmas Geométricas de 1024 Bytes en CPU

[![DOI](https://zenodo.org/badge/github/1485864885.svg)](https://doi.org/10.5281/zenodo.24899324)

**Autor:** Tomás Perez Gorojovsky
**Licencia:** [MIT](LICENSE) (suite pública de verificación, baselines, gráficos, demo y benchmark C/AVX2) · **Codificador propietario:** ver [NOTICE.md](NOTICE.md)
**Requisitos:** Python 3.10+ · `numpy` · `opencv-python-headless` · GCC (opcional, para `avx2_bandwidth_bench.c`) · **CPU-Only (sin GPU)**

> Geometric indexing and shape-matching pipelines on CPU face a concrete three-way trade-off: `float32` embeddings consume 4 KB+ per asset and burn 4× DRAM bandwidth, single-contour spectral descriptors (external 2D Fourier) are blind to internal holes (`disk` vs. 1/2/3-hole plates), and PCA-aligned grids break on $C_n$-symmetric shapes ($\lambda_1 \approx \lambda_2$).
> Geo60 packs each shape (outer concavities + internal perforations) into a deterministic **1 KB (`1024 B uint8`)** signature in $\mathbb{Z}_{240}$ ($1.5^\circ$ angular bins, max off-grid quantization $\pm 0.75^\circ$) and performs exact circular L1 matching with zero integer division (`DIV`).
> Across 50,000 signatures (**48.828 MiB**), the CPU L1d cache holds `LUT[256]` (`256 B`) and the query (`1 KB`) while the index streams sequentially from RAM/L3 at `20–27 GB/s` — matching AVX2 `int8` bandwidth and beating AVX2 `float32` (`195.3 MiB`) by ~2.7×–3.6× primarily by moving **4× fewer bytes from DRAM**.
> Every Geo60 metric below is computed **live** from real pre-encoded signatures in [`data/geo60_eval_signatures.npz`](data/geo60_eval_signatures.npz) (36 archetypes, 360 queries/regime) and an unseen out-of-sample set [`data/geo60_heldout_signatures.npz`](data/geo60_heldout_signatures.npz) (`held_out_organic`, `seed=1337`, 24 new shapes, 120 queries), using **cluster block bootstrap 95% CIs (1,000 resamples)** and including a fair hole-aware spectral baseline (`Fourier Multi-Contour + Holes`, `512 B`).

---

## Tesis arquitectónica y precisiones sobre comparaciones laterales

1. **Red exacta $C_{12}$ ($\mathbb{Z}[\zeta_{12}]$) vs. discretización angular $\mathbb{Z}_{240}$:**
   - La deriva algebraica `0.000e+00` tras `100,000` pasos encadenados corresponde **estrictamente** a rotaciones exactas en la red $C_{12}$ (`+30°` en $\mathbb{Z}[\zeta_{12}]$: `(-c3, c0, c1 + c3, c2)`, determinante `+1`).
   - *Aclaración de comparación lateral (deriva):* las `100,000` rotaciones miden **integración matricial incremental en `float32`/`float64`**; una tabla discreta indexada por `k mod 12` también presenta deriva cero en múltiplos de `30°`, aunque carece de resolución angular sub-30° y de composición vectorial en el anillo.
   - Para orientaciones arbitrarias de siluetas rasterizadas, $\mathbb{Z}_{240}$ discretiza el círculo en pasos uniformes de **$1.5^\circ$** ($360^\circ / 240$): exacto en $C_5 = 72^\circ$ (`48` pasos), $C_8 = 45^\circ$ (`30` pasos) y $C_{12} = 30^\circ$ (`20` pasos), y acotado a **$\le \pm 0.75^\circ$** fuera de red (`17°` $\to$ `+0.50°`; `23°` $\to$ `+0.50°`).
2. **Jerarquía real de memoria L1d / L3 / DRAM (4× menos bytes que `float32`):**
   - La caché **L1d (`32 KiB/núcleo`)** aloja `LUT[256]` (`256 B`) y la firma de consulta (`1 KB`); el índice de `50,000` firmas (`48.828 MiB`) fluye desde RAM/L3. Como prueba [avx2_bandwidth_bench.c](avx2_bandwidth_bench.c), la ventaja de `2.7×–3.6×` sobre `AVX2 float32` (`6.80 ms`, `195.3 MiB`) proviene directamente de **transferir 4× menos bytes desde DRAM**.
3. **Topología pura separada del rendering (`N_3 -> N_6`):**
   - La expansión aperiódica de `272,791` teselas (`N_6`) con su grafo dual exacto (`742,556` aristas) ocupa `4.42 MB` en $\mathbb{Z}[\zeta_{12}]$ (`17 B/tesela`) frente a `29.14 MB` en polígonos `float32` (`112 B/tesela`, `6.59×`).
   - *Aclaración de comparación lateral (memoria por tesela):* los **`17 B` vs. `112 B` por tesela** comparan una **referencia jerárquica implícita** (`Z[zeta_12]` origen + orientación) contra **vértices explícitos de polígono** (`14` vértices `float32` materializados); una pose mínima en punto flotante sin jerarquía ni vértices explícitos `(x, y, rot_k)` ocupa `~9 B`.

---

## Arquitectura de caja negra y evaluación en vivo desde `.npz`

```text
  [ Catálogo Base (36 arquetipos, 1,460Q) + Held-Out Fuera de Muestra (24 formas, 120Q) ]
                                    │
                  ┌─────────────────┴───────────────────┐
                  ▼                                     ▼
   [ Firmas reales Geo60 (1024 B u8) ]    [ 7 Baselines Públicos en Vivo ]
   data/geo60_eval_signatures.npz          • Fourier Multi-Contour + Holes (512 B)
   data/geo60_heldout_signatures.npz       • Fourier 2D Contour (256 B)
                  │                        • PCA-32×32 f32 (4096 B)
                  ▼                        • Dense 32×32 int8 (1024 B) & f32
   Distancia L1 circular pública Z_240     • ORB + BFMatcher · Hu Moments (56 B)
   (calculada EN VIVO · Bootstrap 95%)
```

El motor propietario de codificación permanece fuera de este repositorio (ver [NOTICE.md](NOTICE.md)). Todos los resultados — incluyendo Geo60 — se calculan **en vivo** sin tablas ni constantes fijas en [run_reproducible_bench.py](run_reproducible_bench.py).

---

## Demo interactiva sin dependencias (`index.html` / `demo.html`)

Accedé directo en la raíz de GitHub Pages en **https://tpglexos.github.io/geo60-discrete-benchmark/** ([index.html](index.html), espejo byte a byte de [demo.html](demo.html)), o abrí localmente con doble clic (cero CDN, HTML5 Canvas + JS puro).

---

## Reproducción en 1 comando

```bash
# 1. Suite completa en vivo (Pruebas 1 a 5: 36 arquetipos + Held-Out 24 formas, Bootstrap por cluster)
pip install -r requirements.txt
python3 run_reproducible_bench.py

# 2. Benchmark público C/AVX2 de ancho de banda DRAM (Z_240 vs. int8 vs. float32)
gcc -O3 -march=native -mavx2 avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm
/tmp/avx2_bandwidth_bench

# 3. Auditoría de tests aislados y 0 fugas IP
python3 -m unittest test_public_showcase.py test_visual_demo.py -v
```

---

## Resultados en vivo (AMD Ryzen 7 5700X · 1 hilo CPU · Bootstrap por bloque 1,000 remuestreos)

![Cache Wall](assets/cache_wall_n3_n6.svg)

![L1 LUT Speedup](assets/l1_lut_speedup.svg)

![Invariance Comparison](assets/invariance_comparison.svg)

### 1. Catálogo base (`36` arquetipos · `360` consultas/régimen · IC 95% Bootstrap sobre 36 clusters)

Se reemplazan intervalos de Wilson i.i.d. por **Bootstrap por bloque a nivel de los 36 arquetipos** (`1,000` remuestreos con reemplazo, percentiles `2.5` y `97.5`) y se incorpora el baseline espectral justo **`Fourier Multi-Contour + Holes (512 B)`** (`cv2.RETR_CCOMP`: armónicos externos ±32 + armónicos internos ±24 + conteo/ratios de área/layout de huecos).

| Régimen (`Q = 360`) | Método | Bytes | Recall@1 | IC 95% (Bootstrap 36 clusters) | MRR | ROC-AUC | Cohen's $d$ |
|---|---|---:|---:|---|---:|---:|---:|
| **Rotación arbitraria** | Fourier Multi-Contour + Holes (`f32`) | 512 B | **0.9444** | `[0.8611, 1.0000]` | **0.9722** | **0.9987** | +1.17 |
| | **Geo60 (`Z_240 u8`, .npz vivo)** | **1024 B** | **0.8806** | `[0.7777, 0.9639]` | **0.9217** | 0.9696 | **+2.17** |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9868 | +1.04 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6667 | `[0.5528, 0.7750]` | 0.7215 | 0.8814 | +1.54 |
| | ORB + BFMatcher | 2927 B | 0.4278 | `[0.2944, 0.5639]` | 0.5844 | 0.8893 | +2.42 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2472 | `[0.1667, 0.3445]` | 0.3525 | 0.6799 | +0.67 |
| | Hu Moments (`f64`) | 56 B | 0.2278 | `[0.1277, 0.3334]` | 0.3075 | 0.6151 | +2.25 |
| **Escala extrema** (`0.25x..4.0x`) | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | **1.0000** | `[1.0000, 1.0000]` | **1.0000** | **0.9999** | +2.09 |
| | Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9194 | `[0.8306, 0.9861]` | 0.9583 | 0.9961 | +1.17 |
| | **Geo60 (`Z_240 u8`, .npz vivo)** | **1024 B** | **0.8917** | `[0.7917, 0.9722]` | **0.9304** | 0.9766 | **+2.19** |
| | PCA-32×32 (`f32`) | 4096 B | 0.7611 | `[0.6806, 0.8362]` | 0.7964 | 0.9006 | +1.67 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9842 | +1.03 |
| **Negativos difíciles** (global) | Fourier Multi-Contour + Holes (`f32`) | 512 B | **0.8694** | `[0.6688, 1.0000]` | **0.9338** | **1.0000** | **+2.68** |
| | **Geo60 (`Z_240 u8`, .npz vivo)** | **1024 B** | **0.8556** | `[0.6538, 1.0000]` | **0.9231** | 0.9921 | +2.36 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6972 | `[0.5123, 0.8321]` | 0.7393 | 0.7888 | +0.90 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.5306 | `[0.3800, 0.6846]` | 0.6104 | 0.7607 | +0.80 |
| | Fourier 2D Contour (`f32`) | 256 B | 0.4583 | `[0.2500, 0.7500]` | 0.6146 | 0.6973 | +1.24 |
| **Prueba 4: Estrés fuera $C_{12}$** | Fourier Multi-Contour + Holes (`f32`) | 512 B | **0.9444** | `[0.8611, 1.0000]` | **0.9722** | **0.9985** | +1.17 |
| (`17°/23°/72°`, escala, trasl., aliasing) | **Geo60 (`Z_240 u8`, .npz vivo)** | **1024 B** | **0.8778** | `[0.7806, 0.9556]` | **0.9158** | 0.9667 | **+2.16** |
| | Fourier 2D Contour (`f32`) | 256 B | 0.7500 | `[0.6111, 0.8889]` | 0.8264 | 0.9857 | +1.04 |
| | PCA-32×32 (`f32`) | 4096 B | 0.6778 | `[0.5667, 0.7862]` | 0.7302 | 0.8778 | +1.52 |
| | Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.2361 | `[0.1500, 0.3389]` | 0.3337 | 0.6792 | +0.68 |

- **Sub-regímenes de Negativos Difíciles:**
  - `star_vs_polygon` (`Q=180`): empate exacto `0.9167 [0.7500, 1.0000]` (`AUC 1.0000`) entre **Geo60 (`d = +4.81`)**, `Fourier Multi-Contour` (`d = +4.74`) y `Fourier 2D` (`d = +3.72`).
  - `hole_topology` (`Q=180`): **`Fourier Multi-Contour (512 B)` alcanza `0.8222 [0.5000, 1.0000]` (`AUC 1.0000`, `d = +4.59`)** vs. **Geo60 `0.7944 [0.4611, 1.0000]` (`AUC 0.9742`, `d = +1.55`)**, mientras `Fourier 2D` de contorno único colapsa a `0.0000`.

### 2. Prueba 5 — Conjunto Held-Out fuera de muestra (`held_out_organic`, `seed=1337`, `24` formas nuevas, `Q = 120`)

Evaluación completamente fuera de muestra sobre 24 siluetas inéditas (**8 curvas spline orgánicas cerradas + 8 piezas asimétricas con muescas + 8 placas multi-perforadas de 1..4 huecos**, 5 perturbaciones combinadas cada una = `120` consultas, cargadas en vivo desde [data/geo60_heldout_signatures.npz](data/geo60_heldout_signatures.npz) con Bootstrap sobre 24 clusters):

| Método (`held_out_organic`, `Q = 120`) | Bytes | Recall@1 | IC 95% (Bootstrap 24 clusters) | MRR | ROC-AUC | Cohen's $d$ |
|---|---:|---:|---|---:|---:|---:|
| **Geo60 (`Z_240 u8`, .npz held-out vivo)** | **1024 B** | **1.0000** | **`[1.0000, 1.0000]`** | **1.0000** | **1.0000** | **+3.50** |
| PCA-32×32 (`f32`, 4× RAM) | 4096 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 1.0000 | +3.34 |
| Fourier 2D Contour (`f32`) | 256 B | 1.0000 | `[1.0000, 1.0000]` | 1.0000 | 0.9997 | +1.40 |
| Fourier Multi-Contour + Holes (`f32`) | 512 B | 0.9833 | `[0.9583, 1.0000]` | 0.9917 | 0.9924 | +1.06 |
| Hu Moments (`f64`) | 56 B | 0.9667 | `[0.9083, 1.0000]` | 0.9723 | 0.9891 | +7.14 |
| ORB + BFMatcher | 5825 B | 0.5583 | `[0.4167, 0.6917]` | 0.7104 | 0.9435 | +1.95 |
| Dense 32×32 `int8` / `f32` | 1024 / 4096 B | 0.1333 | `[0.0667, 0.1917]` | 0.2590 | 0.6051 | +0.36 |

- **Síntesis honesta (qué demuestran los datos frente a `Fourier Multi-Contour 512 B`):**
  - En el catálogo geométrico base de 36 formas (con intervalos bootstrap solapados), **`Fourier Multi-Contour + Holes (512 B)` iguala o supera a Geo60 en Recall@1** (`0.9444` vs. `0.8806` en rotación; `0.8222` vs. `0.7944` en pares de huecos) ocupando la mitad de bytes (`512 B float32`). *(Nota metodológica: el estadístico $d$ de Cohen se reporta de forma descriptiva dentro de cada métrica y no debe usarse entre escalas distintas — L1 circular vs. coseno — como argumento de superioridad en Recall).*
  - La propuesta de valor verificada de **Geo60** radica en su **arquitectura entera pura**:
    1. **Representación entera compacta de `1024 B uint8` en $\mathbb{Z}[\zeta_{12}] / \mathbb{Z}_{240}$** sin `float32`: en el conjunto inédito fuera de muestra `held_out_organic` (`120/120` frente a `118/120` de `Fourier Multi-Contour 512 B`), el resultado descarta sobreajuste al catálogo sintético y muestra una precisión comparable a un descriptor espectral de `512 B` sin extraer árboles de contornos (`RETR_CCOMP`) ni ejecutar FFTs.
    2. **Verificabilidad pública bit a bit en la capa de comparación:** la identidad bit a bit entre `x86_64`, `ARM64` y navegador JS está probada sobre la capa pública de comparación L1 entera en $\mathbb{Z}_{240}$ (`run_reproducible_bench.py`, `avx2_bandwidth_bench.c` y `demo.html`); por su parte, el determinismo del codificador propietario deriva de su diseño entero sin punto flotante ni dependencias de OpenCV, aunque su binario no se expone públicamente en este repositorio.
    3. **Barrido SIMD directo (`uint8` L1 circular sin `DIV`)** a `1.92 ms` (`38.4 ns/comp.`, `top-1`) / `2.55 ms` (`50.9 ns/comp.`, full scan) sobre `50,000` firmas (`48.83 MiB`), sin extracción jerárquica de contornos ni FFTs en el camino crítico de comparación.

---

### 3. Comparativa justa de ancho de banda DRAM en C/AVX2 (`avx2_bandwidth_bench.c`, `N = 50,000 × 1024`)

Medición pública, autocontenida y verificada con error `0` (`gcc -O3 -march=native -mavx2`, 1 hilo CPU, Ryzen 7 5700X):

| Kernel AVX2 (`N = 50,000 × 1024`) | Memoria | p50 (ms) | ns / comp. | p95 / p99 (ms) | Mops/s | QPS | Ancho de banda DRAM |
|---|---:|---:|---:|---|---:|---:|---:|
| **AVX2 `int8` dot product** (`maddubs` + `madd`) | **48.828 MiB** | **1.895** | **37.9 ns** | `2.246 / 2.323` | **27,019.6** | **527.7** | **25.16 GiB/s (27.02 GB/s)** |
| **AVX2 $\mathbb{Z}_{240}$ circular L1** (`subs`+`min`+`sad`) | **48.828 MiB** | **2.546** | **50.9 ns** | `2.967 / 3.063` | **20,108.2** | **392.7** | **18.73 GiB/s (20.11 GB/s)** |
| **AVX2 `float32` dot product** (`fmadd_ps`, 4× RAM) | 195.312 MiB | 6.799 | 136.0 ns | `7.454 / 7.494` | 7,530.1 | 147.1 | 28.05 GiB/s (30.12 GB/s) |

> **Lectura arquitectónica:** la aceleración de **2.67×–3.55× sobre `float32` (`6.799 ms`)** (`2.546 ms` full L1 / `1.917 ms` top-1 fusionado) proviene de **mover 4× menos bytes desde DRAM/L3** (`48.828 MiB` vs. `195.312 MiB`), igualando el techo de ancho de banda de `AVX2 int8` (`1.895 ms`) pero reteniendo invariancia rotacional (`88.1%–100%` vs. `13.3%–24.7%` de Dense `int8`).

---

## Signature Contract & Known Failure Modes

> *El codificador Geo60 se expone únicamente como caja negra (ver [NOTICE.md](NOTICE.md)). Detalle completo y digests `SHA-256` en [VERIFIED_GEO60_AUDIT.md](VERIFIED_GEO60_AUDIT.md).*

### Contrato de la firma (`1024 B uint8` en $\mathbb{Z}_{240}$)

- **Formato y determinismo:** `1024` bytes `uint8` en `[0, 239]`, deterministas entre arquitecturas (`x86_64`/`ARM64`) sin estado ni semilla aleatoria.
- **Métrica exacta sin `DIV`:** distancia L1 circular $\sum_{j=0}^{1023} \min(|a_j - b_j|,\; 240 - |a_j - b_j|)$ con error `0` frente a aritmética modular entera.
- **Invariantes:** traslación 2D, escalado uniforme (`0.25x..4.0x`), rotaciones en el plano (exactas en pasos de $1.5^\circ$: $C_5/C_8/C_{12}$; acotadas a $\le \pm 0.75^\circ$ fuera de red) y preservación de concavidades y perforaciones internas ($\beta_1$).

### Modos de fallo conocidos y trade-offs medidos en vivo

1. **Cierre topológico de huecos por ruido morfológico (`Prueba 4`):** `R@1 = 1.00` en `k = 9 px` y `25 px` (`0/5` colapsados), cae a **`0.60` en `k = 45 px`** (`2/5` huecos sellados mutan al gemelo sólido) y a **`0.40` en `k = 75 px`**.
2. **Descriptores espectrales conscientes de huecos (`Fourier Multi-Contour 512 B`):** si tu aplicación admite punto flotante (`float32`), extracción jerárquica de contornos y FFTs, `Fourier Multi-Contour` iguala o supera en Recall@1 sobre plantillas geométricas limpias con `512 B` (la mitad de bytes); Geo60 se elige cuando priman la representación entera pura (`uint8`), el determinismo bit a bit sin `float32`, el barrido SIMD directo y la robustez en formas orgánicas multi-perforadas (`1.0000` vs. `0.9833` en `held_out_organic`).
3. **Oclusión parcial severa (>25–30%), sub-muestreo extremo (`< 16×16` px) y deformación anisotrópica/perspectiva:** degradan el centroide, aplanan concavidades finas o rompen la similitud 2D.
4. **Cuantización angular fuera de múltiplos de $1.5^\circ$:** error acotado $\le \pm 0.75^\circ$ (no apto para registro metrológico sub-grado).
