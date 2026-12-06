# Geo60 — Aritmética Entera Exacta en $\mathbb{Z}[\zeta_{12}] \leftrightarrow \mathbb{Z}_{240}$ y Firmas Geométricas de 1024 Bytes en CPU

**Autor:** Tomás Perez Gorojovsky
**Requisitos:** Python 3.10+ · `numpy` · `opencv-python-headless` · **CPU-Only (sin GPU)**

> Geometric indexing and shape-matching pipelines on CPU break down in three concrete ways: dense `float32` embeddings consume 4 KB+ per asset and thrash L2/L3 caches, classical descriptors collapse under arbitrary rotation or concave traps (like a 5-point star vs. a regular pentagon), and chained floating-point transforms accumulate drift.
> Geo60 solves all three without a GPU by packing every shape into a deterministic **1 KB (`1024 B uint8`)** signature and running exact integer arithmetic with **zero numerical drift** across 100,000 chained steps.
> Modular comparison avoids integer division (`DIV`), keeping lookup tables inside CPU L1 cache and streaming 50,000 signatures (**48.8 MB**, 4× less RAM than `float32`) in under 2 ms on a single desktop CPU core via native AVX2 integer instructions.
> The result is deterministic, bit-exact geometric retrieval that runs faster than `float32` BLAS SGEMM at a quarter of the memory footprint.
> This repository contains the standalone verification suite, classical CPU baselines, and SHA-256 audited benchmarks so you can reproduce every number locally in one command.

---

## Tesis arquitectónica

Los sistemas clásicos de visión e indexación geométrica pagan dos costos estructurales: deriva de punto flotante en transformaciones encadenadas y embeddings densos `float32` (4 KB o más por activo) que saturan la jerarquía de caché L2/L3 y colapsan ante rotaciones sin entrenamiento costoso.

**Geo60** invierte ese diseño trabajando completamente en aritmética entera exacta y memoria compacta alineada a caché L1/L2:

1. **Geometría exacta sin deriva en la red $C_{12}$ ($\mathbb{Z}[\zeta_{12}]$) y discretización angular $\mathbb{Z}_{240}$:**
   Cada punto del plano se representa como una tupla de 4 enteros `(c0, c1, c2, c3)` en el anillo ciclotómico $\mathbb{Z}[\zeta_{12}]$ ($\zeta = e^{i\pi/6}$, $\zeta^4 = \zeta^2 - 1$). La deriva algebraica `0.000e+00` tras 100.000 pasos encadenados corresponde a rotaciones exactas en la red $C_{12}$ (múltiplos de $+30^\circ$: `(-c3, c0, c1 + c3, c2)`, determinante $+1$). Para orientaciones generales, el anillo $\mathbb{Z}_{240}$ discretiza el círculo en pasos exactos de **$1.5^\circ$** ($360^\circ / 240$): resuelve sin error de fase las simetrías $C_5 = 72^\circ$ (`48` pasos), $C_8 = 45^\circ$ (`30` pasos) y $C_{12} = 30^\circ$ (`20` pasos), y acota el error máximo de cuantización a **$\le \pm 0.75^\circ$** en ángulos arbitrarios fuera de la red (p. ej. `17°` $\to$ `16.5°`, error `+0.50°`; `23°` $\to$ `22.5°`, error `+0.50°`).
2. **Firmas deterministas de 1024 bytes en $\mathbb{Z}_{240}$ y jerarquía real de caché L1/L3/RAM:**
   Cada silueta se codifica en una firma determinista de **1024 bytes `uint8`** en $\mathbb{Z}_{240}$ ($240 = 4\times 60 = 20\times 12$). La **caché L1d** (`32 KiB/núcleo`) aloja permanentemente la tabla `LUT[256]` (`256 B`) y la firma de consulta (`1 KB`), mientras el índice de **50.000 firmas (`48.828 MB`, 4× menos RAM que `float32`)** fluye secuencialmente desde RAM/L3 a **`24.9 GiB/s`** (`38.4 ns/comp.` en 1 núcleo CPU con C/AVX2, eliminando la instrucción `DIV`).
3. **Topología pura separada del rendering:**
   La expansión jerárquica aperiódica de 272.791 teselas (`N_6`) con su grafo dual exacto de 742.556 aristas ocupa **4,42 MB** en enteros $\mathbb{Z}[\zeta_{12}]$ (`17 B/tesela`) frente a **29,14 MB** en polígonos `float32` (`112 B/tesela`, 6,59× más memoria), aislando la topología de la presión de caché L2/L3 del renderizado.

---

## Arquitectura de caja negra (repositorios público vs. propietario)

```text
  [ Entrada: SVG / PNG / JPG / Silueta ]
                    │
                    ▼
   ┌───────────────────────────────────────────────────────────┐
   │  NÚCLEO PROPIETARIO GEO60 (Caja Negra — Ver NOTICE.md)    │
   │  • Codificador geométrico 1024 B en Z_240                 │
   │  • Proyecciones hiperdimensionales & códec espacial       │
   │  • Descomposición jerárquica de Capas Z y concavidades    │
   └──────────────────────────────┬────────────────────────────┘
                                  │ Firma determinista 1024 B (uint8)
                                  ▼
   ┌───────────────────────────────────────────────────────────┐
   │  SUITE PÚBLICA VERIFICABLE (este repositorio)             │
   │  • Prueba 1: Álgebra Z[zeta_12] vs float32/64 + N_3..N_6  │
   │  • Prueba 2: Hot loops LUT[256] / SIMD sin DIV + 50k RAM  │
   │  • Prueba 3: Baselines públicos (Hu, ORB, Dense f32)      │
   │  • Auditoría sellada con SHA-256 (VERIFIED_GEO60_AUDIT)   │
   └───────────────────────────────────────────────────────────┘
```

El motor de codificación propietario se mantiene fuera de este repositorio (ver [NOTICE.md](NOTICE.md)). Aquí se publica todo lo necesario para que cualquier ingeniero o revisor audite en su propia CPU las propiedades algebraicas de $\mathbb{Z}[\zeta_{12}]$, el rendimiento real de `LUT[256]` / SIMD `uint8` en caché L1/L2 y el comportamiento exacto de los baselines clásicos frente a negativos difíciles.

---

## Demo interactiva sin dependencias (`index.html` / `demo.html`)

Accedé directo en la raíz de GitHub Pages en **https://tpglexos.github.io/geo60-discrete-benchmark/** (servido desde [index.html](index.html), sincronizado byte a byte con [demo.html](demo.html)), o abrí cualquiera de los dos con doble clic local en tu navegador (cero servidor, cero CDN, cero dependencias externas) para explorar en vivo:

- **Duelo visual y métricas auditadas:** firma fija de **1024 B**, latencia nativa C/AVX2 en CPU de **38.4 ns/comparación** (`1.92 ms` para `50,000` firmas de `1 KB`, `26,712 Mops/s`) frente a OpenCV (`ORB` / `Hu`) y NumPy (`Dense 32×32 f32`).
- **Deriva $\mathbb{Z}[\zeta_{12}]$ vs. `float32`** y teselado aperiódico Spectre encastrado borde con borde en canvas interactivo.
- **Trampa topológica convexa** (estrella de 5 puntas vs. pentágono regular) contrastando la envolvente convexa clásica frente a la lectura cóncava de Geo60.

---

## Reproducción en 1 comando

```bash
pip install -r requirements.txt
python3 run_reproducible_bench.py
```

Para regenerar los 3 gráficos vectoriales SVG (`assets/*.svg`, solo `stdlib`) y correr la auditoría completa anti-fuga y de equivalencia:

```bash
python3 generate_charts.py
python3 -m unittest test_public_showcase.py test_visual_demo.py -v
```

---

## Resultados visuales y tablas consolidadas (AMD Ryzen 7 5700X · 1 hilo CPU · `seed=42`)

![Cache Wall](assets/cache_wall_n3_n6.svg)

![L1 LUT Speedup](assets/l1_lut_speedup.svg)

![Invariance Comparison](assets/invariance_comparison.svg)

### 1. Recuperación geométrica e invariancia (16 arquetipos, negativos difíciles)

Detalle completo y sello SHA-256 en [VERIFIED_GEO60_AUDIT.md](VERIFIED_GEO60_AUDIT.md).

| Régimen | Método | Bytes/Activo | Recall@1 | MRR | ROC-AUC | Cohen's $d$ |
|---|---|---:|---:|---:|---:|---:|
| **Escala extrema** (`0.25x..4.0x`) | **Geo60 (`Z_240 u8`, auditado)** | **1024 B** | **0.9844** | **0.9855** | **0.9885** | **+2.51** |
| | Fourier 2D Contour (`f32`, suite pública) | 256 B | 1.0000 | 1.0000 | 0.9973 | +1.02 |
| | Dense 32×32 `int8` (igualdad 1 KB, pública) | 1024 B | 1.0000 | 1.0000 | 1.0000 | +2.06 |
| | PCA-32×32 (`f32`, suite pública) | 4096 B | 0.8125 | 0.8569 | 0.9216 | +1.82 |
| | Hu Moments (`f64`) | 56 B | 0.4844 | 0.5896 | 0.7629 | +2.63 |
| | ORB + BFMatcher | 3448 B | 0.4531 | 0.6303 | 0.8563 | +1.87 |
| | Dense 32×32 (`f32`) | 4096 B | 1.0000 | 1.0000 | 1.0000 | +2.17 |
| **Rotaciones arbitrarias** (`17°..133°`) | **Geo60 (`Z_240 u8`, auditado)** | **1024 B** | **0.9844** | **0.9855** | **0.9885** | **+2.54** |
| | Fourier 2D Contour (`f32`, suite pública) | 256 B | 1.0000 | 1.0000 | 1.0000 | +1.03 |
| | Dense 32×32 `int8` (igualdad 1 KB, pública) | 1024 B | 0.3542 | 0.5003 | 0.7061 | +0.76 |
| | PCA-32×32 (`f32`, suite pública) | 4096 B | 0.7917 | 0.8328 | 0.9184 | +1.69 |
| | Hu Moments (`f64`) | 56 B | 0.3281 | 0.4529 | 0.6671 | +2.30 |
| | ORB + BFMatcher | 3448 B | 0.5312 | 0.6932 | 0.8761 | +1.98 |
| | Dense 32×32 (`f32`) | 4096 B | 0.2969 | 0.4294 | 0.6750 | +0.66 |
| **JPEG + fondo sólido** (`q=85,65,45`) | **Geo60 (`Z_240 u8`, auditado)** | **1024 B** | **1.0000** | **1.0000** | **1.0000** | **+2.60** |
| | Hu Moments (`f64`) | 56 B | 0.4583 | 0.5647 | 0.7313 | +2.47 |
| | ORB + BFMatcher | 3448 B | 0.9792 | 0.9896 | 0.9809 | +5.97 |
| | Dense 32×32 (`f32`) | 4096 B | 1.0000 | 1.0000 | 1.0000 | +2.17 |
| **Negativos difíciles** (estrella vs. polígono) | **Geo60 (`Z_240 u8`, auditado)** | **1024 B** | **1.0000** | **1.0000** | **1.0000** | **+13.47** |
| | Fourier 2D Contour (`f32`, suite pública) | 256 B | 1.0000 | 1.0000 | 1.0000 | +7.37 |
| | Dense 32×32 `int8` (igualdad 1 KB, pública) | 1024 B | 0.7083 | 0.7729 | 0.8438 | +1.82 |
| | PCA-32×32 (`f32`, suite pública) | 4096 B | 0.8333 | 0.8653 | 0.9236 | +2.15 |
| | Hu Moments (`f64`) | 56 B | 0.2333 | 0.3847 | 0.6111 | +0.45 |
| | ORB + BFMatcher | 3448 B | 0.7333 | 0.8528 | 1.0000 | +3.15 |
| | Dense 32×32 (`f32`) | 4096 B | 0.7333 | 0.7969 | 0.8733 | +2.10 |

> *Lectura técnica de los nuevos baselines exigentes (`run_reproducible_bench.py`, 12 arquetipos reproducibles):* **PCA-32×32 (`4096 B`)** mejora notablemente sobre la grilla cruda en rotación (`0.7917` vs. `0.3542`), pero falla en ~17–21% de las consultas porque toda silueta con simetría rotacional $C_n$ ($n \ge 3$) presenta tensor de inercia isotrópico ($\lambda_1 \approx \lambda_2$), volviendo indefinido su eje principal. **Fourier 2D sobre contorno (`256 B`)** logra invariancia exacta en siluetas simples de un solo contorno externo, pero concentra la energía en el primer armónico $|F_1|$, comprimiendo su margen coseno (`+0.0199` en negativos difíciles, `d = +1.03` en rotación frente a `d = +2.54` / `+13.47` de Geo60) e ignorando huecos internos (perforaciones).

### 2. Cero deriva algebraica ($100{,}000$ pasos) y escalado aperiódico $N_3 \to N_6$

| Prueba | Aritmética | Error residual L2 | Cierre exacto |
|---|---|---:|:---:|
| 100.000 rotaciones `+30°` | **`Z[zeta_12]` entero exacto** | **`0.000e+00`** | **Sí** |
| | `float32` acumulado | `6.231e-08` | No |
| | `float64` acumulado | `2.428e-11` | No |
| 7.143 circuitos cerrados de 14 lados (100.002 aristas) | **`Z[zeta_12]` entero exacto** | **`0.000e+00`** | **Sí** |
| | `float32` acumulado | `5.960e-08` | No |
| | `float64` acumulado | `6.053e-14` | No |

### 3. Caché L1d (`LUT[256]`) y búsqueda sobre $N = 50{,}000$ firmas de 1 KB

| Método ($N = 50{,}000$) | RAM (MB) | Ahorro RAM | p50 (ms) | Latencia / comp. | Throughput (Mops/s) | Speedup vs `int16` |
|---|---:|---:|---:|---:|---:|---:|
| Escaneo modular `int16` previo | 48.828 | 4.00x | 76.80 | 1,536.0 ns | 666.7 | 1.00x |
| **`LUT[256]` (`uint8`, sin DIV, L1d)** | **48.828** | **4.00x** | **30.97** | **619.4 ns** | **1,653.2** | **2.48x** |
| **`uint8` branchless SIMD (NumPy, sin DIV)** | **48.828** | **4.00x** | **15.12** | **302.5 ns** | **3,385.4** | **5.08x** |
| Vector cuantizado `int8` (`1024 B`, misma RAM) | 48.828 | 4.00x | 7.80 | 155.9 ns | 6,566.3 | 9.85x |
| Dense 32×32 `float32` (BLAS SGEMM) | 195.312 | 1.00x | 6.39 | 127.8 ns | 8,013.9 | 12.02x |
| **Geo60 C/AVX2 nativo (`1 KB uint8`, score batch)** | **48.828** | **4.00x** | **1.97** | **39.4 ns** | **25,988.1** | **38.98x** |
| **Geo60 C/AVX2 nativo (`1 KB uint8`, top-1 fusionado)** | **48.828** | **4.00x** | **1.92** | **38.4 ns** | **26,712.4** | **40.07x** |

> *Nota de arquitectura de memoria (`1 KB uint8` C/AVX2 nativo, 1 hilo CPU, error 0 bit-exacto):* la caché **L1d (`32 KiB`)** aloja la `LUT[256]` (`256 B`) y la firma de consulta (`1 KB`), mientras los **48.828 MB** del índice fluyen desde RAM/L3 a **`24.9 GiB/s`**. A igualdad exacta de RAM (`48.828 MB`), Geo60 C/AVX2 (`38.4 ns/comp.`, `1.917 ms`, `26,712.4 Mops/s`, `521.7 QPS`) es **4.07× más rápido** que el escaneo cuantizado `int8` de `1024 B` (`7.80 ms`) y **3.24×–3.33× más rápido** que Dense `float32` BLAS SGEMM (`6.39 ms`, `195.3 MB`).

### 4. Estrés angular fuera de red $C_{12}$ (`Prueba 4`: $17^\circ, 23^\circ, C_5=72^\circ$, escala $0.75\times\text{--}1.35\times$, traslación y aliasing)

Verificación determinista en `run_reproducible_bench.py` (`SHA-256`: `651c2a0f3dcbc6bf6980bd61cdcb8da3d66d6f507975e45d11831e211ead1c6c`, barrido continuo de 36.000 ángulos en `[0°, 360°)` con error máximo exacto `0.7500°` y media `0.3750°`):

| Ángulo evaluado | Paso $\mathbb{Z}_{240}$ ($\Delta\theta = 1.5^\circ$) | Ángulo reconstruido | Error de fase | Estado |
|---|---:|---:|---:|---|
| $72^\circ$ (simetría $C_5$) | `48 / 240` | `72.0°` | `0.00°` | Exacto (`star_5` corr. cíclica `0.9997`) |
| $45^\circ$ (simetría $C_8$) | `30 / 240` | `45.0°` | `0.00°` | Exacto |
| $30^\circ$ (red $C_{12}$) | `20 / 240` | `30.0°` | `0.00°` | Exacto |
| $17^\circ$ (fuera de $C_{12}$) | `11 / 240` | `16.5°` | `+0.50°` | Acotado ($\le \pm 0.75^\circ$, corr. raster `0.9893`) |
| $23^\circ$ (fuera de $C_{12}$) | `15 / 240` | `22.5°` | `+0.50°` | Acotado ($\le \pm 0.75^\circ$, corr. raster `0.9951`) |

Bajo estrés rasterizado combinado (`Q = 48`: rotaciones `17°/23°/72°`, escala `0.75x..1.35x`, traslación `(±5..±9) px` y aliasing), los baselines a igualdad de 1 KB (`Dense 32×32 int8`) caen a `Recall@1 = 0.3958` (`d = +0.90`), `Hu` cae a `0.2500`, `ORB` a `0.5208` y `PCA-32×32` a `0.8333` (por degeneración isotrópica $C_n$).

---

## Signature Contract & Known Failure Modes

> *El motor de codificación Geo60 se expone en este repositorio únicamente como contrato de caja negra (ver [NOTICE.md](NOTICE.md)). Esta sección fija qué garantiza la firma de 1024 bytes y dónde falla por diseño.*

### Contrato de la firma (`1024 B uint8` en $\mathbb{Z}_{240}$)

- **Formato y determinismo:** cada silueta produce exactamente `1024` enteros sin signo en `[0, 239]` (`1 KB` fijo). La misma entrada produce siempre los mismos 1024 bytes en cualquier CPU (`x86_64` / `ARM64`), sin estado oculto ni semilla aleatoria.
- **Métrica exacta sin división:** la distancia entre dos firmas es la norma L1 circular en $\mathbb{Z}_{240}$, $\sum_{j=0}^{1023} \min(|a_j - b_j|,\; 240 - |a_j - b_j|)$, computable en enteros exactos (error `0` frente a referencia modular) sin `DIV` ni punto flotante.
- **Invariantes garantizados:** invariancia a traslación 2D, escalado uniforme (`0.25x..4.0x` auditado), rotaciones en el plano (exactas en pasos de $1.5^\circ$ — incluyendo $C_5=72^\circ$, $C_8=45^\circ$, $C_{12}=30^\circ$ — y acotadas a $\le \pm 0.75^\circ$ en ángulos arbitrarios) y preservación de concavidades y huecos internos (perforaciones).
- **Alcance de la deriva cero:** la deriva residual `0.000e+00` corresponde estrictamente a la aritmética entera del anillo $\mathbb{Z}[\zeta_{12}]$ (rotaciones en la red $C_{12}$ de $+30^\circ$ y desplazamientos sobre vectores unitarios del anillo), no a rasterizaciones arbitrarias fuera de red.

### Modos de fallo conocidos (`Known Failure Modes`)

1. **Oclusión parcial severa (>25–30% de pérdida de silueta):** al faltar una fracción grande del contorno se desplazan el centroide y el perfil radial global, degradando la alineación canónica y el score circular frente a la silueta íntegra.
2. **Cierre topológico de huecos por ruido morfológico o baja resolución:** si un artefacto de compresión, dilatación o escaneo sella un canal/perforación interna (alterando el número de Betti $\beta_1$), la descomposición jerárquica registra una topología distinta.
3. **Sub-muestreo extremo (`< 16×16` px de silueta útil):** el aliasing de rasterización colapsa valles cóncavos finos sobre la envolvente convexa antes de entrar al codificador.
4. **Deformación anisotrópica o perspectiva fuerte:** el contrato cubre transformaciones de similitud 2D (traslación, escala uniforme, rotación), no estiramientos no uniformes de relación de aspecto ni proyecciones 3D oblicuas.
5. **Cuantización angular fuera de múltiplos de $1.5^\circ$:** ángulos arbitrarios introducen un desfase acotado de hasta $\pm 0.75^\circ$ (p. ej. `+0.50°` en `17°` y `23°`), perceptible solo cuando se requiere registro sub-grado de alta precisión metrológica.
