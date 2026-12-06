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

1. **Geometría exacta sin deriva en $\mathbb{Z}[\zeta_{12}]$:**
   Cada punto del plano se representa como una tupla de 4 enteros `(c0, c1, c2, c3)` en el anillo ciclotómico $\mathbb{Z}[\zeta_{12}]$ ($\zeta = e^{i\pi/6}$, $\zeta^4 = \zeta^2 - 1$). La rotación elemental $+30^\circ$ es exactamente `(-c3, c0, c1 + c3, c2)` — cero llamadas a `sin`/`cos`, determinante estrictamente $+1$ y error residual `0.000e+00` tras 100.000 pasos encadenados.
2. **Firmas deterministas de 1024 bytes en $\mathbb{Z}_{240}$ (ahorro 4× de RAM):**
   Cada silueta se codifica en una firma irreversible de **1024 bytes `uint8`** en $\mathbb{Z}_{240}$ ($240 = 4\times 60 = 20\times 12$). Un catálogo de **50.000 firmas ocupa 48,8 MB** (contra **195,3 MB** en `float32`). La comparación circular en $\mathbb{Z}_{240}$ elimina la instrucción entera `DIV` mediante una tabla `LUT[256]` de 256 bytes residente 100% en caché L1d o aritmética SIMD `uint8` sin ramas.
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

## Demo interactiva sin dependencias (`demo.html`)

Abrí **[demo.html](demo.html)** con doble clic en cualquier navegador moderno (cero servidor, cero CDN, cero dependencias externas) para explorar en vivo:

- **Deriva $\mathbb{Z}[\zeta_{12}]$ vs. `float32`** y teselado aperiódico Spectre paso a paso en canvas interactivo.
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
| | Hu Moments (`f64`) | 56 B | 0.4844 | 0.5896 | 0.7629 | +2.63 |
| | ORB + BFMatcher | 3448 B | 0.4531 | 0.6303 | 0.8563 | +1.87 |
| | Dense 32×32 (`f32`) | 4096 B | 1.0000 | 1.0000 | 1.0000 | +2.17 |
| **Rotaciones arbitrarias** (`17°..133°`) | **Geo60 (`Z_240 u8`, auditado)** | **1024 B** | **0.9844** | **0.9855** | **0.9885** | **+2.54** |
| | Hu Moments (`f64`) | 56 B | 0.3281 | 0.4529 | 0.6671 | +2.30 |
| | ORB + BFMatcher | 3448 B | 0.5312 | 0.6932 | 0.8761 | +1.98 |
| | Dense 32×32 (`f32`) | 4096 B | 0.2969 | 0.4294 | 0.6750 | +0.66 |
| **JPEG + fondo sólido** (`q=85,65,45`) | **Geo60 (`Z_240 u8`, auditado)** | **1024 B** | **1.0000** | **1.0000** | **1.0000** | **+2.60** |
| | Hu Moments (`f64`) | 56 B | 0.4583 | 0.5647 | 0.7313 | +2.47 |
| | ORB + BFMatcher | 3448 B | 0.9792 | 0.9896 | 0.9809 | +5.97 |
| | Dense 32×32 (`f32`) | 4096 B | 1.0000 | 1.0000 | 1.0000 | +2.17 |
| **Negativos difíciles** (estrella vs. polígono) | **Geo60 (`Z_240 u8`, auditado)** | **1024 B** | **1.0000** | **1.0000** | **1.0000** | **+13.47** |
| | Hu Moments (`f64`) | 56 B | 0.2333 | 0.3847 | 0.6111 | +0.45 |
| | ORB + BFMatcher | 3448 B | 0.7333 | 0.8528 | 1.0000 | +3.15 |
| | Dense 32×32 (`f32`) | 4096 B | 0.7333 | 0.7969 | 0.8733 | +2.10 |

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

| Método ($N = 50{,}000$) | RAM (MB) | Ahorro RAM | p50 (ms) | Throughput (Mops/s) | Speedup vs `int16` |
|---|---:|---:|---:|---:|---:|
| Escaneo modular `int16` previo | 48.828 | 4.00x | 76.80 | 666.7 | 1.00x |
| **`LUT[256]` (`uint8`, sin DIV, L1d)** | **48.828** | **4.00x** | **30.97** | **1,653.2** | **2.48x** |
| **`uint8` branchless SIMD (NumPy, sin DIV)** | **48.828** | **4.00x** | **15.12** | **3,385.4** | **5.08x** |
| Dense 32×32 `float32` (BLAS SGEMM) | 195.312 | 1.00x | 6.39 | 8,013.9 | 12.02x |
| **Geo60 AVX2 nativo (`1 KB uint8`, auditado)** | **48.828** | **4.00x** | **1.97** | **25,988.1** | **38.98x** |

> *Nota de auditoría (`1 KB uint8` AVX2 nativo, 1 hilo CPU, error 0 bit-exacto frente a referencia modular):* el vector completo de 50.000 scores registra `p50 = 1.970 ms` (`p95 = 2.497 ms`, `p99 = 2.586 ms`, `24.20 GiB/s`), y la búsqueda `top-1` fusionada alcanza `p50 = 1.917 ms` (`26,712.4 Mops/s`, `521.7 QPS`, **3.24×–3.33× más rápido** que Dense `float32` BLAS SGEMM usando **4× menos RAM**).
