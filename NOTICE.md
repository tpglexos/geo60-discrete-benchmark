# NOTICE — Autoría y Propiedad Intelectual

**Autor y Titular de Derechos:** Tomás Perez Gorojovsky
**Proyecto:** Geo60 / Aritmética Geométrica en $\mathbb{Z}[\zeta_{12}]$ y $\mathbb{Z}_{240}$

---

## 1. Componentes abiertos para auditoría técnica

Los archivos contenidos en este directorio público (`run_reproducible_bench.py`, `test_public_showcase.py`, `requirements.txt`, `README.md` y `VERIFIED_GEO60_AUDIT.md`) se distribuyen con el propósito de permitir la verificación independiente, reproducible y en CPU de:

- La aritmética entera exacta en $\mathbb{Z}[\zeta_{12}]$ y la ausencia de deriva numérica frente a `float32` y `float64`.
- Las pruebas de rendimiento de aritmética modular sin instrucción `DIV` (`LUT[256]` en caché L1d y variantes SIMD `uint8` sin ramas) y su huella de memoria sobre catálogos sintéticos de 50.000 firmas.
- La evaluación reproducible de baselines públicos estándar de la industria (Momentos de Hu, ORB + BFMatcher y embeddings densos `float32`) sobre arquetipos sintéticos y negativos difíciles.

## 2. Propiedad intelectual reservada (Todos los derechos reservados)

No se concede licencia de uso comercial, redistribución ni ingeniería inversa sobre los componentes propietarios referenciados como caja negra en los reportes de auditoría, los cuales permanecen como propiedad intelectual exclusiva de **Tomás Perez Gorojovsky**:

- El motor propietario de codificación geométrica **Geo60** (normalización de fase, claves de proyección en $\mathbb{Z}_{240}$ y firmas compactas de 1024 bytes).
- Las proyecciones hiperdimensionales (HDC) y codebooks propietarios asociados.
- El códec espacial **Braille** y su pipeline acelerado nativo.
- El motor de descomposición jerárquica de **Capas Z**, clasificación semántica de planos y extracción de grafos de concavidades.

Cualquier consulta sobre licenciamiento técnico, acceso al motor completo o colaboración de investigación debe dirigirse directamente a **Tomás Perez Gorojovsky**.
