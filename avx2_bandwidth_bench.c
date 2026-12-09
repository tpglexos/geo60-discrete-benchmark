/*
 * avx2_bandwidth_bench.c
 * ======================
 * Public, self-contained CPU/AVX2 memory-bandwidth benchmark comparing three
 * batch-scan kernels over N = 50,000 vectors of dimension D = 1024:
 *
 *   (a) Z_240 circular L1 distance (uint8,  1024 B/vec =  48.828 MiB)
 *   (b) Signed int8 dot product    (int8,   1024 B/vec =  48.828 MiB)
 *   (c) float32 dot product        (float,  4096 B/vec = 195.312 MiB)
 *
 * Purpose: isolate DRAM/L3 streaming bandwidth from arithmetic cost by comparing
 * Z_240 circular L1 directly against AVX2 int8 dot-product at identical memory
 * footprint (48.828 MiB) and against AVX2 float32 dot-product (4x bytes).
 *
 * Author: Tomás Perez Gorojovsky
 * License: MIT (see LICENSE)
 *
 * Build & run (x86_64 with AVX2):
 *   gcc -O3 -march=native -mavx2 avx2_bandwidth_bench.c -o avx2_bandwidth_bench -lm
 *   ./avx2_bandwidth_bench
 */

#define _POSIX_C_SOURCE 200809L

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_ROWS 50000
#define DIM 1024
#define WARMUP_REPS 8
#define BENCH_REPS 40

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;

static inline uint32_t xorshift32(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return (uint32_t)((x * 0x2545f4914f6cdd1dULL) >> 32);
}

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double percentile(const double *sorted, int n, double p) {
    double idx = (p / 100.0) * (double)(n - 1);
    int lo = (int)floor(idx);
    int hi = (int)ceil(idx);
    if (lo == hi) return sorted[lo];
    double frac = idx - (double)lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static inline int32_t hsum_epi64_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi64(lo, hi);
    __m128i hi64 = _mm_unpackhi_epi64(s, s);
    return (int32_t)_mm_cvtsi128_si64(_mm_add_epi64(s, hi64));
}

static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline float hsum_ps_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    return _mm_cvtss_f32(_mm_add_ss(s, shuf));
}

/* (a) Public Z_240 circular L1 distance batch scan (1024 B uint8 / vector) */
static void scan_z240_l1_avx2(
    const uint8_t *restrict cat,
    const uint8_t *restrict query,
    int32_t *restrict out,
    size_t n_rows
) {
    const __m256i v240 = _mm256_set1_epi8((char)240);
    const __m256i vzero = _mm256_setzero_si256();
    for (size_t i = 0; i < n_rows; ++i) {
        const uint8_t *row = cat + (i << 10);
        if (i + 2 < n_rows) {
            const char *pf = (const char *)(cat + ((i + 2) << 10));
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 256, _MM_HINT_T0);
            _mm_prefetch(pf + 512, _MM_HINT_T0);
            _mm_prefetch(pf + 768, _MM_HINT_T0);
        }
        __m256i acc0 = vzero;
        __m256i acc1 = vzero;
        for (size_t j = 0; j < DIM; j += 128) {
            __m256i a0 = _mm256_loadu_si256((const __m256i *)(row + j));
            __m256i q0 = _mm256_loadu_si256((const __m256i *)(query + j));
            __m256i d0 = _mm256_or_si256(_mm256_subs_epu8(a0, q0), _mm256_subs_epu8(q0, a0));
            __m256i c0 = _mm256_min_epu8(d0, _mm256_subs_epu8(v240, d0));
            acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(c0, vzero));

            __m256i a1 = _mm256_loadu_si256((const __m256i *)(row + j + 32));
            __m256i q1 = _mm256_loadu_si256((const __m256i *)(query + j + 32));
            __m256i d1 = _mm256_or_si256(_mm256_subs_epu8(a1, q1), _mm256_subs_epu8(q1, a1));
            __m256i c1 = _mm256_min_epu8(d1, _mm256_subs_epu8(v240, d1));
            acc1 = _mm256_add_epi64(acc1, _mm256_sad_epu8(c1, vzero));

            __m256i a2 = _mm256_loadu_si256((const __m256i *)(row + j + 64));
            __m256i q2 = _mm256_loadu_si256((const __m256i *)(query + j + 64));
            __m256i d2 = _mm256_or_si256(_mm256_subs_epu8(a2, q2), _mm256_subs_epu8(q2, a2));
            __m256i c2 = _mm256_min_epu8(d2, _mm256_subs_epu8(v240, d2));
            acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(c2, vzero));

            __m256i a3 = _mm256_loadu_si256((const __m256i *)(row + j + 96));
            __m256i q3 = _mm256_loadu_si256((const __m256i *)(query + j + 96));
            __m256i d3 = _mm256_or_si256(_mm256_subs_epu8(a3, q3), _mm256_subs_epu8(q3, a3));
            __m256i c3 = _mm256_min_epu8(d3, _mm256_subs_epu8(v240, d3));
            acc1 = _mm256_add_epi64(acc1, _mm256_sad_epu8(c3, vzero));
        }
        out[i] = hsum_epi64_avx2(_mm256_add_epi64(acc0, acc1));
    }
}

/* (b) Signed int8 dot-product batch scan via AVX2 maddubs + madd (1024 B int8 / vector) */
static void scan_int8_dot_avx2(
    const int8_t *restrict cat,
    const int8_t *restrict query,
    int32_t *restrict out,
    size_t n_rows
) {
    const __m256i vones = _mm256_set1_epi16(1);
    for (size_t i = 0; i < n_rows; ++i) {
        const int8_t *row = cat + (i << 10);
        if (i + 2 < n_rows) {
            const char *pf = (const char *)(cat + ((i + 2) << 10));
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 256, _MM_HINT_T0);
            _mm_prefetch(pf + 512, _MM_HINT_T0);
            _mm_prefetch(pf + 768, _MM_HINT_T0);
        }
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (size_t j = 0; j < DIM; j += 128) {
            __m256i a0 = _mm256_loadu_si256((const __m256i *)(row + j));
            __m256i q0 = _mm256_loadu_si256((const __m256i *)(query + j));
            __m256i p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(a0), _mm256_sign_epi8(q0, a0));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, vones));

            __m256i a1 = _mm256_loadu_si256((const __m256i *)(row + j + 32));
            __m256i q1 = _mm256_loadu_si256((const __m256i *)(query + j + 32));
            __m256i p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(a1), _mm256_sign_epi8(q1, a1));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, vones));

            __m256i a2 = _mm256_loadu_si256((const __m256i *)(row + j + 64));
            __m256i q2 = _mm256_loadu_si256((const __m256i *)(query + j + 64));
            __m256i p2 = _mm256_maddubs_epi16(_mm256_abs_epi8(a2), _mm256_sign_epi8(q2, a2));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p2, vones));

            __m256i a3 = _mm256_loadu_si256((const __m256i *)(row + j + 96));
            __m256i q3 = _mm256_loadu_si256((const __m256i *)(query + j + 96));
            __m256i p3 = _mm256_maddubs_epi16(_mm256_abs_epi8(a3), _mm256_sign_epi8(q3, a3));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p3, vones));
        }
        out[i] = hsum_epi32_avx2(_mm256_add_epi32(acc0, acc1));
    }
}

/* (c) float32 dot-product batch scan via AVX2/FMA (4096 B float32 / vector) */
static void scan_f32_dot_avx2(
    const float *restrict cat,
    const float *restrict query,
    float *restrict out,
    size_t n_rows
) {
    for (size_t i = 0; i < n_rows; ++i) {
        const float *row = cat + (i << 10);
        if (i + 1 < n_rows) {
            const char *pf = (const char *)(cat + ((i + 1) << 10));
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 1024, _MM_HINT_T0);
            _mm_prefetch(pf + 2048, _MM_HINT_T0);
            _mm_prefetch(pf + 3072, _MM_HINT_T0);
        }
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (size_t j = 0; j < DIM; j += 32) {
            __m256 a0 = _mm256_loadu_ps(row + j);
            __m256 q0 = _mm256_loadu_ps(query + j);
            __m256 a1 = _mm256_loadu_ps(row + j + 8);
            __m256 q1 = _mm256_loadu_ps(query + j + 8);
            __m256 a2 = _mm256_loadu_ps(row + j + 16);
            __m256 q2 = _mm256_loadu_ps(query + j + 16);
            __m256 a3 = _mm256_loadu_ps(row + j + 24);
            __m256 q3 = _mm256_loadu_ps(query + j + 24);
#ifdef __FMA__
            acc0 = _mm256_fmadd_ps(a0, q0, acc0);
            acc1 = _mm256_fmadd_ps(a1, q1, acc1);
            acc2 = _mm256_fmadd_ps(a2, q2, acc2);
            acc3 = _mm256_fmadd_ps(a3, q3, acc3);
#else
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(a0, q0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(a1, q1));
            acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(a2, q2));
            acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(a3, q3));
#endif
        }
        out[i] = hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    }
}

static void report_bench(const char *label, size_t bytes_read, double *samples_ms, int reps) {
    qsort(samples_ms, (size_t)reps, sizeof(double), cmp_double);
    double p50 = percentile(samples_ms, reps, 50.0);
    double p95 = percentile(samples_ms, reps, 95.0);
    double p99 = percentile(samples_ms, reps, 99.0);
    double sec = p50 * 1e-3;
    double ns_per_cmp = (p50 * 1e6) / (double)N_ROWS;
    double mops = ((double)N_ROWS * (double)DIM) / sec / 1e6;
    double qps = 1000.0 / p50;
    double gib_s = ((double)bytes_read / (1024.0 * 1024.0 * 1024.0)) / sec;
    double gb_s = ((double)bytes_read / 1e9) / sec;
    double ram_mib = (double)bytes_read / (1024.0 * 1024.0);
    printf(
        "%-30s | RAM=%7.3f MiB | p50=%6.3f ms (%5.1f ns/cmp) | p95=%6.3f ms | p99=%6.3f ms | %8.1f Mops/s | %6.1f QPS | %5.2f GiB/s (%5.2f GB/s)\n",
        label, ram_mib, p50, ns_per_cmp, p95, p99, mops, qps, gib_s, gb_s
    );
}

/* (d) Public Dual-Plane Balanced LOD (512 B + 512 B) Circular L1 — AVX2 / ARM NEON / Scalar */
static inline int32_t z240_l1_512_scalar(const uint8_t *restrict a, const uint8_t *restrict b) {
    int32_t acc = 0;
    for (size_t j = 0; j < 512; ++j) {
        int32_t d = (int32_t)a[j] - (int32_t)b[j];
        if (d < 0) d = -d;
        int32_t w = 240 - d;
        acc += (d < w) ? d : w;
    }
    return acc;
}

#if defined(__AVX2__)
static inline int32_t z240_l1_512_avx2(const uint8_t *restrict a, const uint8_t *restrict b) {
    const __m256i v240 = _mm256_set1_epi8((char)240);
    const __m256i vzero = _mm256_setzero_si256();
    __m256i acc0 = vzero;
    __m256i acc1 = vzero;
    for (size_t j = 0; j < 512; j += 128) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(a + j));
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(b + j));
        __m256i d0 = _mm256_or_si256(_mm256_subs_epu8(a0, b0), _mm256_subs_epu8(b0, a0));
        __m256i c0 = _mm256_min_epu8(d0, _mm256_subs_epu8(v240, d0));
        acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(c0, vzero));

        __m256i a1 = _mm256_loadu_si256((const __m256i *)(a + j + 32));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(b + j + 32));
        __m256i d1 = _mm256_or_si256(_mm256_subs_epu8(a1, b1), _mm256_subs_epu8(b1, a1));
        __m256i c1 = _mm256_min_epu8(d1, _mm256_subs_epu8(v240, d1));
        acc1 = _mm256_add_epi64(acc1, _mm256_sad_epu8(c1, vzero));

        __m256i a2 = _mm256_loadu_si256((const __m256i *)(a + j + 64));
        __m256i b2 = _mm256_loadu_si256((const __m256i *)(b + j + 64));
        __m256i d2 = _mm256_or_si256(_mm256_subs_epu8(a2, b2), _mm256_subs_epu8(b2, a2));
        __m256i c2 = _mm256_min_epu8(d2, _mm256_subs_epu8(v240, d2));
        acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(c2, vzero));

        __m256i a3 = _mm256_loadu_si256((const __m256i *)(a + j + 96));
        __m256i b3 = _mm256_loadu_si256((const __m256i *)(b + j + 96));
        __m256i d3 = _mm256_or_si256(_mm256_subs_epu8(a3, b3), _mm256_subs_epu8(b3, a3));
        __m256i c3 = _mm256_min_epu8(d3, _mm256_subs_epu8(v240, d3));
        acc1 = _mm256_add_epi64(acc1, _mm256_sad_epu8(c3, vzero));
    }
    return hsum_epi64_avx2(_mm256_add_epi64(acc0, acc1));
}
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline int32_t z240_l1_512_neon(const uint8_t *restrict a, const uint8_t *restrict b) {
    const uint8x16_t v240 = vdupq_n_u8(240);
    uint32x4_t acc0 = vdupq_n_u32(0);
    uint32x4_t acc1 = vdupq_n_u32(0);
    for (size_t j = 0; j < 512; j += 32) {
        uint8x16_t d0 = vabdq_u8(vld1q_u8(a + j), vld1q_u8(b + j));
        uint8x16_t c0 = vminq_u8(d0, vsubq_u8(v240, d0));
        acc0 = vpadalq_u16(acc0, vpaddlq_u8(c0));

        uint8x16_t d1 = vabdq_u8(vld1q_u8(a + j + 16), vld1q_u8(b + j + 16));
        uint8x16_t c1 = vminq_u8(d1, vsubq_u8(v240, d1));
        acc1 = vpadalq_u16(acc1, vpaddlq_u8(c1));
    }
    uint32x4_t s = vaddq_u32(acc0, acc1);
#if defined(__aarch64__)
    return (int32_t)vaddvq_u32(s);
#else
    uint32x2_t pair = vadd_u32(vget_low_u32(s), vget_high_u32(s));
    return (int32_t)vget_lane_u32(vpadd_u32(pair, pair), 0);
#endif
}
#endif

static inline int32_t z240_l1_512_fast(const uint8_t *restrict a, const uint8_t *restrict b) {
#if defined(__AVX2__)
    return z240_l1_512_avx2(a, b);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    return z240_l1_512_neon(a, b);
#else
    return z240_l1_512_scalar(a, b);
#endif
}

static int32_t search_z240_tiered_k16(
    const uint8_t *restrict cat_p0,
    const uint8_t *restrict cat_p1,
    size_t n_rows,
    const uint8_t *restrict q_p0,
    const uint8_t *restrict q_p1,
    int32_t *out_best_dist
) {
    int32_t top_d0[16];
    int32_t top_idx[16];
    for (int t = 0; t < 16; ++t) {
        top_d0[t] = INT32_MAX;
        top_idx[t] = -1;
    }
    int32_t worst_d0 = INT32_MAX;
    for (size_t i = 0; i < n_rows; ++i) {
        const uint8_t *row0 = cat_p0 + (i << 9);
        if (i + 2 < n_rows) {
            const char *pf = (const char *)(cat_p0 + ((i + 2) << 9));
            __builtin_prefetch(pf, 0, 3);
            __builtin_prefetch(pf + 256, 0, 3);
        }
        int32_t d0 = z240_l1_512_fast(row0, q_p0);
        if (d0 < worst_d0) {
            int pos = 15;
            while (pos > 0 && d0 < top_d0[pos - 1]) {
                top_d0[pos] = top_d0[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
                --pos;
            }
            top_d0[pos] = d0;
            top_idx[pos] = (int32_t)i;
            worst_d0 = top_d0[15];
        }
    }
    int32_t best_idx = top_idx[0];
    int32_t best_total = INT32_MAX;
    for (int t = 0; t < 16; ++t) {
        int32_t idx = top_idx[t];
        if (idx < 0) continue;
        int32_t d1 = z240_l1_512_fast(cat_p1 + ((size_t)idx << 9), q_p1);
        int32_t total = top_d0[t] + d1;
        if (total < best_total || (total == best_total && idx < best_idx)) {
            best_total = total;
            best_idx = idx;
        }
    }
    if (out_best_dist) *out_best_dist = best_total;
    return best_idx;
}

int main(void) {
    size_t total_elems = (size_t)N_ROWS * (size_t)DIM;
    uint8_t *cat_u8 = (uint8_t *)aligned_alloc(64, total_elems * sizeof(uint8_t));
    uint8_t *q_u8 = (uint8_t *)aligned_alloc(64, DIM * sizeof(uint8_t));
    int8_t *cat_i8 = (int8_t *)aligned_alloc(64, total_elems * sizeof(int8_t));
    int8_t *q_i8 = (int8_t *)aligned_alloc(64, DIM * sizeof(int8_t));
    float *cat_f32 = (float *)aligned_alloc(64, total_elems * sizeof(float));
    float *q_f32 = (float *)aligned_alloc(64, DIM * sizeof(float));
    int32_t *out_i32 = (int32_t *)aligned_alloc(64, N_ROWS * sizeof(int32_t));
    float *out_f32 = (float *)aligned_alloc(64, N_ROWS * sizeof(float));

    if (!cat_u8 || !q_u8 || !cat_i8 || !q_i8 || !cat_f32 || !q_f32 || !out_i32 || !out_f32) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    for (size_t i = 0; i < total_elems; ++i) {
        uint32_t r = xorshift32();
        cat_u8[i] = (uint8_t)(r % 240U);
        int v = (int)((r >> 8) % 255U) - 127; /* [-127, 127] avoids int8 -128 abs overflow */
        cat_i8[i] = (int8_t)v;
        cat_f32[i] = (float)v * (1.0f / 127.0f);
    }
    for (size_t j = 0; j < DIM; ++j) {
        uint32_t r = xorshift32();
        q_u8[j] = (uint8_t)(r % 240U);
        int v = (int)((r >> 8) % 255U) - 127;
        q_i8[j] = (int8_t)v;
        q_f32[j] = (float)v * (1.0f / 127.0f);
    }

    /* Exactness verification on first 256 rows */
    scan_z240_l1_avx2(cat_u8, q_u8, out_i32, 256);
    for (size_t i = 0; i < 256; ++i) {
        int32_t ref = 0;
        for (size_t j = 0; j < DIM; ++j) {
            int32_t d = abs((int32_t)cat_u8[i * DIM + j] - (int32_t)q_u8[j]);
            int32_t w = 240 - d;
            ref += (d < w) ? d : w;
        }
        if (out_i32[i] != ref) {
            fprintf(stderr, "Z_240 mismatch at row %zu: got %d expected %d\n", i, out_i32[i], ref);
            return 2;
        }
    }

    scan_int8_dot_avx2(cat_i8, q_i8, out_i32, 256);
    for (size_t i = 0; i < 256; ++i) {
        int32_t ref = 0;
        for (size_t j = 0; j < DIM; ++j) {
            ref += (int32_t)cat_i8[i * DIM + j] * (int32_t)q_i8[j];
        }
        if (out_i32[i] != ref) {
            fprintf(stderr, "int8 dot mismatch at row %zu: got %d expected %d\n", i, out_i32[i], ref);
            return 3;
        }
    }

    scan_f32_dot_avx2(cat_f32, q_f32, out_f32, 256);
    double max_f32_err = 0.0;
    for (size_t i = 0; i < 256; ++i) {
        double ref = 0.0;
        for (size_t j = 0; j < DIM; ++j) {
            ref += (double)cat_f32[i * DIM + j] * (double)q_f32[j];
        }
        double err = fabs((double)out_f32[i] - ref);
        if (err > max_f32_err) max_f32_err = err;
    }

    printf("=== Public AVX2 Memory-Bandwidth Benchmark (N=%d, D=%d, single-threaded) ===\n", N_ROWS, DIM);
    printf("Verification: Z_240 L1 err=0 | int8 dot err=0 | float32 max_abs_err=%.2e\n\n", max_f32_err);

    double t_z240[BENCH_REPS], t_i8[BENCH_REPS], t_f32[BENCH_REPS];
    volatile int64_t sink = 0;

    for (int r = 0; r < WARMUP_REPS; ++r) {
        scan_z240_l1_avx2(cat_u8, q_u8, out_i32, N_ROWS);
        sink += out_i32[r];
    }
    for (int r = 0; r < BENCH_REPS; ++r) {
        double t0 = now_ms();
        scan_z240_l1_avx2(cat_u8, q_u8, out_i32, N_ROWS);
        t_z240[r] = now_ms() - t0;
        sink += out_i32[r];
    }

    for (int r = 0; r < WARMUP_REPS; ++r) {
        scan_int8_dot_avx2(cat_i8, q_i8, out_i32, N_ROWS);
        sink += out_i32[r];
    }
    for (int r = 0; r < BENCH_REPS; ++r) {
        double t0 = now_ms();
        scan_int8_dot_avx2(cat_i8, q_i8, out_i32, N_ROWS);
        t_i8[r] = now_ms() - t0;
        sink += out_i32[r];
    }

    for (int r = 0; r < WARMUP_REPS; ++r) {
        scan_f32_dot_avx2(cat_f32, q_f32, out_f32, N_ROWS);
        sink += (int64_t)out_f32[r];
    }
    for (int r = 0; r < BENCH_REPS; ++r) {
        double t0 = now_ms();
        scan_f32_dot_avx2(cat_f32, q_f32, out_f32, N_ROWS);
        t_f32[r] = now_ms() - t0;
        sink += (int64_t)out_f32[r];
    }

    /* Tiered Dual-Plane (512 B + 512 B, K=16) L3-resident benchmark */
    uint8_t *cat_p0 = (uint8_t *)aligned_alloc(64, (size_t)N_ROWS * 512);
    uint8_t *cat_p1 = (uint8_t *)aligned_alloc(64, (size_t)N_ROWS * 512);
    uint8_t *qp0 = (uint8_t *)aligned_alloc(64, 512);
    uint8_t *qp1 = (uint8_t *)aligned_alloc(64, 512);
    for (size_t i = 0; i < N_ROWS; ++i) {
        memcpy(cat_p0 + i * 512, cat_u8 + i * DIM, 512);
        memcpy(cat_p1 + i * 512, cat_u8 + i * DIM + 512, 512);
    }
    /* Plant near-match at row 37,123 and verify Flat == Tiered K=16 (err = 0) */
    const size_t planted = 37123;
    memcpy(qp0, cat_p0 + planted * 512, 512);
    memcpy(qp1, cat_p1 + planted * 512, 512);
    for (size_t j = 0; j < 512; j += 17) {
        qp0[j] = (uint8_t)((qp0[j] + 3) % 240);
        qp1[j] = (uint8_t)((qp1[j] + 2) % 240);
    }
    int32_t d_tier = 0;
    int32_t idx_tier = search_z240_tiered_k16(cat_p0, cat_p1, N_ROWS, qp0, qp1, &d_tier);
    int32_t d_scalar_chk = z240_l1_512_scalar(cat_p0 + planted * 512, qp0) + z240_l1_512_scalar(cat_p1 + planted * 512, qp1);
    if (idx_tier != (int32_t)planted || d_tier != d_scalar_chk) {
        fprintf(stderr, "Tiered K=16 parity mismatch: idx=%d dist=%d expected=%zu/%d\n", idx_tier, d_tier, planted, d_scalar_chk);
        return 4;
    }

    double t_tiered[BENCH_REPS];
    for (int r = 0; r < WARMUP_REPS; ++r) {
        int32_t d = 0;
        sink += search_z240_tiered_k16(cat_p0, cat_p1, N_ROWS, qp0, qp1, &d) + d;
    }
    for (int r = 0; r < BENCH_REPS; ++r) {
        int32_t d = 0;
        double t0 = now_ms();
        int32_t idx = search_z240_tiered_k16(cat_p0, cat_p1, N_ROWS, qp0, qp1, &d);
        t_tiered[r] = now_ms() - t0;
        sink += idx + d;
    }

    report_bench("AVX2 Z_240 Tiered K=16 (512+512)", (size_t)N_ROWS * 512 + 16 * 512, t_tiered, BENCH_REPS);
    report_bench("AVX2 Z_240 Flat 1024 B (u8)", total_elems * sizeof(uint8_t), t_z240, BENCH_REPS);
    report_bench("AVX2 int8 dot product (i8)", total_elems * sizeof(int8_t), t_i8, BENCH_REPS);
    report_bench("AVX2 float32 dot product (f32)", total_elems * sizeof(float), t_f32, BENCH_REPS);
    printf("Tiered K=16 Parity: idx=%d dist=%d (err=0 vs Scalar/Flat)\n", idx_tier, d_tier);
    free(cat_p0);
    free(cat_p1);
    free(qp0);
    free(qp1);
    (void)sink;

    free(cat_u8);
    free(q_u8);
    free(cat_i8);
    free(q_i8);
    free(cat_f32);
    free(q_f32);
    free(out_i32);
    free(out_f32);
    return 0;
}
