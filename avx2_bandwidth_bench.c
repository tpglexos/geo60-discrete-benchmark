/*
 * avx2_bandwidth_bench.c
 * ======================
 * Public, self-contained CPU/AVX2 & ARM NEON memory-bandwidth benchmark comparing
 * Flat (D = 1024) and Tiered K=16 (D = 512 + 512) kernels across three types:
 *
 *   (a) Z_240 circular L1 distance (uint8,  512+512 B)
 *   (b) Signed int8 dot product    (int8,   512+512 B)
 *   (c) float32 dot product        (float, 2048+2048 B)
 *
 * Runs both N = 50,000 (Plane 0 = 24.41 MiB, L3-resident on 32 MiB L3) and
 * N = 200,000 (Plane 0 = 97.66 MiB, guaranteed DRAM-bound beyond 32 MiB L3)
 * to separate architectural gain (Flat vs. Tiered K=16) from representation
 * gain (Z_240 vs. int8 vs. float32 at identical 2-stage architecture).
 *
 * Author: Tomás Perez Gorojovsky
 * License: MIT (see LICENSE)
 *
 * Build & run (x86_64 with AVX2):
 *   gcc -O3 -march=native -mavx2 -Wall -Wextra avx2_bandwidth_bench.c -o /tmp/avx2_bandwidth_bench -lm
 *   /tmp/avx2_bandwidth_bench
 */

#define _POSIX_C_SOURCE 200809L

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DIM 1024
#define HALF_DIM 512
#define TOP_K 16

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

#if defined(__AVX2__)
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
#endif

/* ---- 512-element Plane Kernels (Z_240 u8, int8 dot, float32 dot) ---- */

static inline int32_t z240_l1_512_scalar(const uint8_t *restrict a, const uint8_t *restrict b) {
    int32_t acc = 0;
    for (size_t j = 0; j < HALF_DIM; ++j) {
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
    for (size_t j = 0; j < HALF_DIM; j += 128) {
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

static inline int32_t int8_dot_512_avx2(const int8_t *restrict a, const int8_t *restrict q) {
    const __m256i vones = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (size_t j = 0; j < HALF_DIM; j += 128) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(a + j));
        __m256i q0 = _mm256_loadu_si256((const __m256i *)(q + j));
        __m256i p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(a0), _mm256_sign_epi8(q0, a0));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, vones));

        __m256i a1 = _mm256_loadu_si256((const __m256i *)(a + j + 32));
        __m256i q1 = _mm256_loadu_si256((const __m256i *)(q + j + 32));
        __m256i p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(a1), _mm256_sign_epi8(q1, a1));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, vones));

        __m256i a2 = _mm256_loadu_si256((const __m256i *)(a + j + 64));
        __m256i q2 = _mm256_loadu_si256((const __m256i *)(q + j + 64));
        __m256i p2 = _mm256_maddubs_epi16(_mm256_abs_epi8(a2), _mm256_sign_epi8(q2, a2));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p2, vones));

        __m256i a3 = _mm256_loadu_si256((const __m256i *)(a + j + 96));
        __m256i q3 = _mm256_loadu_si256((const __m256i *)(q + j + 96));
        __m256i p3 = _mm256_maddubs_epi16(_mm256_abs_epi8(a3), _mm256_sign_epi8(q3, a3));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p3, vones));
    }
    return hsum_epi32_avx2(_mm256_add_epi32(acc0, acc1));
}

static inline float f32_dot_512_avx2(const float *restrict a, const float *restrict q) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (size_t j = 0; j < HALF_DIM; j += 32) {
        __m256 a0 = _mm256_loadu_ps(a + j);
        __m256 q0 = _mm256_loadu_ps(q + j);
        __m256 a1 = _mm256_loadu_ps(a + j + 8);
        __m256 q1 = _mm256_loadu_ps(q + j + 8);
        __m256 a2 = _mm256_loadu_ps(a + j + 16);
        __m256 q2 = _mm256_loadu_ps(q + j + 16);
        __m256 a3 = _mm256_loadu_ps(a + j + 24);
        __m256 q3 = _mm256_loadu_ps(q + j + 24);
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
    return hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
}
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
static inline int32_t z240_l1_512_neon(const uint8_t *restrict a, const uint8_t *restrict b) {
    const uint8x16_t v240 = vdupq_n_u8(240);
    uint32x4_t acc0 = vdupq_n_u32(0);
    uint32x4_t acc1 = vdupq_n_u32(0);
    for (size_t j = 0; j < HALF_DIM; j += 32) {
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

static inline int32_t int8_dot_512_fast(const int8_t *restrict a, const int8_t *restrict q) {
#if defined(__AVX2__)
    return int8_dot_512_avx2(a, q);
#else
    int32_t acc = 0;
    for (size_t j = 0; j < HALF_DIM; ++j) acc += (int32_t)a[j] * (int32_t)q[j];
    return acc;
#endif
}

static inline float f32_dot_512_fast(const float *restrict a, const float *restrict q) {
#if defined(__AVX2__)
    return f32_dot_512_avx2(a, q);
#else
    float acc = 0.0f;
    for (size_t j = 0; j < HALF_DIM; ++j) acc += a[j] * q[j];
    return acc;
#endif
}

/* ---- Flat D=1024 Batch Scans ---- */

static void scan_int8_dot_64b_flat(const int8_t *restrict cat, const int8_t *restrict query, int32_t *restrict out, size_t n_rows) {
#if defined(__AVX2__)
    const __m256i vones = _mm256_set1_epi16(1);
    const __m256i q0 = _mm256_loadu_si256((const __m256i *)(query));
    const __m256i q1 = _mm256_loadu_si256((const __m256i *)(query + 32));
    for (size_t i = 0; i < n_rows; ++i) {
        const int8_t *row = cat + (i << 6);
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(row));
        __m256i a1 = _mm256_loadu_si256((const __m256i *)(row + 32));
        __m256i p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(a0), _mm256_sign_epi8(q0, a0));
        __m256i p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(a1), _mm256_sign_epi8(q1, a1));
        __m256i acc = _mm256_add_epi32(_mm256_madd_epi16(p0, vones), _mm256_madd_epi16(p1, vones));
        out[i] = hsum_epi32_avx2(acc);
    }
#else
    for (size_t i = 0; i < n_rows; ++i) {
        const int8_t *row = cat + (i << 6);
        int32_t acc = 0;
        for (size_t j = 0; j < 64; ++j) acc += (int32_t)row[j] * (int32_t)query[j];
        out[i] = acc;
    }
#endif
}

static void scan_int8_dot_128b_flat(const int8_t *restrict cat, const int8_t *restrict query, int32_t *restrict out, size_t n_rows) {
#if defined(__AVX2__)
    const __m256i vones = _mm256_set1_epi16(1);
    const __m256i q0 = _mm256_loadu_si256((const __m256i *)(query));
    const __m256i q1 = _mm256_loadu_si256((const __m256i *)(query + 32));
    const __m256i q2 = _mm256_loadu_si256((const __m256i *)(query + 64));
    const __m256i q3 = _mm256_loadu_si256((const __m256i *)(query + 96));
    for (size_t i = 0; i < n_rows; ++i) {
        const int8_t *row = cat + (i << 7);
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(row));
        __m256i a1 = _mm256_loadu_si256((const __m256i *)(row + 32));
        __m256i a2 = _mm256_loadu_si256((const __m256i *)(row + 64));
        __m256i a3 = _mm256_loadu_si256((const __m256i *)(row + 96));
        __m256i p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(a0), _mm256_sign_epi8(q0, a0));
        __m256i p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(a1), _mm256_sign_epi8(q1, a1));
        __m256i p2 = _mm256_maddubs_epi16(_mm256_abs_epi8(a2), _mm256_sign_epi8(q2, a2));
        __m256i p3 = _mm256_maddubs_epi16(_mm256_abs_epi8(a3), _mm256_sign_epi8(q3, a3));
        __m256i acc0 = _mm256_add_epi32(_mm256_madd_epi16(p0, vones), _mm256_madd_epi16(p1, vones));
        __m256i acc1 = _mm256_add_epi32(_mm256_madd_epi16(p2, vones), _mm256_madd_epi16(p3, vones));
        out[i] = hsum_epi32_avx2(_mm256_add_epi32(acc0, acc1));
    }
#else
    for (size_t i = 0; i < n_rows; ++i) {
        const int8_t *row = cat + (i << 7);
        int32_t acc = 0;
        for (size_t j = 0; j < 128; ++j) acc += (int32_t)row[j] * (int32_t)query[j];
        out[i] = acc;
    }
#endif
}

static void scan_int8_dot_512b_flat(const int8_t *restrict cat_p0, const int8_t *restrict query_p0, int32_t *restrict out, size_t n_rows) {
    for (size_t i = 0; i < n_rows; ++i) {
        const int8_t *row = cat_p0 + (i << 9);
        if (i + 2 < n_rows) {
            const char *pf = (const char *)(cat_p0 + ((i + 2) << 9));
            __builtin_prefetch(pf, 0, 3);
            __builtin_prefetch(pf + 256, 0, 3);
        }
        out[i] = int8_dot_512_fast(row, query_p0);
    }
}

static void scan_z240_l1_512b_flat(const uint8_t *restrict cat_p0, const uint8_t *restrict query_p0, int32_t *restrict out, size_t n_rows) {
    for (size_t i = 0; i < n_rows; ++i) {
        const uint8_t *row = cat_p0 + (i << 9);
        if (i + 2 < n_rows) {
            const char *pf = (const char *)(cat_p0 + ((i + 2) << 9));
            __builtin_prefetch(pf, 0, 3);
            __builtin_prefetch(pf + 256, 0, 3);
        }
        out[i] = z240_l1_512_fast(row, query_p0);
    }
}

static void scan_z240_l1_flat(const uint8_t *restrict cat, const uint8_t *restrict query, int32_t *restrict out, size_t n_rows) {
    for (size_t i = 0; i < n_rows; ++i) {
        const uint8_t *row = cat + (i << 10);
        if (i + 2 < n_rows) {
            const char *pf = (const char *)(cat + ((i + 2) << 10));
            __builtin_prefetch(pf, 0, 3);
            __builtin_prefetch(pf + 256, 0, 3);
            __builtin_prefetch(pf + 512, 0, 3);
            __builtin_prefetch(pf + 768, 0, 3);
        }
        out[i] = z240_l1_512_fast(row, query) + z240_l1_512_fast(row + 512, query + 512);
    }
}

static void scan_int8_dot_flat(const int8_t *restrict cat, const int8_t *restrict query, int32_t *restrict out, size_t n_rows) {
    for (size_t i = 0; i < n_rows; ++i) {
        const int8_t *row = cat + (i << 10);
        if (i + 2 < n_rows) {
            const char *pf = (const char *)(cat + ((i + 2) << 10));
            __builtin_prefetch(pf, 0, 3);
            __builtin_prefetch(pf + 256, 0, 3);
            __builtin_prefetch(pf + 512, 0, 3);
            __builtin_prefetch(pf + 768, 0, 3);
        }
        out[i] = int8_dot_512_fast(row, query) + int8_dot_512_fast(row + 512, query + 512);
    }
}

static void scan_f32_dot_flat(const float *restrict cat, const float *restrict query, float *restrict out, size_t n_rows) {
    for (size_t i = 0; i < n_rows; ++i) {
        const float *row = cat + (i << 10);
        if (i + 1 < n_rows) {
            const char *pf = (const char *)(cat + ((i + 1) << 10));
            __builtin_prefetch(pf, 0, 3);
            __builtin_prefetch(pf + 1024, 0, 3);
            __builtin_prefetch(pf + 2048, 0, 3);
            __builtin_prefetch(pf + 3072, 0, 3);
        }
        out[i] = f32_dot_512_fast(row, query) + f32_dot_512_fast(row + 512, query + 512);
    }
}

/* ---- Apples-to-Apples Tiered K=16 Searches (512 + 512) ---- */

static int32_t search_z240_tiered_k16(
    const uint8_t *restrict cat_p0,
    const uint8_t *restrict cat_p1,
    size_t n_rows,
    const uint8_t *restrict q_p0,
    const uint8_t *restrict q_p1,
    int32_t *out_best_dist
) {
    int32_t top_d0[TOP_K];
    int32_t top_idx[TOP_K];
    for (int t = 0; t < TOP_K; ++t) { top_d0[t] = INT32_MAX; top_idx[t] = -1; }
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
            int pos = TOP_K - 1;
            while (pos > 0 && d0 < top_d0[pos - 1]) {
                top_d0[pos] = top_d0[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
                --pos;
            }
            top_d0[pos] = d0;
            top_idx[pos] = (int32_t)i;
            worst_d0 = top_d0[TOP_K - 1];
        }
    }
    int32_t best_idx = top_idx[0];
    int32_t best_total = INT32_MAX;
    for (int t = 0; t < TOP_K; ++t) {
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

static int32_t search_int8_tiered_k16(
    const int8_t *restrict cat_p0,
    const int8_t *restrict cat_p1,
    size_t n_rows,
    const int8_t *restrict q_p0,
    const int8_t *restrict q_p1,
    int32_t *out_best_score
) {
    int32_t top_s0[TOP_K];
    int32_t top_idx[TOP_K];
    for (int t = 0; t < TOP_K; ++t) { top_s0[t] = INT32_MIN; top_idx[t] = -1; }
    int32_t worst_s0 = INT32_MIN;
    for (size_t i = 0; i < n_rows; ++i) {
        const int8_t *row0 = cat_p0 + (i << 9);
        if (i + 2 < n_rows) {
            const char *pf = (const char *)(cat_p0 + ((i + 2) << 9));
            __builtin_prefetch(pf, 0, 3);
            __builtin_prefetch(pf + 256, 0, 3);
        }
        int32_t s0 = int8_dot_512_fast(row0, q_p0);
        if (s0 > worst_s0) {
            int pos = TOP_K - 1;
            while (pos > 0 && s0 > top_s0[pos - 1]) {
                top_s0[pos] = top_s0[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
                --pos;
            }
            top_s0[pos] = s0;
            top_idx[pos] = (int32_t)i;
            worst_s0 = top_s0[TOP_K - 1];
        }
    }
    int32_t best_idx = top_idx[0];
    int32_t best_total = INT32_MIN;
    for (int t = 0; t < TOP_K; ++t) {
        int32_t idx = top_idx[t];
        if (idx < 0) continue;
        int32_t s1 = int8_dot_512_fast(cat_p1 + ((size_t)idx << 9), q_p1);
        int32_t total = top_s0[t] + s1;
        if (total > best_total || (total == best_total && idx < best_idx)) {
            best_total = total;
            best_idx = idx;
        }
    }
    if (out_best_score) *out_best_score = best_total;
    return best_idx;
}

static int32_t search_f32_tiered_k16(
    const float *restrict cat_p0,
    const float *restrict cat_p1,
    size_t n_rows,
    const float *restrict q_p0,
    const float *restrict q_p1,
    float *out_best_score
) {
    float top_s0[TOP_K];
    int32_t top_idx[TOP_K];
    for (int t = 0; t < TOP_K; ++t) { top_s0[t] = -FLT_MAX; top_idx[t] = -1; }
    float worst_s0 = -FLT_MAX;
    for (size_t i = 0; i < n_rows; ++i) {
        const float *row0 = cat_p0 + (i << 9);
        if (i + 1 < n_rows) {
            const char *pf = (const char *)(cat_p0 + ((i + 1) << 9));
            __builtin_prefetch(pf, 0, 3);
            __builtin_prefetch(pf + 1024, 0, 3);
        }
        float s0 = f32_dot_512_fast(row0, q_p0);
        if (s0 > worst_s0) {
            int pos = TOP_K - 1;
            while (pos > 0 && s0 > top_s0[pos - 1]) {
                top_s0[pos] = top_s0[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
                --pos;
            }
            top_s0[pos] = s0;
            top_idx[pos] = (int32_t)i;
            worst_s0 = top_s0[TOP_K - 1];
        }
    }
    int32_t best_idx = top_idx[0];
    float best_total = -FLT_MAX;
    for (int t = 0; t < TOP_K; ++t) {
        int32_t idx = top_idx[t];
        if (idx < 0) continue;
        float s1 = f32_dot_512_fast(cat_p1 + ((size_t)idx << 9), q_p1);
        float total = top_s0[t] + s1;
        if (total > best_total || (total == best_total && idx < best_idx)) {
            best_total = total;
            best_idx = idx;
        }
    }
    if (out_best_score) *out_best_score = best_total;
    return best_idx;
}

static double report_bench(const char *label, size_t n_rows, size_t bytes_read, double *samples_ms, int reps) {
    qsort(samples_ms, (size_t)reps, sizeof(double), cmp_double);
    double p50 = percentile(samples_ms, reps, 50.0);
    double p95 = percentile(samples_ms, reps, 95.0);
    double p99 = percentile(samples_ms, reps, 99.0);
    double sec = p50 * 1e-3;
    double ns_per_cmp = (p50 * 1e6) / (double)n_rows;
    double qps = 1000.0 / p50;
    double gib_s = ((double)bytes_read / (1024.0 * 1024.0 * 1024.0)) / sec;
    double gb_s = ((double)bytes_read / 1e9) / sec;
    double ram_mib = (double)bytes_read / (1024.0 * 1024.0);
    printf(
        "%-36s | RAM=%7.3f MiB | p50=%6.3f ms (%5.1f ns/cmp) | p95=%6.3f ms | p99=%6.3f ms | %6.1f QPS | %5.2f GiB/s (%5.2f GB/s)\n",
        label, ram_mib, p50, ns_per_cmp, p95, p99, qps, gib_s, gb_s
    );
    return p50;
}

static int run_suite_for_n(size_t n_rows, int warmup_reps, int bench_reps, const char *regime_tag) {
    size_t total_elems = n_rows * DIM;
    size_t half_elems = n_rows * HALF_DIM;

    uint8_t *cat_u8 = (uint8_t *)aligned_alloc(64, total_elems * sizeof(uint8_t));
    uint8_t *q_u8 = (uint8_t *)aligned_alloc(64, DIM * sizeof(uint8_t));
    int8_t *cat_i8 = (int8_t *)aligned_alloc(64, total_elems * sizeof(int8_t));
    int8_t *q_i8 = (int8_t *)aligned_alloc(64, DIM * sizeof(int8_t));
    float *cat_f32 = (float *)aligned_alloc(64, total_elems * sizeof(float));
    float *q_f32 = (float *)aligned_alloc(64, DIM * sizeof(float));

    uint8_t *u8_p0 = (uint8_t *)aligned_alloc(64, half_elems * sizeof(uint8_t));
    uint8_t *u8_p1 = (uint8_t *)aligned_alloc(64, half_elems * sizeof(uint8_t));
    int8_t *i8_p0 = (int8_t *)aligned_alloc(64, half_elems * sizeof(int8_t));
    int8_t *i8_p1 = (int8_t *)aligned_alloc(64, half_elems * sizeof(int8_t));
    float *f32_p0 = (float *)aligned_alloc(64, half_elems * sizeof(float));
    float *f32_p1 = (float *)aligned_alloc(64, half_elems * sizeof(float));

    int8_t *cat_i8_64 = (int8_t *)aligned_alloc(64, n_rows * 64 * sizeof(int8_t));
    int8_t *q_i8_64 = (int8_t *)aligned_alloc(64, 64 * sizeof(int8_t));
    int8_t *cat_i8_128 = (int8_t *)aligned_alloc(64, n_rows * 128 * sizeof(int8_t));
    int8_t *q_i8_128 = (int8_t *)aligned_alloc(64, 128 * sizeof(int8_t));
    int32_t *out_i32 = (int32_t *)aligned_alloc(64, n_rows * sizeof(int32_t));
    float *out_f32 = (float *)aligned_alloc(64, n_rows * sizeof(float));

    if (!cat_u8 || !q_u8 || !cat_i8 || !q_i8 || !cat_f32 || !q_f32 ||
        !u8_p0 || !u8_p1 || !i8_p0 || !i8_p1 || !f32_p0 || !f32_p1 ||
        !cat_i8_64 || !q_i8_64 || !cat_i8_128 || !q_i8_128 || !out_i32 || !out_f32) {
        fprintf(stderr, "Allocation failed for N=%zu\n", n_rows);
        return 1;
    }

    for (size_t i = 0; i < total_elems; ++i) {
        uint32_t r = xorshift32();
        cat_u8[i] = (uint8_t)(r % 240U);
        int v = (int)((r >> 8) % 255U) - 127;
        cat_i8[i] = (int8_t)v;
        cat_f32[i] = (float)v * (1.0f / 127.0f);
    }
    for (size_t i = 0; i < n_rows; ++i) {
        memcpy(u8_p0 + i * HALF_DIM, cat_u8 + i * DIM, HALF_DIM * sizeof(uint8_t));
        memcpy(u8_p1 + i * HALF_DIM, cat_u8 + i * DIM + HALF_DIM, HALF_DIM * sizeof(uint8_t));
        memcpy(i8_p0 + i * HALF_DIM, cat_i8 + i * DIM, HALF_DIM * sizeof(int8_t));
        memcpy(i8_p1 + i * HALF_DIM, cat_i8 + i * DIM + HALF_DIM, HALF_DIM * sizeof(int8_t));
        memcpy(f32_p0 + i * HALF_DIM, cat_f32 + i * DIM, HALF_DIM * sizeof(float));
        memcpy(f32_p1 + i * HALF_DIM, cat_f32 + i * DIM + HALF_DIM, HALF_DIM * sizeof(float));
        memcpy(cat_i8_64 + i * 64, cat_i8 + i * DIM, 64 * sizeof(int8_t));
        memcpy(cat_i8_128 + i * 128, cat_i8 + i * DIM, 128 * sizeof(int8_t));
    }

    /* Plant near-match at row ~74% of N for apples-to-apples Tiered K=16 verification */
    const size_t planted = (n_rows * 37123) / 50000;
    memcpy(q_u8, cat_u8 + planted * DIM, DIM * sizeof(uint8_t));
    memcpy(q_i8, cat_i8 + planted * DIM, DIM * sizeof(int8_t));
    memcpy(q_i8_64, cat_i8_64 + planted * 64, 64 * sizeof(int8_t));
    memcpy(q_i8_128, cat_i8_128 + planted * 128, 128 * sizeof(int8_t));
    memcpy(q_f32, cat_f32 + planted * DIM, DIM * sizeof(float));
    for (size_t j = 0; j < DIM; j += 17) {
        q_u8[j] = (uint8_t)((q_u8[j] + 3) % 240);
    }

    /* Exactness verification on first 256 rows */
    scan_z240_l1_flat(cat_u8, q_u8, out_i32, 256);
    for (size_t i = 0; i < 256; ++i) {
        int32_t ref = z240_l1_512_scalar(cat_u8 + i * DIM, q_u8) + z240_l1_512_scalar(cat_u8 + i * DIM + 512, q_u8 + 512);
        if (out_i32[i] != ref) {
            fprintf(stderr, "Z_240 flat mismatch at row %zu\n", i);
            return 2;
        }
    }
    scan_int8_dot_flat(cat_i8, q_i8, out_i32, 256);
    for (size_t i = 0; i < 256; ++i) {
        int32_t ref = 0;
        for (size_t j = 0; j < DIM; ++j) ref += (int32_t)cat_i8[i * DIM + j] * (int32_t)q_i8[j];
        if (out_i32[i] != ref) {
            fprintf(stderr, "int8 flat mismatch at row %zu\n", i);
            return 3;
        }
    }
    scan_f32_dot_flat(cat_f32, q_f32, out_f32, 256);
    double max_f32_err = 0.0;
    for (size_t i = 0; i < 256; ++i) {
        double ref = 0.0;
        for (size_t j = 0; j < DIM; ++j) ref += (double)cat_f32[i * DIM + j] * (double)q_f32[j];
        double err = fabs((double)out_f32[i] - ref);
        if (err > max_f32_err) max_f32_err = err;
    }

    scan_int8_dot_64b_flat(cat_i8_64, q_i8_64, out_i32, 256);
    for (size_t i = 0; i < 256; ++i) {
        int32_t ref = 0;
        for (size_t j = 0; j < 64; ++j) ref += (int32_t)cat_i8_64[i * 64 + j] * (int32_t)q_i8_64[j];
        if (out_i32[i] != ref) {
            fprintf(stderr, "int8 64B flat mismatch at row %zu\n", i);
            return 5;
        }
    }

    scan_int8_dot_128b_flat(cat_i8_128, q_i8_128, out_i32, 256);
    for (size_t i = 0; i < 256; ++i) {
        int32_t ref = 0;
        for (size_t j = 0; j < 128; ++j) ref += (int32_t)cat_i8_128[i * 128 + j] * (int32_t)q_i8_128[j];
        if (out_i32[i] != ref) {
            fprintf(stderr, "int8 128B flat mismatch at row %zu\n", i);
            return 6;
        }
    }

    int32_t d_u8 = 0, s_i8 = 0;
    float s_f32 = 0.0f;
    int32_t idx_u8 = search_z240_tiered_k16(u8_p0, u8_p1, n_rows, q_u8, q_u8 + 512, &d_u8);
    int32_t idx_i8 = search_int8_tiered_k16(i8_p0, i8_p1, n_rows, q_i8, q_i8 + 512, &s_i8);
    int32_t idx_f32 = search_f32_tiered_k16(f32_p0, f32_p1, n_rows, q_f32, q_f32 + 512, &s_f32);
    int32_t d_u8_ref = z240_l1_512_scalar(u8_p0 + planted * 512, q_u8) + z240_l1_512_scalar(u8_p1 + planted * 512, q_u8 + 512);
    if (idx_u8 != (int32_t)planted || d_u8 != d_u8_ref || idx_i8 != (int32_t)planted || idx_f32 != (int32_t)planted) {
        fprintf(stderr, "Tiered K=16 parity mismatch: u8=%d i8=%d f32=%d expected=%zu\n", idx_u8, idx_i8, idx_f32, planted);
        return 4;
    }

    double *t_u8_flat = (double *)malloc((size_t)bench_reps * sizeof(double));
    double *t_i8_flat = (double *)malloc((size_t)bench_reps * sizeof(double));
    double *t_f32_flat = (double *)malloc((size_t)bench_reps * sizeof(double));
    double *t_i8_64_flat = (double *)malloc((size_t)bench_reps * sizeof(double));
    double *t_i8_128_flat = (double *)malloc((size_t)bench_reps * sizeof(double));
    double *t_u8_512_flat = (double *)malloc((size_t)bench_reps * sizeof(double));
    double *t_i8_512_flat = (double *)malloc((size_t)bench_reps * sizeof(double));
    double *t_u8_tier = (double *)malloc((size_t)bench_reps * sizeof(double));
    double *t_i8_tier = (double *)malloc((size_t)bench_reps * sizeof(double));
    double *t_f32_tier = (double *)malloc((size_t)bench_reps * sizeof(double));
    volatile int64_t sink = 0;

    for (int r = 0; r < warmup_reps; ++r) { scan_int8_dot_64b_flat(cat_i8_64, q_i8_64, out_i32, n_rows); sink += out_i32[r]; }
    for (int r = 0; r < bench_reps; ++r) {
        double t0 = now_ms();
        scan_int8_dot_64b_flat(cat_i8_64, q_i8_64, out_i32, n_rows);
        t_i8_64_flat[r] = now_ms() - t0;
        sink += out_i32[r];
    }

    for (int r = 0; r < warmup_reps; ++r) { scan_int8_dot_128b_flat(cat_i8_128, q_i8_128, out_i32, n_rows); sink += out_i32[r]; }
    for (int r = 0; r < bench_reps; ++r) {
        double t0 = now_ms();
        scan_int8_dot_128b_flat(cat_i8_128, q_i8_128, out_i32, n_rows);
        t_i8_128_flat[r] = now_ms() - t0;
        sink += out_i32[r];
    }

    for (int r = 0; r < warmup_reps; ++r) { scan_z240_l1_512b_flat(u8_p0, q_u8, out_i32, n_rows); sink += out_i32[r]; }
    for (int r = 0; r < bench_reps; ++r) {
        double t0 = now_ms();
        scan_z240_l1_512b_flat(u8_p0, q_u8, out_i32, n_rows);
        t_u8_512_flat[r] = now_ms() - t0;
        sink += out_i32[r];
    }

    for (int r = 0; r < warmup_reps; ++r) { scan_int8_dot_512b_flat(i8_p0, q_i8, out_i32, n_rows); sink += out_i32[r]; }
    for (int r = 0; r < bench_reps; ++r) {
        double t0 = now_ms();
        scan_int8_dot_512b_flat(i8_p0, q_i8, out_i32, n_rows);
        t_i8_512_flat[r] = now_ms() - t0;
        sink += out_i32[r];
    }

    for (int r = 0; r < warmup_reps; ++r) { scan_z240_l1_flat(cat_u8, q_u8, out_i32, n_rows); sink += out_i32[r]; }
    for (int r = 0; r < bench_reps; ++r) {
        double t0 = now_ms();
        scan_z240_l1_flat(cat_u8, q_u8, out_i32, n_rows);
        t_u8_flat[r] = now_ms() - t0;
        sink += out_i32[r];
    }

    for (int r = 0; r < warmup_reps; ++r) { scan_int8_dot_flat(cat_i8, q_i8, out_i32, n_rows); sink += out_i32[r]; }
    for (int r = 0; r < bench_reps; ++r) {
        double t0 = now_ms();
        scan_int8_dot_flat(cat_i8, q_i8, out_i32, n_rows);
        t_i8_flat[r] = now_ms() - t0;
        sink += out_i32[r];
    }

    for (int r = 0; r < warmup_reps; ++r) { scan_f32_dot_flat(cat_f32, q_f32, out_f32, n_rows); sink += (int64_t)out_f32[r]; }
    for (int r = 0; r < bench_reps; ++r) {
        double t0 = now_ms();
        scan_f32_dot_flat(cat_f32, q_f32, out_f32, n_rows);
        t_f32_flat[r] = now_ms() - t0;
        sink += (int64_t)out_f32[r];
    }

    for (int r = 0; r < warmup_reps; ++r) { int32_t d = 0; sink += search_z240_tiered_k16(u8_p0, u8_p1, n_rows, q_u8, q_u8 + 512, &d) + d; }
    for (int r = 0; r < bench_reps; ++r) {
        int32_t d = 0;
        double t0 = now_ms();
        int32_t idx = search_z240_tiered_k16(u8_p0, u8_p1, n_rows, q_u8, q_u8 + 512, &d);
        t_u8_tier[r] = now_ms() - t0;
        sink += idx + d;
    }

    for (int r = 0; r < warmup_reps; ++r) { int32_t s = 0; sink += search_int8_tiered_k16(i8_p0, i8_p1, n_rows, q_i8, q_i8 + 512, &s) + s; }
    for (int r = 0; r < bench_reps; ++r) {
        int32_t s = 0;
        double t0 = now_ms();
        int32_t idx = search_int8_tiered_k16(i8_p0, i8_p1, n_rows, q_i8, q_i8 + 512, &s);
        t_i8_tier[r] = now_ms() - t0;
        sink += idx + s;
    }

    for (int r = 0; r < warmup_reps; ++r) { float s = 0.0f; sink += search_f32_tiered_k16(f32_p0, f32_p1, n_rows, q_f32, q_f32 + 512, &s) + (int64_t)s; }
    for (int r = 0; r < bench_reps; ++r) {
        float s = 0.0f;
        double t0 = now_ms();
        int32_t idx = search_f32_tiered_k16(f32_p0, f32_p1, n_rows, q_f32, q_f32 + 512, &s);
        t_f32_tier[r] = now_ms() - t0;
        sink += idx + (int64_t)s;
    }

    printf("=== AVX2 Apples-to-Apples Benchmark: N=%zu, D=%d (%s, single-threaded) ===\n", n_rows, DIM, regime_tag);
    printf("Verification: Z_240 err=0 | int8 err=0 | float32 max_abs_err=%.2e | Tiered K=16 parity idx=%d (err=0)\n", max_f32_err, idx_u8);
    printf("-- Flat Full-Vector Scans (D=64/128/512 compact & D=1024) --\n");
    (void)report_bench("Flat   int8 dot  (  64 B i8, F2D)", n_rows, n_rows * 64 * sizeof(int8_t), t_i8_64_flat, bench_reps);
    (void)report_bench("Flat   int8 dot  ( 128 B i8, FMC)", n_rows, n_rows * 128 * sizeof(int8_t), t_i8_128_flat, bench_reps);
    (void)report_bench("Flat   Z_240 L1  ( 512 B, Geo60-512)", n_rows, n_rows * 512 * sizeof(uint8_t), t_u8_512_flat, bench_reps);
    (void)report_bench("Flat   int8 dot  ( 512 B, parity)", n_rows, n_rows * 512 * sizeof(int8_t), t_i8_512_flat, bench_reps);
    double p50_u8_f = report_bench("Flat   Z_240 L1  (1024 B u8)", n_rows, total_elems * sizeof(uint8_t), t_u8_flat, bench_reps);
    double p50_i8_f = report_bench("Flat   int8 dot  (1024 B i8)", n_rows, total_elems * sizeof(int8_t), t_i8_flat, bench_reps);
    double p50_f32_f = report_bench("Flat   f32  dot  (4096 B f32)", n_rows, total_elems * sizeof(float), t_f32_flat, bench_reps);
    printf("-- Tiered K=16 Two-Stage Scans (Plane 0 + Top-16 Plane 1) --\n");
    double p50_u8_t = report_bench("Tiered Z_240 L1  (512+512 B u8)", n_rows, (n_rows + TOP_K) * HALF_DIM * sizeof(uint8_t), t_u8_tier, bench_reps);
    double p50_i8_t = report_bench("Tiered int8 dot  (512+512 B i8)", n_rows, (n_rows + TOP_K) * HALF_DIM * sizeof(int8_t), t_i8_tier, bench_reps);
    double p50_f32_t = report_bench("Tiered f32  dot  (2048+2048 B f32)", n_rows, (n_rows + TOP_K) * HALF_DIM * sizeof(float), t_f32_tier, bench_reps);
    printf("Summary (N=%zu):\n", n_rows);
    printf("  * Architectural gain (Flat -> Tiered K=16): Z_240=%.2fx | int8=%.2fx | f32=%.2fx\n",
           p50_u8_f / p50_u8_t, p50_i8_f / p50_i8_t, p50_f32_f / p50_f32_t);
    printf("  * Representation ratio at equal Tiered K=16: Z_240 vs int8=%.2fx | Z_240 vs f32=%.2fx\n\n",
           p50_i8_t / p50_u8_t, p50_f32_t / p50_u8_t);

    (void)sink;
    free(t_u8_flat); free(t_i8_flat); free(t_f32_flat); free(t_i8_64_flat); free(t_i8_128_flat); free(t_u8_512_flat); free(t_i8_512_flat);
    free(t_u8_tier); free(t_i8_tier); free(t_f32_tier);
    free(cat_u8); free(q_u8); free(cat_i8); free(q_i8); free(cat_f32); free(q_f32);
    free(cat_i8_64); free(q_i8_64); free(cat_i8_128); free(q_i8_128);
    free(u8_p0); free(u8_p1); free(i8_p0); free(i8_p1); free(f32_p0); free(f32_p1);
    free(out_i32); free(out_f32);
    return 0;
}

int main(void) {
    if (run_suite_for_n(50000, 8, 40, "L3-resident Plane 0 = 24.4 MiB") != 0) return 1;
    if (run_suite_for_n(200000, 4, 20, "DRAM-bound Plane 0 = 97.7 MiB > 32 MiB L3") != 0) return 1;
    return 0;
}
