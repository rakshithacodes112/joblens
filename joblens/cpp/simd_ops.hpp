#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace joblens {

inline std::string simd_backend_name() {
#if defined(__AVX2__)
#if defined(__FMA__)
    return "AVX2+FMA";
#else
    return "AVX2";
#endif
#elif defined(__ARM_NEON) || defined(__aarch64__)
    return "ARM-NEON";
#else
    return "Scalar";
#endif
}

inline float dot_f32(const float* a, const float* b, std::size_t dim) noexcept {
#if defined(__AVX2__)
    std::size_t i = 0;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();

    for (; i + 32 <= dim; i += 32) {
        __m256 a0 = _mm256_loadu_ps(a + i);
        __m256 b0 = _mm256_loadu_ps(b + i);
        __m256 a1 = _mm256_loadu_ps(a + i + 8);
        __m256 b1 = _mm256_loadu_ps(b + i + 8);
        __m256 a2 = _mm256_loadu_ps(a + i + 16);
        __m256 b2 = _mm256_loadu_ps(b + i + 16);
        __m256 a3 = _mm256_loadu_ps(a + i + 24);
        __m256 b3 = _mm256_loadu_ps(b + i + 24);
#if defined(__FMA__)
        sum0 = _mm256_fmadd_ps(a0, b0, sum0);
        sum1 = _mm256_fmadd_ps(a1, b1, sum1);
        sum2 = _mm256_fmadd_ps(a2, b2, sum2);
        sum3 = _mm256_fmadd_ps(a3, b3, sum3);
#else
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(a0, b0));
        sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(a1, b1));
        sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(a2, b2));
        sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(a3, b3));
#endif
    }
    sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));

    for (; i + 8 <= dim; i += 8) {
        __m256 av = _mm256_loadu_ps(a + i);
        __m256 bv = _mm256_loadu_ps(b + i);
#if defined(__FMA__)
        sum0 = _mm256_fmadd_ps(av, bv, sum0);
#else
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(av, bv));
#endif
    }

    __m128 low = _mm256_castps256_ps128(sum0);
    __m128 high = _mm256_extractf128_ps(sum0, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(sum128);
    __m128 sums = _mm_add_ps(sum128, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    float total = _mm_cvtss_f32(sums);

    for (; i < dim; ++i) {
        total += a[i] * b[i];
    }
    return total;

#elif defined(__ARM_NEON) || defined(__aarch64__)
    std::size_t i = 0;
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= dim; i += 8) {
        sum0 = vfmaq_f32(sum0, vld1q_f32(a + i), vld1q_f32(b + i));
        sum1 = vfmaq_f32(sum1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    sum0 = vaddq_f32(sum0, sum1);
    for (; i + 4 <= dim; i += 4) {
        sum0 = vfmaq_f32(sum0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float total = vaddvq_f32(sum0);
    for (; i < dim; ++i) {
        total += a[i] * b[i];
    }
    return total;

#else
    std::size_t i = 0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= dim; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; i < dim; ++i) {
        total += a[i] * b[i];
    }
    return total;
#endif
}

inline float l2_norm(const float* v, std::size_t dim) noexcept {
    return std::sqrt(std::max(0.0f, dot_f32(v, v, dim)));
}

inline bool normalize_vector(const float* src, float* dst, std::size_t dim) noexcept {
    float norm = l2_norm(src, dim);
    if (norm <= 1e-12f) {
        std::fill(dst, dst + dim, 0.0f);
        return false;
    }
    float inv = 1.0f / norm;
    for (std::size_t i = 0; i < dim; ++i) {
        dst[i] = src[i] * inv;
    }
    return true;
}

inline void quantize_i8(const float* src_norm, std::int8_t* dst, float& out_scale, std::size_t dim) noexcept {
    float max_abs = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        float v = std::fabs(src_norm[i]);
        if (v > max_abs) {
            max_abs = v;
        }
    }
    if (max_abs <= 1e-12f) {
        out_scale = 0.0f;
        std::fill(dst, dst + dim, static_cast<std::int8_t>(0));
        return;
    }
    out_scale = max_abs / 127.0f;
    float inv_scale = 127.0f / max_abs;
    for (std::size_t i = 0; i < dim; ++i) {
        int q = static_cast<int>(std::lround(src_norm[i] * inv_scale));
        q = std::max(-127, std::min(127, q));
        dst[i] = static_cast<std::int8_t>(q);
    }
}

inline std::int32_t dot_i8(const std::int8_t* a, const std::int8_t* b, std::size_t dim) noexcept {
#if defined(__AVX2__)
    std::size_t i = 0;
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();

    for (; i + 32 <= dim; i += 32) {
        __m128i a0_8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        __m128i b0_8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        __m256i a0_16 = _mm256_cvtepi8_epi16(a0_8);
        __m256i b0_16 = _mm256_cvtepi8_epi16(b0_8);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0_16, b0_16));

        __m128i a1_8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16));
        __m128i b1_8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16));
        __m256i a1_16 = _mm256_cvtepi8_epi16(a1_8);
        __m256i b1_16 = _mm256_cvtepi8_epi16(b1_8);
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1_16, b1_16));
    }
    acc0 = _mm256_add_epi32(acc0, acc1);

    for (; i + 16 <= dim; i += 16) {
        __m128i a_8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        __m128i b_8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        __m256i a_16 = _mm256_cvtepi8_epi16(a_8);
        __m256i b_16 = _mm256_cvtepi8_epi16(b_8);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a_16, b_16));
    }

    __m128i lo = _mm256_castsi256_si128(acc0);
    __m128i hi = _mm256_extracti128_si256(acc0, 1);
    __m128i sum4 = _mm_add_epi32(lo, hi);
    __m128i sum2 = _mm_add_epi32(sum4, _mm_srli_si128(sum4, 8));
    __m128i sum1 = _mm_add_epi32(sum2, _mm_srli_si128(sum2, 4));
    std::int32_t total = _mm_cvtsi128_si32(sum1);

    for (; i < dim; ++i) {
        total += static_cast<std::int32_t>(a[i]) * static_cast<std::int32_t>(b[i]);
    }
    return total;
#else
    std::size_t i = 0;
    std::int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (; i + 4 <= dim; i += 4) {
        s0 += static_cast<std::int32_t>(a[i]) * static_cast<std::int32_t>(b[i]);
        s1 += static_cast<std::int32_t>(a[i + 1]) * static_cast<std::int32_t>(b[i + 1]);
        s2 += static_cast<std::int32_t>(a[i + 2]) * static_cast<std::int32_t>(b[i + 2]);
        s3 += static_cast<std::int32_t>(a[i + 3]) * static_cast<std::int32_t>(b[i + 3]);
    }
    std::int32_t total = (s0 + s1) + (s2 + s3);
    for (; i < dim; ++i) {
        total += static_cast<std::int32_t>(a[i]) * static_cast<std::int32_t>(b[i]);
    }
    return total;
#endif
}

inline float clamp_cosine_distance(float sim) noexcept {
    float d = 1.0f - sim;
    if (d < 0.0f) return 0.0f;
    if (d > 2.0f) return 2.0f;
    return d;
}

}  // namespace joblens
