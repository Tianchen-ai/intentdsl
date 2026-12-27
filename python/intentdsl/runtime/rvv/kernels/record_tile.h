/* SPDX-License-Identifier: Apache-2.0
 * Adapted from Weft, Copyright 2026 Weft contributors.
 * Target/Emission/{FieldStorage,RVVBitplanes,RVVContraction,RVVPartial}.cpp.
 * The packed fields are byte-addressed, including unaligned records. */
/* One or four Q4_K weights consume one Q8_K activation. Inputs point to
 * complete, little-endian records. The caller folds these float32 terms in
 * the author's group order. No horizontal sum may use a signed halfword. */
#include <riscv_vector.h>
#include <stdint.h>
#include <string.h>

/* The source is byte-addressed. Reinterpret register bits after the load to
 * avoid imposing alignment on externally supplied activation views. */
static inline vint32m1_t intent_pair_sums(const uint8_t *x) {
    vint8m1_t bytes = __riscv_vle8_v_i8m1((const int8_t *)x + 260, 32);
    vint32m1_t pairs = __riscv_vreinterpret_v_i8m1_i32m1(bytes);
    return __riscv_vwadd_vv_i32m1(__riscv_vnsra_wx_i16mf2(pairs, 0, 8),
                                  __riscv_vnsra_wx_i16mf2(pairs, 16, 8), 8);
}

static inline int32_t intent_tile_correction(const uint8_t *w, vint32m1_t sums) {
    uint64_t minimum = intent_tile_fields(w, 1);
    vuint64m1_t scalar = __riscv_vmv_s_x_u64m1(minimum, 1);
    vuint8m1_t bits = __riscv_vreinterpret_v_u64m1_u8m1(scalar);
    vuint8mf4_t codes = __riscv_vlmul_trunc_v_u8m1_u8mf4(bits);
    vuint32m1_t factors = __riscv_vzext_vf4_u32m1(codes, 8);
    vint32m1_t bias = __riscv_vmul_vv_i32m1(
        sums, __riscv_vreinterpret_v_u32m1_i32m1(factors), 8);
    vint32m1_t zero = __riscv_vmv_s_x_i32m1(0, 1);
    return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(bias, zero, 8));
}

static inline float intent_tile_value(const uint8_t *w, vint32m4_t total,
                                      vint32m1_t sums, float scale) {
    int32_t correction = intent_tile_correction(w, sums);
    vint32m1_t zero = __riscv_vmv_s_x_i32m1(0, 1);
    int32_t positive = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m4_i32m1(total, zero, 32));
    _Float16 d, dmin;
    memcpy(&d, w, sizeof(d));
    memcpy(&dmin, w + 2, sizeof(dmin));
    return scale * ((float)d * positive - (float)dmin * correction);
}

/* Products are bounded by 128*15 before multiplying by six-bit factors.
 * Across all eight groups the per-lane result fits int32. */
static inline vint32m4_t intent_tile_pair(vint32m4_t acc, const uint8_t *w,
                                          vint8m1_t even, vint8m1_t odd,
                                          uint64_t scales) {
    vuint8m1_t pack = __riscv_vle8_v_u8m1(w, 32);
    vuint8m1_t lo = __riscv_vand_vx_u8m1(pack, 15, 32);
    vuint8m1_t hi = __riscv_vsrl_vx_u8m1(pack, 4, 32);
    vint16m2_t p = __riscv_vwmulsu_vv_i16m2(even, lo, 32);
    vint16m2_t q = __riscv_vwmulsu_vv_i16m2(odd, hi, 32);
    acc = __riscv_vwmacc_vx_i32m4(acc, (uint8_t)scales, p, 32);
    return __riscv_vwmacc_vx_i32m4(acc, (uint8_t)(scales >> 8), q, 32);
}

static __attribute__((noinline)) void intent_dot_q4_q8_portable(
    const uint8_t *x, const uint8_t *w0, const uint8_t *w1,
    const uint8_t *w2, const uint8_t *w3, float *out0, float *out1,
    float *out2, float *out3) {
    vint32m4_t a0 = __riscv_vmv_v_x_i32m4(0, 32);
    vint32m4_t a1 = a0, a2 = a0, a3 = a0;
    uint64_t s0 = intent_tile_fields(w0, 0), s1 = intent_tile_fields(w1, 0);
    uint64_t s2 = intent_tile_fields(w2, 0), s3 = intent_tile_fields(w3, 0);
    for (int pair = 0; pair < 4; ++pair) {
        const int8_t *p = (const int8_t *)x + 4 + pair * 64;
        vint8m1_t even = __riscv_vle8_v_i8m1(p, 32);
        vint8m1_t odd = __riscv_vle8_v_i8m1(p + 32, 32);
        int base = 16 + 32 * pair;
        a0 = intent_tile_pair(a0, w0 + base, even, odd, s0);
        a1 = intent_tile_pair(a1, w1 + base, even, odd, s1);
        a2 = intent_tile_pair(a2, w2 + base, even, odd, s2);
        a3 = intent_tile_pair(a3, w3 + base, even, odd, s3);
        s0 >>= 16;
        s1 >>= 16;
        s2 >>= 16;
        s3 >>= 16;
    }
    float scale;
    memcpy(&scale, x, sizeof(scale));
    vint32m1_t sums = intent_pair_sums(x);
    *out0 = intent_tile_value(w0, a0, sums, scale);
    *out1 = intent_tile_value(w1, a1, sums, scale);
    *out2 = intent_tile_value(w2, a2, sums, scale);
    *out3 = intent_tile_value(w3, a3, sums, scale);
}

/* Weft RVVPartial: eight independent widening reductions, followed by
 * two four-term chains. The widening reductions leave their results in
 * element zero. Keep those elements in vector registers through scaling.
 * Every 32-member sum is <=61440 in magnitude, multiplied by <=63 and
 * combined eight ways, so no signed i32 intermediate can overflow. */
static inline int32_t intent_scaled_partials(const uint8_t *w, const int8_t *x,
                                             uint64_t factors) {
#define INTENT_PRODUCT_PAIR(i) \
    vuint8m1_t raw##i = __riscv_vle8_v_u8m1(w + 32 * (i), 32); \
    vint16m2_t lo##i = __riscv_vwmulsu_vv_i16m2( \
        __riscv_vle8_v_i8m1(x + 64 * (i), 32), __riscv_vand_vx_u8m1(raw##i, 15, 32), 32); \
    vint16m2_t hi##i = __riscv_vwmulsu_vv_i16m2( \
        __riscv_vle8_v_i8m1(x + 64 * (i) + 32, 32), __riscv_vsrl_vx_u8m1(raw##i, 4, 32), 32)
    INTENT_PRODUCT_PAIR(0);
    INTENT_PRODUCT_PAIR(1);
    INTENT_PRODUCT_PAIR(2);
    INTENT_PRODUCT_PAIR(3);
#undef INTENT_PRODUCT_PAIR
    vint32m1_t seed = __riscv_vmv_v_x_i32m1(0, 1);
#define INTENT_REDUCE_PAIR(i) \
    vint32m1_t a##i = __riscv_vwredsum_vs_i16m2_i32m1(lo##i, seed, 32); \
    vint32m1_t b##i = __riscv_vwredsum_vs_i16m2_i32m1(hi##i, seed, 32)
    INTENT_REDUCE_PAIR(0);
    INTENT_REDUCE_PAIR(1);
    INTENT_REDUCE_PAIR(2);
    INTENT_REDUCE_PAIR(3);
#undef INTENT_REDUCE_PAIR
    vint32m1_t left = __riscv_vmul_vx_i32m1(a0, (uint8_t)factors, 1);
    vint32m1_t right = __riscv_vmul_vx_i32m1(a2, (uint8_t)(factors >> 32), 1);
    left = __riscv_vmacc_vx_i32m1(left, (uint8_t)(factors >> 8), b0, 1);
    right = __riscv_vmacc_vx_i32m1(right, (uint8_t)(factors >> 40), b2, 1);
    left = __riscv_vmacc_vx_i32m1(left, (uint8_t)(factors >> 16), a1, 1);
    right = __riscv_vmacc_vx_i32m1(right, (uint8_t)(factors >> 48), a3, 1);
    left = __riscv_vmacc_vx_i32m1(left, (uint8_t)(factors >> 24), b1, 1);
    right = __riscv_vmacc_vx_i32m1(right, (uint8_t)(factors >> 56), b3, 1);
    return __riscv_vmv_x_s_i32m1_i32(left) + __riscv_vmv_x_s_i32m1_i32(right);
}

/* Two 16-member planes share a single 6-bit factor. As in Weft's
 * RVVContraction grouped MAC, finish the i16 partial before scaling.
 * |(i8*u4)+(i8*u4)| <= 3840, but a 32-element group needs an i32 sum.
 * Reducing each pair immediately avoids four live e32,m4 accumulators. */
static inline float intent_dot_q4_q8_short(const uint8_t *input, const uint8_t *record) {
    const uint8_t *w = __builtin_assume_aligned(record, 4);
    const uint8_t *x = __builtin_assume_aligned(input, 4);
    uint64_t factors = intent_tile_fields(w, 0);
    int32_t positive = 0;
    int32_t correction;
#if __riscv_v_min_vlen >= 256
    // The caller proves four-byte alignment and a minimum VLEN on every
    // worker. Serialized metadata can span the full signed i16 range.
    positive = intent_scaled_partials(w + 16, (const int8_t *)x + 4, factors);
    vint16mf2x2_t pairs = __riscv_vlseg2e16_v_i16mf2x2((const int16_t *)(x + 260), 8);
    vint32m1_t sums = __riscv_vwadd_vv_i32m1(
        __riscv_vget_v_i16mf2x2_i16mf2(pairs, 0),
        __riscv_vget_v_i16mf2x2_i16mf2(pairs, 1), 8);
    correction = intent_tile_correction(w, sums);
#else
    uint64_t minima = intent_tile_fields(w, 1);
    vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
    if (__riscv_vsetvlmax_e8m1() >= 32) {
        positive = intent_scaled_partials(w + 16, (const int8_t *)x + 4, factors);
    } else {
        for (int pair = 0; pair < 4; ++pair) {
            const int8_t *p = (const int8_t *)x + 4 + 64 * pair;
            const uint8_t *z = w + 16 + 32 * pair;
            vuint8m1_t u = __riscv_vle8_v_u8m1(z, 16);
            vuint8m1_t v = __riscv_vle8_v_u8m1(z + 16, 16);
            vint16m2_t lo = __riscv_vwmulsu_vv_i16m2(
                __riscv_vle8_v_i8m1(p, 16), __riscv_vand_vx_u8m1(u, 15, 16), 16);
            lo = __riscv_vwmaccsu_vv_i16m2(lo,
                __riscv_vle8_v_i8m1(p + 16, 16), __riscv_vand_vx_u8m1(v, 15, 16), 16);
            vint16m2_t hi = __riscv_vwmulsu_vv_i16m2(
                __riscv_vle8_v_i8m1(p + 32, 16), __riscv_vsrl_vx_u8m1(u, 4, 16), 16);
            hi = __riscv_vwmaccsu_vv_i16m2(hi,
                __riscv_vle8_v_i8m1(p + 48, 16), __riscv_vsrl_vx_u8m1(v, 4, 16), 16);
            positive += (uint8_t)factors * __riscv_vmv_x_s_i32m1_i32(
                __riscv_vwredsum_vs_i16m2_i32m1(lo, zero, 16));
            positive += (uint8_t)(factors >> 8) * __riscv_vmv_x_s_i32m1_i32(
                __riscv_vwredsum_vs_i16m2_i32m1(hi, zero, 16));
            factors >>= 16;
        }
    }
    vint16m1x2_t pair = __riscv_vlseg2e16_v_i16m1x2((const int16_t *)(x + 260), 8);
    vint32m2_t sums = __riscv_vwadd_vv_i32m2(__riscv_vget_v_i16m1x2_i16m1(pair, 0),
                                             __riscv_vget_v_i16m1x2_i16m1(pair, 1), 8);
    vuint64m1_t scalar = __riscv_vmv_s_x_u64m1(minima, 1);
    vuint8mf2_t codes = __riscv_vlmul_trunc_v_u8m1_u8mf2(
        __riscv_vreinterpret_v_u64m1_u8m1(scalar));
    vint32m2_t bias = __riscv_vmul_vv_i32m2(sums, __riscv_vreinterpret_v_u32m2_i32m2(
        __riscv_vzext_vf4_u32m2(codes, 8)), 8);
    correction = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m2_i32m1(bias, zero, 8));
#endif
    _Float16 d, dmin;
    float scale;
    memcpy(&d, w, sizeof(d));
    memcpy(&dmin, w + 2, sizeof(dmin));
    memcpy(&scale, x, sizeof(scale));
    return scale * ((float)d * positive - (float)dmin * correction);
}

/* On a 256-bit vector unit a packed quartet is one m4 window. Load all
 * eight activation groups once, permute groups by nibble, and issue two
 * independent widening products per column. Each product is sliced into
 * four m2 partials without addressing individual groups in memory. */
static inline vint32m4_t intent_accumulate_window(vint16m8_t p, uint64_t sc) {
    vint16m2_t p0 = __riscv_vget_v_i16m8_i16m2(p, 0);
    vint16m2_t p1 = __riscv_vget_v_i16m8_i16m2(p, 1);
    vint16m2_t p2 = __riscv_vget_v_i16m8_i16m2(p, 2);
    vint16m2_t p3 = __riscv_vget_v_i16m8_i16m2(p, 3);
    vint32m4_t a = __riscv_vwmul_vx_i32m4(p0, (uint8_t)sc, 32);
    a = __riscv_vwmacc_vx_i32m4(a, (uint8_t)(sc >> 16), p1, 32);
    a = __riscv_vwmacc_vx_i32m4(a, (uint8_t)(sc >> 32), p2, 32);
    return __riscv_vwmacc_vx_i32m4(a, (uint8_t)(sc >> 48), p3, 32);
}

static inline float intent_dot_window(const uint8_t *input, vint8m4_t even, vint8m4_t odd,
                                      vint32m1_t sums, float gain) {
    const uint8_t *w = __builtin_assume_aligned(input, 4);
    uint64_t scales = intent_tile_fields(w, 0);
    vuint8m4_t bytes = __riscv_vle8_v_u8m4(w + 16, 128);
    vuint8m4_t lo = __riscv_vand_vx_u8m4(bytes, 15, 128);
    vuint8m4_t hi = __riscv_vsrl_vx_u8m4(bytes, 4, 128);
    vint32m4_t a = intent_accumulate_window(__riscv_vwmulsu_vv_i16m8(even, lo, 128), scales);
    vint32m4_t b = intent_accumulate_window(__riscv_vwmulsu_vv_i16m8(odd, hi, 128), scales >> 8);
    return intent_tile_value(w, __riscv_vadd_vv_i32m4(a, b, 32), sums, gain);
}

static inline void intent_dot_q4_q8_tile(
    const uint8_t *x, const uint8_t *w0, const uint8_t *w1,
    const uint8_t *w2, const uint8_t *w3, float *out0, float *out1,
    float *out2, float *out3) {
    if (__riscv_vsetvlmax_e8m1() != 32 ||
        (((uintptr_t)x | (uintptr_t)w0 | (uintptr_t)w1 | (uintptr_t)w2 | (uintptr_t)w3) & 3)) {
        intent_dot_q4_q8_portable(x, w0, w1, w2, w3, out0, out1, out2, out3);
        return;
    }
    const int8_t *codes = (const int8_t *)x + 4;
    vint8m8_t all = __riscv_vle8_v_i8m8(codes, 256);
    vint8m4_t even = __riscv_vundefined_i8m4();
    vint8m4_t odd = __riscv_vundefined_i8m4();
#define INTENT_DEINTERLEAVE(j) do { \
    even = __riscv_vset_v_i8m1_i8m4(even, j, __riscv_vget_v_i8m8_i8m1(all, 2 * (j))); \
    odd = __riscv_vset_v_i8m1_i8m4(odd, j, __riscv_vget_v_i8m8_i8m1(all, 2 * (j) + 1)); \
} while (0)
    INTENT_DEINTERLEAVE(0);
    INTENT_DEINTERLEAVE(1);
    INTENT_DEINTERLEAVE(2);
    INTENT_DEINTERLEAVE(3);
#undef INTENT_DEINTERLEAVE
    float gain;
    memcpy(&gain, __builtin_assume_aligned(x, 4), 4);
    vint32m1_t sums = intent_pair_sums(x);
    /* Keep at most one packed column live across the widening products.
     * The empty constraints order issue only. Pointers are unchanged and
     * the activation windows stay resident, with no hardware fence. */
    *out0 = intent_dot_window(w0, even, odd, sums, gain);
    __asm__ volatile ("" : "+r"(w1) : "f"(*out0));
    *out1 = intent_dot_window(w1, even, odd, sums, gain);
    __asm__ volatile ("" : "+r"(w2) : "f"(*out1));
    *out2 = intent_dot_window(w2, even, odd, sums, gain);
    __asm__ volatile ("" : "+r"(w3) : "f"(*out2));
    *out3 = intent_dot_window(w3, even, odd, sums, gain);
}
