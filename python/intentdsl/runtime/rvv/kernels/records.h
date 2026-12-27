/* One fixed-size K-quant record per call. CPU owners and reduction loops
 * supply the addresses. No batch or matrix extent is baked into a kernel. */
#include <riscv_vector.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <fenv.h>

static inline float intent_half_field(const uint8_t *p) {
    _Float16 value;
    memcpy(&value, p, 2);
    return (float)value;
}

static inline int intent_q4_factor(const uint8_t *w, int j, int minimum) {
    const uint8_t byte = w[4 + (j & 3) + 4 * minimum];
    return j < 4 ? byte & 63 : ((byte >> 6) << 4) | ((w[8 + j] >> (4 * minimum)) & 15);
}

/* One native chunk holds 64 scaled values. Four independent sixteen-byte
 * sums are reduced directly from the narrowed halfwords. The regular
 * path below handles different VLENs and non-default rounding modes. */
static inline void intent_encode_chunk(const float *src, float inv, uint8_t *codes,
                                       uint8_t *sums) {
    vfloat32m8_t x = __riscv_vle32_v_f32m8(src, 64);
    vfloat32m8_t scaled = __riscv_vfmul_vf_f32m8(x, inv, 64);
    /* abs(x) <= abs(peak), so the rounded normal code is in [-127,127]. */
    vint16m4_t h = __riscv_vfncvt_x_f_w_i16m4(scaled, 64);
    __riscv_vse8_v_i8m2((int8_t *)codes, __riscv_vnsra_wx_i8m2(h, 0, 64), 64);
    vint16m1_t zero = __riscv_vmv_s_x_i16m1(0, 1);
#define INTENT_SUM_PART(i) do { \
    vint16m1_t lanes = __riscv_vget_v_i16m4_i16m1(h, i); \
    vint16m1_t total = __riscv_vredsum_vs_i16m1_i16m1(lanes, zero, 16); \
    int16_t value = __riscv_vmv_x_s_i16m1_i16(total); \
    memcpy(sums + 2 * (i), &value, 2); \
} while (0)
    INTENT_SUM_PART(0);
    INTENT_SUM_PART(1);
    INTENT_SUM_PART(2);
    INTENT_SUM_PART(3);
#undef INTENT_SUM_PART
}

static inline void intent_pack_q8(const void *input, int64_t sx, void *output, int64_t sy,
                                  int prefer_negative) {
    const float *src = (const float *)input;
    uint8_t *dst = (uint8_t *)output;
    float gathered[256];
    uint8_t encoded[292];
    if (sx != 1) {
        for (int i = 0; i < 256; ++i) gathered[i] = src[i * sx];
        src = gathered;
    }
    if (sy != 1) dst = encoded;

    /* All supported e32m4 lengths divide one record. Keep the running
     * extrema in lanes until the final reduction. This also makes the
     * negative-tie variant a single read of the source before encoding. */
    size_t width = __riscv_vsetvl_e32m4(256);
    vfloat32m4_t hi = __riscv_vle32_v_f32m4(src, width);
    vfloat32m4_t lo = hi;
    for (size_t i = width; i < 256; i += width) {
        const vfloat32m4_t x = __riscv_vle32_v_f32m4(src + i, width);
        lo = __riscv_vfmin_vv_f32m4(lo, x, width);
        hi = __riscv_vfmax_vv_f32m4(hi, x, width);
    }
    vfloat32m1_t zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    float maximum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(hi, zero, width));
    float minimum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmin_vs_f32m4_f32m1(lo, zero, width));
    float peak = maximum > -minimum ? maximum : minimum;
    if (peak == 0.0f) {
        memset(dst, 0, 292);
    } else {
        if (!prefer_negative && maximum == -minimum) {
            for (int i = 0; i < 256; i += width) {
                vfloat32m4_t x = __riscv_vle32_v_f32m4(src + i, width);
                vbool8_t hit = __riscv_vmfeq_vf_f32m4_b8(__riscv_vfabs_v_f32m4(x, width), maximum, width);
                long pos = __riscv_vfirst_m_b8(hit, width);
                if (pos >= 0) { peak = src[i + pos]; break; }
            }
        }
        const float inv = -127.0f / peak;
        const float scale = 1.0f / inv;
        memcpy(dst, &scale, 4);
        if (__riscv_vsetvlmax_e16m1() == 16 && isfinite(inv) && fegetround() == FE_TONEAREST) {
            for (int j = 0; j < 256; j += 64)
                intent_encode_chunk(src + j, inv, dst + 4 + j, dst + 260 + j / 8);
        } else for (int j = 0; j < 16; ++j) {
            int16_t sum = 0;
            for (int i = 0; i < 16;) {
                size_t vl = __riscv_vsetvl_e32m4(16 - i);
                int offset = j * 16 + i;
                vfloat32m4_t x = __riscv_vle32_v_f32m4(src + offset, vl);
                vint32m4_t q = __riscv_vfcvt_x_f_v_i32m4_rm(
                    __riscv_vfmul_vf_f32m4(x, inv, vl), __RISCV_FRM_RNE, vl);
                q = __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(q, 127, vl), -128, vl);
                vint16m2_t h = __riscv_vnsra_wx_i16m2(q, 0, vl);
                vint8m1_t b = __riscv_vnsra_wx_i8m1(h, 0, vl);
                __riscv_vse8_v_i8m1((int8_t *)dst + 4 + offset, b, vl);
                vint16m1_t partial = __riscv_vredsum_vs_i16m2_i16m1(
                    h, __riscv_vmv_s_x_i16m1(sum, 1), vl);
                sum = __riscv_vmv_x_s_i16m1_i16(partial);
                i += vl;
            }
            memcpy(dst + 260 + 2 * j, &sum, 2);
        }
    }
    if (sy != 1)
        for (int j = 0; j < 292; ++j) ((uint8_t *)output)[j * sy] = dst[j];
}

static inline vfloat32m4_t intent_decode_group(vuint8m1_t q, float scale, float minimum, size_t vl) {
    vuint16m2_t h = __riscv_vzext_vf2_u16m2(q, vl);
    vfloat32m4_t x = __riscv_vfwcvt_f_xu_v_f32m4(h, vl);
    return __riscv_vfsub_vf_f32m4(__riscv_vfmul_vf_f32m4(x, scale, vl), minimum, vl);
}

static inline void intent_unpack_q4(const void *input, int64_t sx, void *output, int64_t sy) {
    const uint8_t *w = (const uint8_t *)input;
    float *dst = (float *)output;
    uint8_t compact[144];
    if (sx != 1) {
        for (int i = 0; i < 144; ++i) compact[i] = w[i * sx];
        w = compact;
    }
    const float d = intent_half_field(w), bias = intent_half_field(w + 2);
    uint64_t scales = intent_tile_fields(w, 0);
    uint64_t minima = intent_tile_fields(w, 1);
    // A 32-byte plane supplies two independent 32-member groups.
    // Decode each byte once. e8m1, e16m2 and e32m4 have the same VLMAX.
    for (int j = 0; j < 8; j += 2) {
        float s0 = d * (int)(scales & 63), s1 = d * (int)((scales >> 8) & 63);
        float m0 = bias * (int)(minima & 63), m1 = bias * (int)((minima >> 8) & 63);
        scales >>= 16;
        minima >>= 16;
        for (int i = 0; i < 32;) {
            // A complete plane needs only one trip when it fits. Retain the
            // returned VL and strip-mine the remainder on shorter machines.
            size_t vl = __riscv_vsetvlmax_e8m1() >= 32
                            ? 32 : __riscv_vsetvl_e8m1(32 - i);
            vuint8m1_t bits = __riscv_vle8_v_u8m1(w + 16 + 16 * j + i, vl);
            vuint8m1_t lo = __riscv_vand_vx_u8m1(bits, 15, vl);
            vuint8m1_t hi = __riscv_vsrl_vx_u8m1(bits, 4, vl);
            // Retire the first LMUL=4 value before widening the second.
            // Only the narrow high plane crosses the first store.
            vfloat32m4_t a = intent_decode_group(lo, s0, m0, vl);
            float *x = dst + (32 * j + i) * sy;
            float *y = x + 32 * sy;
            if (sy == 1)
                __riscv_vse32_v_f32m4(x, a, vl);
            else
                __riscv_vsse32_v_f32m4(x, sy * (ptrdiff_t)sizeof(float), a, vl);
            vfloat32m4_t b = intent_decode_group(hi, s1, m1, vl);
            if (sy == 1)
                __riscv_vse32_v_f32m4(y, b, vl);
            else
                __riscv_vsse32_v_f32m4(y, sy * (ptrdiff_t)sizeof(float), b, vl);
            i += vl;
        }
    }
}

static inline float intent_dot_q4_q8(const uint8_t *w, int64_t sw, const uint8_t *x, int64_t sx) {
    uint8_t weight[144], activation[292];
    if (sw != 1) {
        for (int i = 0; i < 144; ++i) weight[i] = w[i * sw];
        w = weight;
    }
    if (sx != 1) {
        for (int i = 0; i < 292; ++i) activation[i] = x[i * sx];
        x = activation;
    }
    float scale;
    memcpy(&scale, x, 4);
    int32_t sum = 0, correction = 0;
    for (int j = 0; j < 8; ++j) {
        int16_t partial[2];
        memcpy(partial, x + 260 + j * 4, 4);
        correction += intent_q4_factor(w, j, 1) * (partial[0] + partial[1]);
        /* A subgroup can exceed a signed halfword. Widen before reduction. */
        vint32m1_t acc = __riscv_vmv_s_x_i32m1(0, 1);
        for (int i = 0; i < 32;) {
            size_t vl = __riscv_vsetvl_e8m1(32 - i);
            vuint8m1_t q = __riscv_vle8_v_u8m1(w + 16 + 32 * (j / 2) + i, vl);
            q = (j & 1) ? __riscv_vsrl_vx_u8m1(q, 4, vl) : __riscv_vand_vx_u8m1(q, 15, vl);
            vint8m1_t a = __riscv_vle8_v_i8m1((const int8_t *)x + 4 + j * 32 + i, vl);
            acc = __riscv_vwredsum_vs_i16m2_i32m1(__riscv_vwmulsu_vv_i16m2(a, q, vl), acc, vl);
            i += vl;
        }
        sum += intent_q4_factor(w, j, 0) * __riscv_vmv_x_s_i32m1_i32(acc);
    }
    return scale * (intent_half_field(w) * sum - intent_half_field(w + 2) * correction);
}

/* Keep the byte-aligned fallback out of the packed inner loop. Otherwise
 * merging its epilogue loses alignment for the two binary16 fields. */
static __attribute__((unused, noinline, cold)) float
intent_unaligned_record(const uint8_t *w, const uint8_t *x) {
    return intent_dot_q4_q8(w, 1, x, 1);
}
