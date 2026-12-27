/* Row-local implementations. The task has proved contiguous inner strides;
 * row addresses, synchronization, and scalar epilogues stay in the owner. */
#include <riscv_vector.h>
#include <math.h>
#include <stddef.h>

static inline float intent_row_squares(const float *src, size_t width) {
    const size_t full = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(-0.0f, full);
    for (size_t j = 0; j < width;) {
        size_t n = __riscv_vsetvl_e32m4(width - j);
        vfloat32m4_t x = __riscv_vle32_v_f32m4(src + j, n);
        vfloat32m4_t squared = __riscv_vfmul_vv_f32m4(x, x, n);
        sum = __riscv_vfadd_vv_f32m4_tu(sum, sum, squared, n);
        j += n;
    }
    vfloat32m1_t zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum, zero, full));
}

static inline void intent_row_scale(const float *src, float *dst, const float *weights,
                                    float scale, size_t width) {
    for (size_t j = 0; j < width;) {
        size_t n = __riscv_vsetvl_e32m4(width - j);
        vfloat32m4_t x = __riscv_vle32_v_f32m4(src + j, n);
        vfloat32m4_t y = __riscv_vfmul_vf_f32m4(x, scale, n);
        if (weights)
            y = __riscv_vfmul_vv_f32m4(y, __riscv_vle32_v_f32m4(weights + j, n), n);
        __riscv_vse32_v_f32m4(dst + j, y, n);
        j += n;
    }
}

/* On [-87,87] the reduced exponent fits the normal binary32 range. The
 * biased rounding trick obtains both an integer-valued floating exponent
 * and its low bits in one step. Reduce with a split log(2), then evaluate
 * a degree-seven polynomial for the residual in [-log(2)/2,log(2)/2].
 * The caller must explicitly permit an approximate exponential. */
static inline vfloat32m4_t intent_exp_normal_rvv(vfloat32m4_t x, size_t n) {
    const float bias = 0x1.8p23f;
    vfloat32m4_t code = __riscv_vfmacc_vf_f32m4(
        __riscv_vfmv_v_f_f32m4(bias, n), 0x1.715476p+0f, x, n);
    vfloat32m4_t q = __riscv_vfsub_vf_f32m4(code, bias, n);
    vfloat32m4_t r = __riscv_vfnmsac_vf_f32m4(x, 0x1.62e4p-1f, q, n);
    r = __riscv_vfnmsac_vf_f32m4(r, 0x1.7f7d1cp-20f, q, n);
    vuint32m4_t raw = __riscv_vreinterpret_v_f32m4_u32m4(code);
    raw = __riscv_vsll_vx_u32m4(__riscv_vadd_vx_u32m4(raw, 127, n), 23, n);
    vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.0f / 5040.0f, n);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f / 720.0f, n), n);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f / 120.0f, n), n);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f / 24.0f, n), n);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(1.0f / 6.0f, n), n);
    p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4(0.5f, n), n);
    vfloat32m4_t one = __riscv_vfmv_v_f_f32m4(1.0f, n);
    p = __riscv_vfmadd_vv_f32m4(p, r, one, n);
    p = __riscv_vfmadd_vv_f32m4(p, r, one, n);
    return __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_u32m4_f32m4(raw), n);
}

static inline float intent_exp_store_sum(const float *src, float *dst, float shift, size_t width) {
    const size_t full = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(-0.0f, full);
    for (size_t j = 0; j < width;) {
        size_t n = __riscv_vsetvl_e32m4(width - j);
        vfloat32m4_t x = __riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(src + j, n), shift, n);
        vbool8_t normal = __riscv_vmfle_vf_f32m4_b8(__riscv_vfabs_v_f32m4(x, n), 87.0f, n);
        vfloat32m4_t values;
        if (__builtin_expect(__riscv_vcpop_m_b8(normal, n) == n, 1)) {
            values = intent_exp_normal_rvv(x, n);
            __riscv_vse32_v_f32m4(dst + j, values, n);
        } else {
            /* Overflow, subnormals and nonfinite inputs use the scalar ABI. */
            for (size_t lane = 0; lane < n; ++lane)
                dst[j + lane] = expf(src[j + lane] - shift);
            values = __riscv_vle32_v_f32m4(dst + j, n);
        }
        sum = __riscv_vfadd_vv_f32m4_tu(sum, sum, values, n);
        j += n;
    }
    vfloat32m1_t zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum, zero, full));
}
