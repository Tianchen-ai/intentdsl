/* Local arithmetic for an RVV task. Compiled with the task and its host entry. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <riscv_vector.h>

/* Full contiguous half packet. The operation verifier bounds VL by 32. */
static inline vfloat32m1_t intent_widen_half_packet(const _Float16 *p, size_t vl) {
#if defined(__riscv_zvfh)
    return __riscv_vfwcvt_f_f_v_f32m1(__riscv_vle16_v_f16mf2(p, vl), vl);
#else
    float packet[32];
    for (size_t lane = 0; lane < vl; ++lane) packet[lane] = (float)p[lane];
    return __riscv_vle32_v_f32m1(packet, vl);
#endif
}

static inline float intent_bfloat_load(uint16_t raw) {
    uint32_t bits = (uint32_t)raw << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static inline uint16_t intent_bfloat_store(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffU) > 0x7f800000U)
        return (uint16_t)((bits >> 16) | 0x40U);
    return (uint16_t)((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

/* Bitwise conversion is distinct from a numerical cast even for 16-bit data. */
#define INTENT_BITS(T, x) __extension__ ({ \
    __typeof__(x) src_ = (x); T dst_; \
    _Static_assert(sizeof(src_) == sizeof(dst_), "inconsistent bit widths"); \
    memcpy(&dst_, &src_, sizeof(dst_)); dst_; })
