# SPDX-License-Identifier: Apache-2.0
from std.sys.intrinsics import llvm_intrinsic
from std.memory import bitcast

@always_inline
def round_bf16_guarded[W: Int](x: SIMD[DType.float32, W]) -> SIMD[DType.bfloat16, W]:
    # VCVTNEPS2BF16 treats subnormal inputs as signed zero regardless of
    # MXCSR. Keep NaN payloads and both subnormal signs on the integer path.
    var magnitude = bitcast[DType.uint32, W](x) & 0x7fffffff
    var exceptional = (magnitude - 1).lt(0x007fffff) | magnitude.gt(0x7f800000)
    if exceptional.reduce_or():
        return round_bf16[W](x)
    comptime if W == 32:
        return llvm_intrinsic[
            "llvm.x86.avx512bf16.cvtne2ps2bf16.512", SIMD[DType.bfloat16, W],
            has_side_effect=False,
        ](x.slice[16, offset=16](), x.slice[16, offset=0]())
    else:
        return llvm_intrinsic[
            "llvm.x86.avx512bf16.cvtneps2bf16.512", SIMD[DType.bfloat16, W],
            has_side_effect=False,
        ](x)
