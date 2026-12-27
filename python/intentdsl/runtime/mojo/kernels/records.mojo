# A local record has fixed byte offsets. All prefix coordinates and strides
# are supplied by the generated owner task, including the enclosing reduction.
from std.memory import bitcast
from std.sys.intrinsics import llvm_intrinsic


@always_inline
def _record_byte[step: Int](p: Pointer[Int8, MutUntrackedOrigin], i: Int) -> Int:
    return Int(p[unsafe_offset=i * step]) & 255


@always_inline
def _record_half[step: Int](p: Pointer[Int8, MutUntrackedOrigin], i: Int) -> Float32:
    var bits = _record_byte[step](p, i) | (_record_byte[step](p, i + 1) << 8)
    return Float32(bitcast[DType.float16](UInt16(bits)))


@always_inline
def _q4_factor[step: Int](p: Pointer[Int8, MutUntrackedOrigin], j: Int, minimum: Int) -> Int:
    var a = _record_byte[step](p, 4 + (j & 3) + 4 * minimum)
    if j < 4:
        return a & 63
    return ((a >> 6) << 4) | ((_record_byte[step](p, 8 + j) >> (4 * minimum)) & 15)


@always_inline
def _record_block[step: Int](x: Pointer[Float32, MutUntrackedOrigin], i: Int) -> SIMD[DType.float32, 16]:
    comptime if step == 1:
        return x.unsafe_offset(i).unsafe_load[width=16]()
    else:
        var result = SIMD[DType.float32, 16](0)
        comptime for lane in range(16):
            result[lane] = x[unsafe_offset=(i + lane) * step]
        return result


@always_inline
def intent_pack_q8[sx: Int, sy: Int, prefer_negative: Bool](
    x: Pointer[Float32, MutUntrackedOrigin], y: Pointer[Int8, MutUntrackedOrigin]
):
    comptime F = SIMD[DType.float32, 16]
    var maxima = F(0)
    var minima = F(0)
    for j in range(16):
        var values = _record_block[sx](x, 16 * j)
        maxima = values.gt(maxima).select(values, maxima)
        minima = values.lt(minima).select(values, minima)
    var high = maxima.reduce_max()
    var low = minima.reduce_min()
    var peak = high if high > -low else low
    var inv = Float32(0)
    var scale = Float32(0)
    if peak != 0:
        comptime if not prefer_negative:
            if high == -low:
                for i in range(256):
                    var a = x[unsafe_offset=i * sx]
                    if abs(a) == high:
                        peak = a
                        break
        inv = Float32(-127) / peak
        scale = Float32(1) / inv
    var bits = bitcast[DType.uint32](scale)
    comptime for i in range(4):
        y[unsafe_offset=i * sy] = Int8((bits >> UInt32(i * 8)) & 255)
    for j in range(16):
        var scaled = _record_block[sx](x, 16 * j) * inv
        var rounded = llvm_intrinsic["llvm.roundeven", F](scaled)
        var q = rounded.clamp(-128.0, 127.0).cast[DType.int8]()
        comptime if sy == 1:
            y.unsafe_offset(4 + j * 16).unsafe_store(q)
        else:
            comptime for lane in range(16):
                y[unsafe_offset=(4 + j * 16 + lane) * sy] = q[lane]
        var total = q.cast[DType.int16]().reduce_add()
        y[unsafe_offset=(260 + 2 * j) * sy] = Int8(total & 255)
        y[unsafe_offset=(261 + 2 * j) * sy] = Int8(total >> 8)


@always_inline
def _nibbles[step: Int](p: Pointer[Int8, MutUntrackedOrigin], j: Int, offset: Int) -> SIMD[DType.int32, 16]:
    var base = 16 + (j // 2) * 32 + offset
    var codes = SIMD[DType.int8, 16](0)
    comptime if step == 1:
        codes = p.unsafe_offset(base).unsafe_load[width=16]()
    else:
        comptime for lane in range(16):
            codes[lane] = p[unsafe_offset=(base + lane) * step]
    var packed = codes.cast[DType.uint8]()
    if (j & 1) != 0:
        packed = packed >> 4
    return (packed & 15).cast[DType.int32]()


@always_inline
def intent_unpack_q4[sw: Int, sy: Int](
    w: Pointer[Int8, MutUntrackedOrigin], y: Pointer[Float32, MutUntrackedOrigin]
):
    var d = _record_half[sw](w, 0)
    var m = _record_half[sw](w, 2)
    for j in range(8):
        var scale = d * Float32(_q4_factor[sw](w, j, 0))
        var bias = m * Float32(_q4_factor[sw](w, j, 1))
        comptime for half in range(2):
            var values = _nibbles[sw](w, j, 16 * half).cast[DType.float32]() * scale - bias
            comptime if sy == 1:
                y.unsafe_offset(j * 32 + 16 * half).unsafe_store(values)
            else:
                comptime for lane in range(16):
                    y[unsafe_offset=(j * 32 + 16 * half + lane) * sy] = values[lane]


@always_inline
def intent_dot_q4_q8[sw: Int, sx: Int](
    w: Pointer[Int8, MutUntrackedOrigin], x: Pointer[Int8, MutUntrackedOrigin]
) -> Float32:
    var bits = UInt32(0)
    comptime for i in range(4):
        bits |= UInt32(_record_byte[sx](x, i)) << UInt32(8 * i)
    var scale = bitcast[DType.float32](bits)
    var sums = SIMD[DType.int32, 16](0)
    var correction = Int32(0)
    comptime for j in range(8):
        var factor = Int32(_q4_factor[sw](w, j, 0))
        var bias = Int32(_q4_factor[sw](w, j, 1))
        var terms = SIMD[DType.int32, 16](0)
        comptime for half in range(2):
            comptime start = 4 + j * 32 + 16 * half
            comptime b = 260 + 4 * j + 2 * half
            var raw = _record_byte[sx](x, b) | (_record_byte[sx](x, b + 1) << 8)
            correction += bias * Int32(bitcast[DType.int16](UInt16(raw)))
            var q = SIMD[DType.int8, 16](0)
            comptime if sx == 1:
                q = x.unsafe_offset(start).unsafe_load[width=16]()
            else:
                comptime for lane in range(16):
                    q[lane] = x[unsafe_offset=(start + lane) * sx]
            terms += q.cast[DType.int32]() * _nibbles[sw](w, j, 16 * half)
        sums += terms * factor
    return scale * (_record_half[sw](w, 0) * Float32(sums.reduce_add()) -
                    _record_half[sw](w, 2) * Float32(correction))
