# Each lane consumes one contiguous pair of serialized records.
# A dot4 has magnitude <= 4*15*128. Each group spans eight dot4 lanes.
# Even with scale 63 all 256 products fit i32, as do the signed bias sums.
@always_inline
def _record_factors(w: Pointer[Int8, MutUntrackedOrigin]) -> Tuple[
    SIMD[DType.uint8, 8], SIMD[DType.uint8, 8]
]:
    comptime U4 = SIMD[DType.uint8, 4]
    var fields = bitcast[DType.uint8, 8](w.unsafe_offset(4).unsafe_load[width=8]())
    var extra = bitcast[DType.uint8, 4](w.unsafe_offset(12).unsafe_load[width=4]())
    var base = fields & SIMD[DType.uint8, 8](63)
    var upper = ((fields >> 2) & SIMD[DType.uint8, 8](48)) | ((extra & U4(15)).join(extra >> 4))
    var factors = base.slice[4]().join(upper.slice[4]())
    var minima = base.slice[4, offset=4]().join(upper.slice[4, offset=4]())
    return (factors, minima)


@always_inline
def _record_pair_terms(
    w: Pointer[Int8, MutUntrackedOrigin], x: Pointer[Int8, MutUntrackedOrigin]
) -> Tuple[SIMD[DType.int32, 16], SIMD[DType.int32, 8]]:
    comptime DotLanes = SIMD[DType.int32, 16]
    var (factors, minima) = _record_factors(w)
    var bias = bitcast[DType.int16, 16](x.unsafe_offset(260).unsafe_load[width=32]())
    var total = DotLanes(0)
    # Widen the eight factors together. A single word permute then
    # broadcasts one scale per 32-byte group of the current packet.
    var f = factors.cast[DType.int16]()
    var all_factors = f.join(f).join(f.join(f))
    # Each packet holds low nibbles of two even scale groups and
    # high nibbles of the next two odd groups. Reorder the activation
    # packets once per shared operand. Do not move FP32 work across
    # the serialized record boundary.
    comptime for packet in range(2):
        var code = bitcast[DType.uint8, 64](
            w.unsafe_offset(16 + 64 * packet).unsafe_load[width=64]()
        )
        comptime for half in range(2):
            comptime group = packet * 4 + half
            var q = (code >> SIMD[DType.uint8, 64](UInt8(half * 4))) & SIMD[DType.uint8, 64](15)
            var p = x.unsafe_offset(4 + 32 * group)
            var signed = p.unsafe_load[width=32]().join(p.unsafe_offset(64).unsafe_load[width=32]())
            # PMADDUBSW saturation is unreachable: 2*15*128 = 3840.
            var words = llvm_intrinsic[
                "llvm.x86.avx512.pmaddubs.w.512", SIMD[DType.int16, 32],
                has_side_effect=False
            ](q, signed)
            var index = SIMD[DType.int16, 16](Int16(group)).join(
                SIMD[DType.int16, 16](Int16(group + 2))
            )
            var factors16 = llvm_intrinsic[
                "llvm.x86.avx512.permvar.hi.512", SIMD[DType.int16, 32], has_side_effect=False
            ](all_factors, index)
            total = llvm_intrinsic[
                "llvm.x86.avx512.vpdpwssd.512", DotLanes, has_side_effect=False
            ](total, words, factors16)
    # The two signed 16-lane sums share a single minimum. Widen
    # before adding. Even two -32768 fields are then exact.
    var correction = llvm_intrinsic[
        "llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8], has_side_effect=False
    ](bias, minima.interleave(minima).cast[DType.int16]())
    return (total, correction)


@always_inline
def intent_dot_q4_q8_vnni[sw: Int, sx: Int](
    w: Pointer[Int8, MutUntrackedOrigin], x: Pointer[Int8, MutUntrackedOrigin]
) -> Float32:
    comptime assert sw == 1 and sx == 1
    comptime DotLanes = SIMD[DType.int32, 16]
    var (factors, minima) = _record_factors(w)
    var bias = bitcast[DType.int16, 16](x.unsafe_offset(260).unsafe_load[width=32]())
    var total = DotLanes(0)
    var scale = bitcast[DType.float32, 1](x.unsafe_load[width=4]())
    var correction = bias.cast[DType.int32]() * minima.interleave(minima).cast[DType.int32]()
    comptime for pair in range(4):
        var code = bitcast[DType.uint8, 32](w.unsafe_offset(16 + 32 * pair).unsafe_load[width=32]())
        var unsigned = (code & SIMD[DType.uint8, 32](15)).join(code >> 4)
        var signed = x.unsafe_offset(4 + 64 * pair).unsafe_load[width=64]()
        var partial = llvm_intrinsic[
            "llvm.x86.avx512.vpdpbusd.512", DotLanes, has_side_effect=False
        ](DotLanes(0), unsigned, signed)
        var low = SIMD[DType.int32, 8](Int32(factors[2 * pair]))
        var high = SIMD[DType.int32, 8](Int32(factors[2 * pair + 1]))
        total = llvm_intrinsic[
            "llvm.x86.avx512.vpdpwssd.512", DotLanes, has_side_effect=False
        ](total, bitcast[DType.int16, 32](partial), bitcast[DType.int16, 32](low.join(high)))
    return scale * (_record_half[sw](w, 0) * Float32(total.reduce_add()) -
                    _record_half[sw](w, 2) * Float32(correction.reduce_add()))


@always_inline
def intent_dot_q4_q8_pairs[sw: Int, sx: Int](
    w: Pointer[Int8, MutUntrackedOrigin], x: Pointer[Int8, MutUntrackedOrigin]
) -> Float32:
    comptime assert sw == 1 and sx == 1
    var (total, correction) = _record_pair_terms(w, x)
    var scale = bitcast[DType.float32, 1](x.unsafe_load[width=4]())
    var sums = (total.slice[8, offset=0]() + total.slice[8, offset=8]()).join(correction)
    # Fold two independent integer sums inside the same vector.
    var four = (sums + sums.shuffle[
        4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11
    ]()).shuffle[0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15]().slice[8]()
    var two = (four + four.shuffle[2, 3, 0, 1, 6, 7, 4, 5]()).shuffle[
        0, 1, 4, 5, 2, 3, 6, 7
    ]().slice[4]()
    var result = (two + two.shuffle[1, 0, 3, 2]()).shuffle[0, 2, 1, 3]().slice[2]()
    var weights = bitcast[DType.float16, 2](w.unsafe_load[width=4]()).cast[DType.float32]()
    var values = result.cast[DType.float32]() * weights
    return scale * (values[0] - values[1])


@always_inline
def _fold_record_groups[half: Int](
    a: SIMD[DType.int32, 16], b: SIMD[DType.int32, 16]
) -> SIMD[DType.int32, 16]:
    # Sum the two halves of every independent group in a followed by b.
    var src = a.join(b)
    comptime assert half == 8 or half == 4 or half == 2
    comptime if half == 8:
        return (a.slice[8]().join(b.slice[8]())
                + a.slice[8, offset=8]().join(b.slice[8, offset=8]()))
    elif half == 4:
        var parts = src.shuffle[
            0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27,
            4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31
        ]()
        return parts.slice[16]() + parts.slice[16, offset=16]()
    else:
        var parts = src.shuffle[
            0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29,
            2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31
        ]()
        return parts.slice[16]() + parts.slice[16, offset=16]()


@always_inline
def _record_scales(w: Pointer[Int8, MutUntrackedOrigin]) -> SIMD[DType.float32, 2]:
    return bitcast[DType.float16, 2](w.unsafe_load[width=4]()).cast[DType.float32]()


@always_inline
def intent_dot_q4_q8_quad(
    w0: Pointer[Int8, MutUntrackedOrigin], w1: Pointer[Int8, MutUntrackedOrigin],
    w2: Pointer[Int8, MutUntrackedOrigin], w3: Pointer[Int8, MutUntrackedOrigin],
    x: Pointer[Int8, MutUntrackedOrigin]
) -> SIMD[DType.float32, 4]:
    # The caller supplies four distinct output lanes with a single activation.
    # Keep four products and four corrections in their own groups throughout.
    var (a0, b0) = _record_pair_terms(w0, x)
    var (a1, b1) = _record_pair_terms(w1, x)
    var (a2, b2) = _record_pair_terms(w2, x)
    var (a3, b3) = _record_pair_terms(w3, x)
    var left = _fold_record_groups[8](a0, a1)
    var right = _fold_record_groups[8](a2, a3)
    var products = _fold_record_groups[4](left, right)
    var bias = _fold_record_groups[4](b0.join(b1), b2.join(b3))
    var sums = _fold_record_groups[2](products, bias)
    var pairs = sums + sums.shuffle[1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14]()
    var totals = pairs.shuffle[
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15
    ]().slice[8]().cast[DType.float32]()
    var s01 = _record_scales(w0).join(_record_scales(w1))
    var s23 = _record_scales(w2).join(_record_scales(w3))
    var terms = totals * s01.join(s23).shuffle[0, 2, 4, 6, 1, 3, 5, 7]()
    var scale = bitcast[DType.float32, 1](x.unsafe_load[width=4]())
    return SIMD[DType.float32, 4](scale) * (terms.slice[4]() - terms.slice[4, offset=4]())
