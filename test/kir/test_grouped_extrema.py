"""The group origin is shared by the reduction and its dependent map."""

import json
import re
from dataclasses import replace

import intentdsl as I
import pytest

from examples.quantization.ops import groupwise_e4m3
from rvv_support import require_backend
from test_segmented_programs import specialize


@I.kernel
def subtract_peak(
    x: I.In[I.f16, ("M", "N")],
    out: I.Out[I.f32, ("M", "N")],
    peaks: I.InOut[I.f32, ("M", "G")],
):
    I.require(peaks.dim(1) == I.ceildiv(x.dim(1), 64))
    for i in I.parallel(x.dim(0)):
        for group in I.parallel(peaks.dim(1)):
            j = group * 64 + I.indices(I.domain(0, 64))
            active = j < x.dim(1)
            y = I.cast(I.gather(x, (i, j), active, I.cast(0., I.f16)), I.f32)
            maximum = I.max(I.abs(y), axis=0)
            I.scatter_unique(out, (i, j), y - maximum, valid=active)
            peaks[i, group] = maximum


@I.kernel
def encode_and_measure(
    x: I.In[I.f16, ("M", "N")],
    out: I.Out[I.f8e4m3fn, ("M", "N")],
    peaks: I.InOut[I.f32, ("M", "G")],
):
    I.require(peaks.dim(1) == I.ceildiv(x.dim(1), 128))
    for i in I.parallel(x.dim(0)):
        for group in I.parallel(peaks.dim(1)):
            j = group * 128 + I.indices(I.domain(0, 128))
            active = j < x.dim(1)
            values = I.cast(I.gather(x, (i, j), active, I.cast(0., I.f16)), I.f32)
            peaks[i, group] = I.max(I.abs(values), axis=0)
            I.scatter_unique(out, (i, j), I.cast(values, I.f8e4m3fn), valid=active)


def clamped(limit=448):
    source = encode_and_measure.source.replace(
        b"I.cast(values, I.f8e4m3fn)",
        f"I.cast(I.minimum(I.maximum(values, -{limit}.0), {limit}.0), I.f8e4m3fn)".encode(),
    )
    assert source != encode_and_measure.source
    return replace(encode_and_measure, source=source)


def peak_ratio(divisor):
    source = subtract_peak.source.replace(
        b"peaks[i, group] = maximum", f"peaks[i, group] = maximum / {divisor}.0".encode(),
    )
    assert source != subtract_peak.source
    return replace(subtract_peak, source=source)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("divisor,widen", [(448, True), (7, True), (98, False), (16, False)])
def test_constant_division_requires_an_exact_rounding_proof(target, divisor, widen):
    cc, ir = specialize(target, peak_ratio(divisor), [(17, 257), (17, 257), (17, 5)])
    cfg = {"exits": {target: {"options": {"exact_constant_division": True}}}}
    with cc.derive(cfg) as compiler:
        src = json.loads(compiler.compile_runtime(ir, exit=target)[0])["source"]
        strict = ir.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        ordered = json.loads(compiler.compile_runtime(strict, exit=target)[0])["source"]
    divide = "tl.div_rn(" if target == "triton" else "ct.truediv("
    assert ("float64" in src) == widen
    # 147 * 2^-149 divided by 98 is exactly 1.5 subnormal units.
    # Rounded multiplication by the f64 reciprocal incorrectly gives one.
    assert (divide in src) == (divisor == 98)
    assert divide in ordered and "float64" not in ordered


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_wide_division_on_all_bfloat16_scales(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    x = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16)
    groups = x.repeat_interleave(128).reshape(2048, 4096).cuda()

    def run(enabled):
        cfg = {"exits": {target: {"options": {"exact_constant_division": enabled}}}}
        scales = torch.empty((2048, 32), device=groups.device)
        return I.jit(groupwise_e4m3, backend=target, configuration=cfg)(groups, scales, 0.)

    expected, old = run(False)
    actual, new = run(True)
    assert torch.equal(old.view(torch.int32), new.view(torch.int32))
    assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))
    finite = x.isfinite()
    ref = (x.float().abs().double() / 448.).float()
    assert torch.equal(new.flatten().cpu()[finite].view(torch.int32), ref[finite].view(torch.int32))


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("limit", [448, 512])
def test_native_sign_requires_the_full_output_range_proof(target, limit):
    shapes = [(128, 4096), (128, 4096), (128, 32)]
    cc, ir = specialize(target, clamped(limit), shapes)
    source = json.loads(cc.compile_runtime(ir, exit=target)[0])["source"]
    assert ("1139277824" not in source) == (limit == 448)
    assert "float8" in source
    with cc.derive({"exits": {target: {"options": {"bounded_e4m3": False}}}}) as c:
        control = json.loads(c.compile_runtime(ir, exit=target)[0])["source"]
        assert "1139277824" in control


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_clamped_half_encodings_on_device(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    raw = torch.arange(65536, dtype=torch.int32).short().view(torch.float16)
    values = raw.reshape(16, 4096).cuda()
    peaks = torch.empty((16, 32), device=values.device)
    kernel = clamped()
    expected, _ = I.jit(kernel, backend=target, configuration={"nodes": {"block": {
        "optimizations": {"levels/execution/block::native-e4m3-encoding": False}}}})(values, peaks)
    for enabled in (False, True):
        cfg = {"exits": {target: {"options": {"bounded_e4m3": enabled}}}}
        actual, _ = I.jit(kernel, backend=target, configuration=cfg)(values, peaks)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel,shapes", [
    (groupwise_e4m3, [(17, 257), (17, 257), (17, 3), None]),
    (subtract_peak, [(17, 257), (17, 257), (17, 5)]),
])
def test_grouped_extrema_lowering(target, kernel, shapes):
    cc, ir = specialize(target, kernel, shapes)
    load, reduce = ("tl.load(", "tl.max(") if target == "triton" else ("ct.gather(", "ct.max(")
    # Both the quantizer and a plain half-precision centering map reuse
    # the tile across the reduction, even at a partial group and owner tail.
    source = json.loads(cc.compile_runtime(ir, exit=target)[0])["source"]
    assert source.count(load) == source.count(reduce) == 1
    assert "for " not in source
    strict = ir.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
    ordered = json.loads(cc.compile_runtime(strict, exit=target)[0])["source"]
    assert ordered.count("for ") == 2 and reduce not in ordered


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel,width", [(groupwise_e4m3, 128), (subtract_peak, 64)])
def test_complete_groups_prove_the_member_guard_independently_of_the_owner_tail(target, kernel, width):
    def compile_source(cols):
        shapes = [(17, cols), (17, cols), (17, 3)]
        if kernel is groupwise_e4m3:
            shapes.append(None)
        cc, ir = specialize(target, kernel, shapes)
        return json.loads(cc.compile_runtime(ir, exit=target)[0])["source"]

    # The final owner tile still needs its own mask with 51 groups. Only
    # the complete member domain permits removing the gather's fill value.
    full = compile_source(3 * width)
    partial = compile_source(3 * width - 1)
    for source in (full, partial):
        assert "for " not in source and ".max(" in source
    assert full.count(".where(") + 1 == partial.count(".where(")


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_complete_groups_use_contiguous_transfers(target):
    shapes = [(128, 4096), (128, 4096), (128, 32), None]
    cc, ir = specialize(target, groupwise_e4m3, shapes)
    artifact = json.loads(cc.compile_runtime(ir, exit=target)[0])
    source = artifact["source"]
    if target == "cutile":
        assert "ct.load(" in source and "ct.PaddingMode.UNDETERMINED" in source
        assert "ct.float8_e4m3fn" in source
        assert "static_shape_dims=(0,1,)" in source and "static_stride_dims=(0,1,)" in source
        assert "check_bounds=False" in source
    else:
        assert "tl.float8e4nv" in source and "mask=" not in source
        assert {row["native"]["num_warps"] for row in artifact["rows"]} == {2, 4, 8}
    control = {"levels/execution/block::native-e4m3-encoding": False}
    with cc.derive({"nodes": {"block": {"optimizations": control}}}) as software:
        fallback = json.loads(software.compile_runtime(ir, exit=target)[0])["source"]
        assert "float8" not in fallback and "524287" in fallback


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("extent,limit,wide", [(4096, 1024, True), (4095, 1024, False), (4096, 256, False)])
def test_group_workers_require_complete_strips_and_thread_capacity(target, extent, limit, wide):
    shapes = [(128, extent), (128, extent), (128, 32), None]
    cc, ir = specialize(target, groupwise_e4m3, shapes)
    opts = {"wide_group_workers": True, "max_threads": limit}
    with cc.derive({"exits": {target: {"options": opts}}}) as selected:
        rows = json.loads(selected.compile_runtime(ir, exit=target)[0])["rows"]
    attr, count = ("num_warps", 16) if target == "triton" else ("num_worker_warps", 8)
    assert any(r["native"].get(attr) == count for r in rows) == wide
    assert any(r["native"].get(attr) != count for r in rows)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_grouped_extrema_requires_injective_destination(target):
    cc, ir = specialize(target, subtract_peak, [(17, 257), (17, 257), (17, 5)])
    args = [
        dict(shape=[17, 257], strides=[257, 1], alias_group=0),
        dict(shape=[17, 257], strides=[257, 0], alias_group=1),
        dict(shape=[17, 5], strides=[5, 1], alias_group=2),
    ]
    with cc.derive({"exits": {target: {"options": {"arguments": args}}}}) as aliased:
        source = json.loads(aliased.compile_runtime(ir, exit=target)[0])["source"]
        assert source.count("for ") == 2


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("rows, cols", [(17, 257), (17, 384), (128, 4096), (128, 6144)])
def test_grouped_extrema_on_device(target, rows, cols):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    rng = torch.Generator().manual_seed(3829)
    x = torch.randn((rows, cols), generator=rng, dtype=torch.bfloat16).cuda()
    x[0].zero_()
    scale = torch.empty((rows, (cols + 127) // 128), device="cuda")
    result, scales_out = I.jit(groupwise_e4m3, backend=target)(x, scale, 1.e-12)
    assert scales_out.data_ptr() == scale.data_ptr()
    maxima = torch.stack([g.float().abs().amax(1) for g in x.split(128, 1)], 1).clamp_min(1.e-12)
    # Scalar division by a Python float in CUDA eager mode can multiply
    # by the rounded reciprocal. Use an independent correctly rounded reference.
    reference = (maxima.double() / 448.).float()
    torch.testing.assert_close(scale, reference, rtol=0, atol=0)
    expected = (x.double() / reference.repeat_interleave(128, 1)[:, :cols].double()).float().clamp(-448., 448.)
    torch.testing.assert_close(result.float(), expected.to(torch.float8_e4m3fn).float(), rtol=0, atol=0)
    a = x.half()
    a[1, 3] = float("nan")
    a[2, 67] = -float("inf")
    a[3, -1] = -0.
    diff, peaks = I.jit(subtract_peak, backend=target)(a, torch.empty((rows, (cols + 63) // 64), device="cuda"))
    ref = torch.stack([g.float().abs().amax(1) for g in a.split(64, 1)], 1)
    torch.testing.assert_close(peaks, ref, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(diff, a.float() - ref.repeat_interleave(64, 1)[:, :cols],
                               rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_all_half_encodings_on_device(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    raw = torch.arange(65536, dtype=torch.int32)
    values = raw.short().view(torch.float16).reshape(16, 4096).cuda()
    shape = (16, 32)
    args = values, torch.empty(shape, device="cuda")
    options = {"levels/execution/block::native-e4m3-encoding": False}
    control = {"nodes": {"block": {"optimizations": options}}}
    expected, _ = I.jit(encode_and_measure, backend=target, configuration=control)(*args)
    actual, _ = I.jit(encode_and_measure, backend=target)(*args)
    # Includes both signed zeros, every halfway case, 464, infinities
    # and all signed NaN encodings. Compare the complete bytes.
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    # Do not use a saturating conversion as the overflow oracle for an
    # unsaturated cast. Find the nearest adjacent representable numbers.
    magnitudes = raw.short().view(torch.float16).float().abs()
    grid = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    middle = (grid[:-1] + grid[1:]) * .5
    low = torch.searchsorted(middle, magnitudes)
    round_up = (low < 126) & (magnitudes == middle[low.clamp_max(125)]) & (low % 2 == 1)
    code = torch.where(magnitudes > 464., 127, low + round_up.int())
    signed = ((raw >> 8) & 128) | code
    finite = magnitudes.isfinite()
    assert torch.equal(actual.view(torch.uint8).cpu().flatten()[finite], signed.byte()[finite])


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("cols", [2048, 4095, 4096, 6144, 8192])
def test_unchecked_scatter_needs_the_bound_output_and_final_coordinates(bits, cols):
    shapes = [(128, cols), (128, cols), (128, (cols + 127) // 128), None]
    cc, ir = specialize("cutile", groupwise_e4m3, shapes)
    with cc.derive({"exits": {"cutile": {"options": {"index_bits": bits}}}}) as compiler:
        stage = compiler.compile(ir, exit="cutile", through="cutile@callable", text=True)
        writes = [s for s in stage.splitlines() if b'"ct_src.tile_write"' in s]
        assert len(writes) == 2
        assert (b"ct_src.in_bounds" in writes[0]) == (cols % 2048 == 0)
        assert b"ct_src.in_bounds" not in writes[1]
        code = json.loads(compiler.compile(stage, after="cutile@callable", exit="cutile"))["source"]
        assert code.count("check_bounds=False") == int(cols % 2048 == 0)

        def reject(bad):
            assert stage != bad
            with pytest.raises(ValueError, match="scatter transfer bounds"):
                compiler.compile(bad, exit="cutile", after="cutile@callable")

        # A separate result of the very same program has no strip proof.
        reject(stage.replace(writes[1], writes[1].replace(b") : (", b") {ct_src.in_bounds} : (")))
        if cols >= 4096:
            # Keep the original marker but change the step between adjacent
            # strips and the scalar row decomposition independently.
            reject(re.sub(rb"(arith.muli %\w+, )%c2048_i64", rb"\g<1>%c16_i64", stage))
            if cols == 6144:
                reject(stage.replace(b"arith.constant 715827883 : i64", b"arith.constant 715827884 : i64"))
            else:
                reject(re.sub(rb"(arith.shrui %\w+, )%c[12]_i64 : i64", rb"\g<1>%c16_i64 : i64", stage))


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_wide_quotient_is_local_to_the_clamped_encoding(target):
    shapes = [(17, 257), (17, 257), (17, 3), None]
    cc, src = specialize(target, groupwise_e4m3, shapes)

    def generate(ir, **options):
        with cc.derive({"exits": {target: {"options": options}}}) as driver:
            return json.loads(driver.compile_runtime(ir, exit=target)[0])["source"]

    wide = generate(src, sm=90)
    if target == "triton":
        assert wide.count("libdevice.div_rn(") == 1
        assert wide.count("tl.div_rn(") == 1
    else:
        assert "ct.float64" in wide and wide.count("ct.truediv(") == 2
    marker = "libdevice.div_rn(" if target == "triton" else "ct.float64"
    assert marker not in generate(src, sm=120)
    assert marker not in generate(src, sm=90, wide_quotient_encoding=False)
    assert marker not in generate(src, sm=90, bounded_e4m3=False)
    strict = src.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
    assert marker not in generate(strict, sm=90)
    lane = replace(groupwise_e4m3, source=groupwise_e4m3.source.replace(
        b"values / scale", b"values / (scale + values)"))
    assert lane.source != groupwise_e4m3.source
    _, variable = specialize(target, lane, shapes)
    assert marker not in generate(variable, sm=90)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("cols", [257, 4096])
def test_broadcast_division_preserves_clamped_bytes_and_fp32_scales(target, cols):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(target)
    codes = torch.arange(65536, dtype=torch.int32).short()
    raw = codes.view(torch.bfloat16)
    count = 65536 // cols + 1
    x = raw.repeat(2)[:count * cols].reshape(count, cols)
    # Isolated +/-0, infinities, NaN payloads, subnormal groups and an
    # extreme scale with a member that underflows even in binary32.
    edge = torch.zeros((9, cols), dtype=torch.bfloat16)
    edge[1] = -0.
    edge[2, 1], edge[3, -1] = torch.inf, -torch.inf
    edge[4, 0], edge[5, 0] = raw[0x7f81], raw[0xffc1]
    edge[6], edge[7] = raw[1], raw[0x8001]
    edge[8, 0], edge[8, 1], edge[8, 2] = raw[0x7f7f], raw[1], raw[0x8001]
    x = torch.cat((edge, x), dim=0).cuda()

    def evaluate(enabled, floor):
        cfg = {"exits": {target: {"options": {"wide_quotient_encoding": enabled}}}}
        kernel = I.jit(groupwise_e4m3, backend=target, configuration=cfg)
        scale = torch.empty((len(x), (cols + 127) // 128), device=x.device)
        return kernel(x, scale, floor)

    for floor in (0., 1.e-12):
        base, exact = evaluate(False, floor)
        actual, result = evaluate(True, floor)
        assert torch.equal(base.view(torch.uint8), actual.view(torch.uint8))
        assert torch.equal(exact.view(torch.int32), result.view(torch.int32))
