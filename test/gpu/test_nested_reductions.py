"""Reuse complete member panels across independent two-axis reductions."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples import group_input_gradient, group_affine_gradient, group_gradient_partials


@I.kernel
def row_products(x: I.In[I.f16, ("B", "M", "N")], y: I.In[I.f16, ("B", "M", "N")],
                 value: I.Out[I.f32, ("B",)], cross: I.Out[I.f32, ("B",)]):
    for b in I.parallel(x.dim(0)):
        a = I.cast(x[b, :, :], I.f32)
        p = I.cast(y[b, :, :], I.f32)
        value[b] = I.sum(I.sum(a, axis=1), axis=0)
        cross[b] = I.sum(I.sum(a * p, axis=1), axis=0)


@I.kernel
def sum_and_rows(x: I.In[I.f16, ("B", "M", "N")], total: I.Out[I.f32, ("B",)],
                 rows: I.Out[I.f32, ("B", "M")]):
    for b in I.parallel(x.dim(0)):
        data = I.cast(x[b, :, :], I.f32)
        total[b] = I.sum(I.sum(data, axis=1), axis=0)
        rows[b, :] = I.sum(data * data, axis=1)


@I.kernel
def ordered_products(x: I.In[I.f16, ("B", "M", "N")], y: I.In[I.f16, ("B", "M", "N")],
                     value: I.Out[I.f32, ("B",)], cross: I.Out[I.f32, ("B",)]):
    for b in I.parallel(x.dim(0)):
        total = I.f32(0)
        for i in I.ordered(x.dim(1)):
            total = total + I.sum(I.cast(x[b, i, :], I.f32), axis=0)
        value[b] = total
        p = I.cast(y[b, :, :], I.f32)
        cross[b] = I.sum(I.sum(p, axis=1), axis=0)


@I.kernel
def channel_moments(x: I.In[I.f16, ("R", "C", "N")],
                    a: I.Out[I.f32, ("C",)], b: I.Out[I.f32, ("C",)]):
    for c in I.parallel(x.dim(1)):
        y = I.cast(x[:, c, :], I.f32)
        a[c] = I.sum(I.sum(y, axis=1), axis=0)
        b[c] = I.sum(I.sum(y * y, axis=1), axis=0)


def lower(target, kernel, *, rows=32, width=1024, alias=False, strict=False, enable=True,
          cache=None):
    x = (32, 256, width)
    channel = (256,)
    stats = (32, 32)
    if kernel is group_input_gradient:
        shapes = [x, x, channel, stats, stats, x, None]
    elif kernel is group_gradient_partials:
        shapes = [x, x, channel, stats, stats, x, (32, 256), (32, 256), None]
    elif kernel is sum_and_rows:
        shapes = [(256, rows, width), (256,), (256, rows)]
    elif kernel is group_affine_gradient:
        shapes = [x, x, stats, stats, channel, channel]
    elif kernel is channel_moments:
        shapes = [(rows, 256, width), channel, channel]
    else:
        shapes = [(256, rows, width)] * 2 + [(256,)] * 2
    cc, ir = specialize(target, kernel, shapes)
    cfg = profile(target)
    opts = cfg["exits"][target]["options"]
    if cache is not None:
        opts["l2_cache_bytes"] = cache
    if strict:
        opts["fpmath_mode"] = "strict"
    if alias:
        args = cc.configuration["exits"][target]["options"]["arguments"]
        args[-1]["alias_group"] = args[0]["alias_group"]
        opts["arguments"] = args
    cfg["nodes"] = {"block": {
        "optimizations": {"levels/execution/block::group-reduction-panels": enable},
        "decisions": {"levels/execution/block::ordered-owners": {"candidate": "owners-1"}},
    }}
    with cc.derive(cfg) as c:
        ir_text = c.compile(ir, exit=target, through=target + "@callable", text=True)
        native = json.loads(c.compile_runtime(ir, exit=target)[0])
    return ir_text, native


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel", [group_input_gradient, group_affine_gradient, row_products])
def test_two_axes_share_one_panel_before_their_independent_reductions(target, kernel):
    program, package = lower(target, kernel)
    # Two simultaneous FP32 carries consume two additional words per
    # member. The input-gradient map and contiguous sweeps have no carry.
    panel = 4 if kernel is group_affine_gradient else 8
    assert f"block.reduction_panel = array<i64: {panel}, 1024>".encode() in program
    source = package["source"]
    assert source.count(".sum(") == 4
    assert source.count(" in range(") == int(kernel is not group_input_gradient)
    if target == "cutile":
        assert source.count("ct.load(") == 2
        assert all("allow_tma=False" in line for line in source.splitlines()
                   if "ct.load(" in line)
        assert b'allow_tma = true' not in program
        assert "static_stride_dims=" in source
        if kernel is group_input_gradient:
            assert source.count("ct.store(") == 1 and "ct.scatter(" not in source
    else:
        for view in (0, 1):
            assert source.count(f"tl.load(v{view}+") == 1
    control, baseline = lower(target, kernel, enable=False)
    assert b"block.reduction_panel" not in control
    assert package["grid"] == baseline["grid"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel", [channel_moments, group_affine_gradient])
def test_interleaved_sweeps_publish_only_after_the_final_panel(target, kernel):
    for cache in [0, 16 << 20, 96 << 20]:
        ir, pkg = lower(target, kernel, cache=cache)
        source = pkg["source"]
        assert " in range(0,32,4)" in source
        assert source.index(".sum(") > source.rindex("_carry_")
        assert (b"arith.constant 28 : i64" in ir) == (cache == 16 << 20)
        if target == "triton":
            assert source.count("eviction_policy='evict_first'") == (
                1 if kernel is channel_moments else 2)
        else:
            assert ".gather(v0," not in source


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("axis", ["inner", "outer"])
def test_interleaving_requires_permutation_on_each_axis(target, axis):
    x, stats = (32, 256, 1024), (32, 32)
    cc, root = specialize(target, group_affine_gradient, [x, x, stats, stats, (256,), (256,)])
    with cc:
        source = cc.compile(root, exit=target, through="block@normalized", text=True).decode()
        marker = "{kir.permutable_reduction, kir.reassociate}"
        assert source.count(marker) == 4
        # The terminators appear inside out. Revoke one permission on a
        # single sweep, leaving scalar fastmath and the other sum intact.
        i = source.index(marker)
        if axis == "outer":
            i = source.index(marker, i + len(marker))
        replay = source[:i] + "{kir.reassociate}" + source[i + len(marker):]
        program = cc.compile(replay, exit=target, after="block@normalized",
                             through=target + "@callable", text=True)
        assert b"block.reduction_panel" not in program


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_disjoint_interleaved_moments_on_device(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(698)
    data = torch.randint(-3, 4, (32, 193, 512), generator=rng).half().cuda()
    # Both sums remain exactly representable in binary32. Adjacent
    # channels have different totals even when their rows are interleaved.
    a, b = I.jit(channel_moments, backend=target)(data)
    torch.testing.assert_close(a, data.float().sum((0, 2)), rtol=0, atol=0)
    torch.testing.assert_close(b, data.float().square().sum((0, 2)), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("kernel,inputs,outputs,trees", [
    (group_gradient_partials, 2, 3, 6), (sum_and_rows, 1, 2, 3)])
def test_full_and_per_row_publications_share_their_reads(target, kernel, inputs, outputs, trees):
    program, package = lower(target, kernel, rows=8)
    assert b"block.reduction_panel = array<i64: 8, 1024>" in program
    source = package["source"]
    assert source.count(".sum(") == trees
    # The per-block scalar has no panel dimension. The per-row result
    # always uses a rectangular store on the array exit.
    scalar = int(target == "cutile" and kernel is sum_and_rows)
    assert source.count(".store(") == outputs - scalar
    assert source.count(".scatter(") == scalar
    if scalar:
        assert "ct.scatter(v1," in source and "ct.store(v2," in source
    for i in range(inputs):
        assert source.count(f".load(v{i}") == 1
    assert source.rindex(".load(") < source.index(".store(")


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("mode", [dict(rows=32), dict(rows=7), dict(alias=True), dict(strict=True)])
def test_partial_publications_need_complete_disjoint_residency(target, mode):
    program, _ = lower(target, sum_and_rows, **({"rows": 8} | mode))
    assert b"block.reduction_panel" not in program


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_row_publication_stores_every_lane_once_on_device(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(659)
    x = torch.randint(-3, 4, (256, 8, 1024), generator=rng).to("cuda", torch.float16) / 8
    total = torch.full((256,), float("nan"), device="cuda")
    rows = torch.full((256, 8), float("nan"), device="cuda")
    cfg = {"nodes": {"block": {"decisions": {
        "levels/execution/block::ordered-owners": {"candidate": "owners-1"}
    }}}}
    I.jit(sum_and_rows, backend=target, configuration=cfg)(x, outputs=(total, rows))
    torch.testing.assert_close(total, x.float().sum((1, 2)), rtol=0, atol=0)
    torch.testing.assert_close(rows, x.float().square().sum(2), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("mode", [dict(width=1023), dict(rows=31), dict(alias=True), dict(strict=True)])
def test_incomplete_or_incompatible_sweeps_keep_the_original_order(target, mode):
    program, _ = lower(target, row_products, **mode)
    assert b"block.reduction_panel" not in program


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_an_ordered_outer_accumulator_is_not_a_group_reduction(target):
    program, _ = lower(target, ordered_products)
    assert b"block.reduction_panel" not in program


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_distinct_outputs_and_multiple_panels_match_exact_dyadic_sums(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(671)
    x, y = (torch.randint(-3, 4, (256, 32, 1024), generator=rng).to("cuda", torch.float16) / 8
            for _ in range(2))
    value, cross = (torch.empty((256,), device="cuda") for _ in range(2))
    cfg = {"nodes": {"block": {"decisions": {
        "levels/execution/block::ordered-owners": {"candidate": "owners-1"}
    }}}}
    call = I.jit(row_products, backend=target, configuration=cfg).prepare(x, y, outputs=(value, cross))
    call.execute()
    torch.testing.assert_close(value, x.float().sum((1, 2)), rtol=0, atol=0)
    torch.testing.assert_close(cross, (x.float() * y.float()).sum((1, 2)), rtol=0, atol=0)
