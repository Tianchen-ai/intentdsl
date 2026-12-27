"""Contractions with independent row reductions over the same K partition."""

import json

import intentdsl as I
import pytest
from examples.linalg.mixing import projection_moments
from test_segmented_programs import specialize


@I.kernel
def centered_images(
    x: I.In[I.f16, ("T", "K")],
    weight: I.In[I.f16, ("K", "C")],
    products: I.Out[I.f32, ("P", "T", "C")],
    first: I.Out[I.f32, ("P", "T")],
    third: I.Out[I.f32, ("P", "T")],
):
    pitch = I.ceildiv(x.dim(1), products.dim(0))
    for p in I.parallel(products.dim(0)):
        lo = p * pitch
        hi = I.minimum(lo + pitch, x.dim(1))
        part = x[:, lo:hi]
        centered = I.cast(part, I.f32) - I.f32(0.5)
        first[p, :] = I.sum(centered, axis=1)
        products[p, :, :] = I.matmul(part, weight[lo:hi, :], acc=I.f32)
        third[p, :] = I.sum(centered * centered * centered, axis=1)


def shapes(fn, rows=2048, depth=16384, cols=24, parts=16):
    images = 2 if fn is centered_images else 1
    return [(rows, depth), (depth, cols), (parts, rows, cols)] + [(parts, rows)] * images


def config(enabled):
    return {"nodes": {"block": {"optimizations": {
        "levels/execution/block::partition-products": enabled,
    }}}}


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("fn", [projection_moments, centered_images])
def test_shared_input_and_multiple_projections(target, sm, fn):
    cc, ir = specialize(target, fn, shapes(fn))
    opts = {"sm": sm, "calibration": f"sm{sm}", "allow_tma": True}
    with cc.derive({"exits": {target: {"options": opts}}}) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
        package = json.loads(c.compile_runtime(ir, exit=target)[0])
    assert b"block.partition_product" in stage
    assert stage.count(b"scf.for ") == 1 and stage.count(b'"block.tile_dot"') == 1
    src = package["source"]
    assert package["grid"][0] >= 512 and src.count(".sum(") == len(shapes(fn)) - 3
    # Both reads are shared across all side outputs; the narrow C fringe
    # is masked independently from the full [part,row] publications.
    assert src.count(".load(") == 2
    assert src.count(".mma(" if target == "cutile" else ".dot(") == 1


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", [
    "switch", "tail", "unaligned", "overlap", "alias", "strict", "allocation",
    "nonzero_init", "arithmetic", "missing_alias", "partial_interval",
])
def test_product_and_statistics_require_a_complete_shared_interval(target, reason):
    dims = shapes(projection_moments, depth=16385 if reason == "tail" else 16384,
                  rows=33 if reason == "unaligned" else 2048)
    cc, ir = specialize(target, projection_moments, dims)
    opts = {}
    if reason in ("overlap", "alias", "missing_alias"):
        args = cc.configuration["exits"][target]["options"]["arguments"]
        if reason == "overlap":
            args[-1]["strides"][0] = 1
        elif reason == "alias":
            args[-1]["alias_group"] = args[0]["alias_group"]
        else:
            args[-1]["alias_group"] = -1
        opts["arguments"] = args
    elif reason == "strict":
        ir = ir.replace(b"kir.structured,", b"kir.structured, kir.strict_numerics,")
    elif reason == "allocation":
        opts["dynamic_shared_per_block"] = 256
    elif reason == "nonzero_init":
        changed = ir.replace(b"value = 0.0 : f32", b"value = 1.0 : f32")
        assert changed != ir
        ir = changed
    elif reason == "arithmetic":
        ir = ir.replace(b"acc = f32}", b"acc = f32, fastmath = #arith.fastmath<none>}")
    elif reason == "partial_interval":
        ir = ir.replace(b'opcode = "ceildiv"', b'opcode = "floordiv"')
    cfg = config(reason != "switch")
    cfg["exits"] = {target: {"options": opts}}
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
    assert b"block.partition_product" not in stage and b"kir.tensor_contract" in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("fn,dtype", [(projection_moments, "bfloat16"), (centered_images, "float16")])
def test_shared_panel_publications_on_device(target, fn, dtype):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    m, k, n, groups = 96, 384, 24, 3
    seed = torch.Generator().manual_seed(8021)

    def draw(*shape):
        return (torch.randint(-4, 5, shape, generator=seed) / 4).to("cuda", getattr(torch, dtype))

    x = draw(m, k)
    w = draw(k, n)
    output = [torch.full(s, torch.nan, device="cuda") for s in shapes(fn, m, k, n, groups)[2:]]
    I.jit(fn, backend=target)(x, w, *output)
    left = x.float().view(m, groups, -1).transpose(0, 1)
    right = w.float().view(groups, -1, n)
    expected = [left @ right]
    if fn is centered_images:
        expected += [(left - 0.5).sum(-1), ((left - 0.5)**3).sum(-1)]
    else:
        expected.append((left**2).sum(-1))
    for actual, oracle in zip(output, expected, strict=True):
        torch.testing.assert_close(actual, oracle, rtol=0, atol=0)
