"""A panel of independent inner products, a pointwise graph and a reduction."""

import json

import pytest

import intentdsl as I
from examples.quantization.ops import fp8_mqa_logits
from test_segmented_programs import specialize


@I.kernel
def capped_scores(
    coeff: I.In[I.f32, ("Q", "H")],
    x: I.In[I.f16, ("Q", "H", "D")],
    y: I.In[I.f16, ("K", "D")],
    offset: I.In[I.f32, ("K",)],
    out: I.Out[I.f32, ("Q", "K")],
):
    for i in I.parallel(x.dim(0)):
        for j in I.parallel(y.dim(0)):
            product = I.contract(x[i, :, :], y[j, :], axes=((1,), (0,)), acc=I.f32)
            scores = I.minimum(product + coeff[i, :], 1.0)
            out[i, j] = I.sum(scores, axis=0) - offset[j]


def shapes(q=5, h=32, d=128, k=257):
    return [(q, h, d), (k, d), (k,), (q, h), (q,), (q,), (q, k)]


def configuration(active=True):
    return {"nodes": {"block": {"optimizations": {
        "levels/execution/block::reduced-products": active,
    }}}}


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("kernel", [fp8_mqa_logits, capped_scores])
def test_projection_exposes_one_typed_matrix_product(target, sm, kernel):
    dims = shapes()
    if kernel is capped_scores:
        dims = [dims[j] for j in (3, 0, 1, 2, 6)]
    cc, ir = specialize(target, kernel, dims)
    cfg = configuration()
    cfg["exits"] = {target: {"options": {"sm": sm, "calibration": f"sm{sm}"}}}
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
        artifact = json.loads(c.compile_runtime(ir, exit=target)[0])
    assert b"block.reduced_product" in stage
    assert stage.count(b'"block.tile_dot"') == stage.count(b'"block.tile_reduce"') == 1
    assert b"scf.for" not in stage and b"arith.shrui" not in stage
    width = artifact["rows"][0]["rows"]
    assert artifact["grid"] == [5 * (-(-257 // width)), 1, 1]
    src = artifact["source"]
    assert ("tl.dot(" if target == "triton" else "ct.mma(") in src
    if target == "cutile":
        assert src.count("ct.load(") == 2
    if kernel is fp8_mqa_logits:
        assert b"f8E4M3FN" in stage and b"block.exact_acc" in stage
        assert stage.index(b"arith.maximumf") < stage.index(b'"block.tile_reduce"')
        assert b"arith.mulf" in stage.split(b'"block.tile_reduce"')[1]
        if target == "triton":
            assert "max_num_imprecise_acc=0" in src
    with cc.derive(configuration(False)) as c:
        ordinary = c.compile(ir, exit=target, through="block@segments", text=True)
    assert b"block.reduced_product" not in ordinary


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("rejection", [
    "heads", "depth", "capacity", "pitch", "alias", "unknown_alias", "strict", "precision", "denorm",
    "restricted_dot", "nonzero_seed", "wrong_owner", "unit_stride", "group_mask",
])
def test_reduced_product_needs_legal_storage_and_arithmetic(target, rejection):
    dims = shapes(h=31 if rejection == "heads" else 32, d=95 if rejection == "depth" else 128)
    cc, ir = specialize(target, fp8_mqa_logits, dims)
    opts = {}
    if rejection in ("pitch", "alias", "unknown_alias", "unit_stride"):
        args = cc.configuration["exits"][target]["options"]["arguments"]
        if rejection == "pitch":
            args[-1]["strides"][0] = 1
        elif rejection == "unknown_alias":
            args[1]["alias_group"] = -1
        elif rejection == "unit_stride":
            args[0]["strides"][-1] = 2
        else:
            args[-1]["alias_group"] = args[0]["alias_group"]
        opts["arguments"] = args
    if rejection == "capacity":
        opts["dynamic_shared_per_block"] = 256
    if rejection == "precision":
        opts["float32_matmul_precision"] = "highest"
    if rejection == "denorm":
        opts["denormal_fp_math"] = "ieee"
    if rejection == "strict":
        ir = ir.replace(b"kir.structured,", b"kir.structured, kir.strict_numerics,")
    if rejection == "restricted_dot":
        ir = ir.replace(b"acc = f32}", b"acc = f32, fastmath = #arith.fastmath<none>}")
    if rejection == "nonzero_seed":
        ir = ir.replace(b"value = 0.0 : f32", b"value = 1.0 : f32")
    if rejection == "group_mask":
        args = cc.configuration["exits"][target]["options"]["arguments"]
        args[4]["shape"] = [1]
        opts["arguments"] = args
    if rejection == "wrong_owner":
        # A reduced vector of one length cannot consume a different-length weight.
        args = cc.configuration["exits"][target]["options"]["arguments"]
        args[3]["shape"][-1] += 1
        opts["arguments"] = args
    cfg = configuration()
    cfg["exits"] = {target: {"options": opts}}
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
    assert b"block.reduced_product" not in stage


def runtime(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 12):
        pytest.skip("requires a supported FP8 CUDA target")
    from rvv_support import require_backend
    require_backend(target)
    return torch


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("nonfinite", [False, True])
def test_post_reduction_scale_and_mask_including_nonfinite_scores(target, nonfinite):
    torch = runtime(target)
    seed = torch.Generator().manual_seed(253)
    q, h, d, k = 5, 16, 64, 155
    def quantized(*shape):
        return (torch.randint(-4, 5, shape, generator=seed) / 16).to(torch.float8_e4m3fn)
    x = quantized(q, h, d + 16)
    y = quantized(k, d + 16)
    # Signed E4M3 subnormals are the only contributions to the first
    # two columns. The negative scale is applied after clamping.
    x.view(torch.uint8)[0].zero_()
    y.view(torch.uint8)[:2].zero_()
    x.view(torch.uint8)[0, 0, 0] = 1
    x.view(torch.uint8)[0, 1, 0] = 129
    y.view(torch.uint8)[0, 0] = 56
    y.view(torch.uint8)[1, 0] = 184
    if nonfinite:
        x.view(torch.uint8)[1, 1, 0] = 127
        y.view(torch.uint8)[k-1, 0] = 255
    x, y = x.cuda()[..., :d], y.cuda()[..., :d]
    scale = torch.where(torch.arange(k) % 2 == 1, -2., .5).cuda()
    mix = (torch.randint(-2, 3, (q, h), generator=seed) / 8).cuda()
    mix[0, :2] = 1
    lo = torch.tensor([-2, 2, 5, 1, k+1], dtype=torch.int32, device="cuda")
    hi = torch.tensor([k+1, k, 5, k-3, k+5], dtype=torch.int32, device="cuda")
    keys = torch.arange(k, device="cuda")
    score = (x.double() @ y.double().T).clamp_min(0)
    ref = (score * mix[..., None]).sum(1) * scale
    ref = ref.masked_fill((keys < lo[:, None]) | (keys >= hi[:, None]), -torch.inf).float()
    assert ref[0, 0].item() == 2. ** -10 and ref[0, 1].item() == -(2. ** -8)
    got = I.jit(fp8_mqa_logits, backend=target, configuration=configuration())(x, y, scale, mix, lo, hi)
    torch.testing.assert_close(got, ref, rtol=0., atol=0., equal_nan=True)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_adjacent_half_product_with_different_projection(target):
    torch = runtime(target)
    seed = torch.Generator().manual_seed(203)
    coeff = (torch.randint(-4, 4, (3, 64), generator=seed) / 8).cuda()
    x = (torch.randint(-4, 4, (3, 64, 32), generator=seed) / 8).half().cuda()
    y = (torch.randint(-4, 4, (73, 32), generator=seed) / 8).half().cuda()
    offsets = (torch.arange(73, dtype=torch.float32) / 16).cuda()
    ref = ((x.float() @ y.float().T) + coeff[..., None]).clamp_max(1).sum(1) - offsets
    got = I.jit(capped_scores, backend=target, configuration=configuration())(coeff, x, y, offsets)
    torch.testing.assert_close(got, ref, rtol=0., atol=0.)
