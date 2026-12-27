"""One register image may serve several proven disjoint publications."""
import json
import pytest
import intentdsl as I
from compiler_profiles import profile, specialize
from examples import fused_add_rms_norm
from examples.reductions.ops import fused_add_rms_norm as trailing_residual


@I.kernel
def paired(x: I.In[I.f32, ("M", "N")], y: I.In[I.f32, ("M", "N")],
           centered: I.Out[I.f32, ("M", "N")], difference: I.Out[I.f32, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        delta = x[r, :] - y[r, :]
        total = I.sum(delta, axis=0)
        centered[r, :] = delta - total * 0.000244140625
        difference[r, :] = delta


def lower(target, fn, width=4096, *, alias=None, pitch=1, **opts):
    image = (8192, width)
    rms = fn is not paired
    layouts = ([image, image, (width,), image, image, None, None, None] if rms else [image] * 4)
    cc, ir = specialize(target, fn, layouts)
    if fn is trailing_residual:
        ir = I.canonical_ir(fn, dimensions={"Element": "bf16"})
    views = cc.configuration["exits"][target]["options"]["arguments"]
    views[1]["strides"] = [width * pitch, pitch]
    if alias is not None:
        views[3]["alias_group"] = alias
    cfg = profile(target)
    cfg["exits"][target]["options"].update(arguments=views, **opts)
    with cc.derive(cfg) as c:
        pkg, report = c.compile(ir, exit=target, explain=True)
    costs = {e["details"]["candidate"]: e["details"]["terms"] for e in report["events"]
             if e["action"] == "candidate"}
    return json.loads(pkg)["source"], costs


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("fn", [fused_add_rms_norm, trailing_residual, paired])
def test_whole_rows_share_input_and_charge_every_destination(target, fn):
    src, costs = lower(target, fn)
    rms = fn is not paired
    row = costs["owners-1"]
    assert row["row_panel_words"]["value"] == (5 if rms else 4) * 4096
    assert row["row_epilogue_read_bytes"]["value"] == (8192 if rms else 0)
    assert row["row_publication_bytes"]["value"] == 2 * 4096 * (2 if rms else 4)
    assert row["row_input_sweeps"]["value"] == 1
    assert src.count(".load(") == 2 + int(rms)
    assert src.count(".store(") == 2
    assert ".gather(" not in src and ".scatter(" not in src
    for key, item in costs.items():
        if key != "owners-1" and "row_input_sweeps" in item:
            assert item["row_input_sweeps"]["value"] == 3


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("options", [
    {"alias": 0}, {"alias": 1}, {"alias": 2}, {"alias": 4},
    {"width": 4093}, {"pitch": 2}, {"registers": 40959},
    {"resident_row_inputs": False}, {"fpmath_mode": "strict"},
])
def test_publication_must_be_independent_and_fit_the_budget(target, options):
    _, costs = lower(target, fused_add_rms_norm, **options)
    assert all("row_panel_words" not in row for row in costs.values())


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_both_images_and_required_rounding(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    src = (torch.arange(257 * 4096, device="cuda") % 73).float().reshape(-1, 4096)
    a, b = src - 31, src.roll(3, 0) - 5
    centered, delta = I.jit(paired, backend=target).run(a, b)
    torch.testing.assert_close(delta, a - b, atol=0, rtol=0)
    torch.testing.assert_close(centered, delta - delta.mean(1, keepdim=True), atol=0, rtol=0)
    x, r = (a / 7.).bfloat16(), (b / 13.).bfloat16()
    w = (src[0] / 31.).bfloat16()
    out, residual = I.jit(fused_add_rms_norm, backend=target).run(x, r, w, 1. / 4096, 1.e-5, 1.)
    torch.testing.assert_close(residual, x + r, atol=0, rtol=0)
    v = residual.float()
    expected = v * torch.rsqrt(v.square().mean(1, keepdim=True) + 1.e-5) * (w.float() + 1.)
    torch.testing.assert_close(out, expected.bfloat16(), atol=.001, rtol=.01)
