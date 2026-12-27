"""Indexed domains retain the author's predicate, multiplicity and local rounding."""

import json
import os
import shutil

import pytest

import intentdsl as I
from compiler_profiles import profile, specialize
from examples.attention.selected import indexed_latent_fold
from rvv_support import require_backend


def operands(target, h=21, p=129, k=127):
    q, d, r, v = 7, 64, 32, 64
    shapes = [(q, h, d), (q, h, r), (k, d), (k, v), (k, r), (q, p), (q, h, v), None]
    cc, _ = specialize(target, indexed_latent_fold, shapes)
    ir = I.canonical_ir(indexed_latent_fold, dimensions=dict(Q=q, H=h, K=k, D=d, R=r, V=v, P=p))
    return cc, ir


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("heads,positions", [(21, 129), (64, 512)])
def test_selected_three_products_share_one_member_loop(target, heads, positions):
    cc, ir = operands(target, heads, positions)
    with cc.derive(profile(target)) as driver:
        raw = driver.compile(ir, exit=target, through="block@segments", text=True)
        assert b"block.tile_program" in raw
        source = json.loads(driver.compile_runtime(ir, exit=target)[0])["source"]
    product = "tl.dot(" if target == "triton" else "ct.mma("
    assert source.count(product) == 3
    assert sum(" in range(" in s or " in tl.range(" in s for s in source.splitlines()) == 1


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("old,new", [
    (b'opcode = "ge"', b'opcode = "gt"'),
    (b'opcode = "lt"', b'opcode = "le"'),
    (b'opcode = "bit_and"', b'opcode = "bit_or"'),
    (b'value = 0.0 : bf16', b'value = 0.5 : bf16'),
    (b'value = 127 : index', b'value = 126 : index'),
])
def test_selected_loads_require_one_exact_domain_and_zero_fill(target, old, new):
    cc, ir = operands(target)
    changed = ir.replace(old, new)
    assert changed != ir
    with cc.derive(profile(target)) as driver:
        raw = driver.compile(changed, exit=target, through="block@segments", text=True)
        assert b"block.tile_program" not in raw


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_indexed_summary_rejects_aliasing_publication(target):
    cc, ir = operands(target)
    opts = profile(target)
    views = cc.configuration["exits"][target]["options"]["arguments"]
    views[6]["alias_group"] = views[0]["alias_group"]
    opts["exits"][target]["options"]["arguments"] = views
    with cc.derive(opts) as driver:
        assert b"block.tile_program" not in driver.compile(
            ir, exit=target, through="block@segments", text=True)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("heads,positions", [(21, 129), (64, 512)])
def test_selected_holes_repeats_empty_segments_and_tail_heads(target, heads, positions):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    rng = torch.Generator(device="cuda").manual_seed(318)
    ids = torch.randint(1, 127, (7, positions), device="cuda", dtype=torch.int32, generator=rng)
    ids[0] = -1
    ids[1, :128] = 127
    ids[2, 1:] = -2147483648
    ids[3, ::3] = 5
    ids[4, 1::3] = 2147483647
    ids[5, ::2] = -2
    ids[6, 1::2] = 126
    active = (ids >= 0) & (ids < 127)
    valid_ids = ids.masked_fill(~active, 1).long()

    def values(*shape):
        return torch.randint(-3, 4, shape, dtype=torch.int32, generator=rng,
                             device="cuda").bfloat16()

    q = values(7, heads, 64)
    angle = values(7, heads, 32)
    keys, rotary, table = values(127, 64), values(127, 32), values(127, 64)
    for data in (keys, rotary, table):
        data[0] = torch.nan
    kernel = I.jit(indexed_latent_fold, backend=target)
    # Every active occurrence has weight one. A hole cannot give the
    # first table row any influence, even if that row contains NaNs.
    out = kernel(q, angle, keys, table, rotary, ids, 0.)
    selected = table[valid_ids].double()
    exact = (selected * active[..., None]).sum(1) / active.sum(1).clamp_min(1)[:, None]
    torch.testing.assert_close(out, exact.bfloat16()[:, None, :].expand_as(out), atol=0, rtol=0)
    # Unrelated query and rotary products force changes of origin.
    scores = (q.double() @ keys[valid_ids].double().mT +
              angle.double() @ rotary[valid_ids].double().mT) * .03125
    scores = scores.masked_fill(~active[:, None, :], -torch.inf)
    weights = scores.softmax(-1).masked_fill(~active[:, None, :], 0.)
    reference = weights @ selected
    out = kernel(q, angle, keys, table, rotary, ids, .03125)
    assert torch.isfinite(out).all() and torch.count_nonzero(out[0]) == 0
    torch.testing.assert_close(out, reference.bfloat16(), atol=.016, rtol=.008)


@pytest.mark.parametrize("target", ["mojo", "rvv", "bangc"])
def test_selected_intervals_keep_occurrence_counts_on_general_exits(target):
    torch = pytest.importorskip("torch")
    device = "cpu"
    if target == "bangc":
        pytest.importorskip("torch_mlu")
        if not torch.mlu.is_available():
            pytest.skip("requires MLU")
        device = "mlu"
    elif target == "rvv":
        require_backend(target)
    elif not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    ids = torch.tensor([[2, 2, -1, 1, 4], [-1, 4, -1, 5, -3], [0, 1, 3, 2, 2]],
                       dtype=torch.int32)
    q = torch.ones(3, 2, 16, dtype=torch.bfloat16)
    k = torch.ones(4, 16, dtype=q.dtype)
    values = torch.arange(4).view(4, 1).expand(4, 16).contiguous().bfloat16()
    args = (q, q[:, :, :8].contiguous(), k, values, k[:, :8].contiguous(), ids)
    out = I.jit(indexed_latent_fold, backend=target)(*(x.to(device) for x in args), .125)
    expected = torch.tensor([5 / 3, 0., 8 / 5], dtype=q.dtype)
    torch.testing.assert_close(out.cpu(), expected[:, None, None].expand(3, 2, 16), atol=0, rtol=0)
