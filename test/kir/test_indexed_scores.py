"""A shared member table does not erase a score, a field or a repeated entry."""
import math
import os
import shutil

import pytest

import intentdsl as I
from examples.attention.context import token_sparse_mla_prefill, token_sparse_mla_value_prefill
from test_segmented_programs import specialize


def make(stats, count=69):
    q = (3, 8, 32)
    k = (17, 32)
    args = [q, (3, 8, 16), k]
    if not stats:
        args += [(17, 48)]
    args += [(17, 16), (3, count)]
    if stats:
        return token_sparse_mla_prefill, args + [q, (3, 8), (3, 8), None]
    return token_sparse_mla_value_prefill, args + [(3, 8, 48), None]


@pytest.mark.parametrize("stats", [True, False])
@pytest.mark.parametrize("count", [7, 69, 512])
def test_compaction_and_publications(stats, count):
    cc, src = specialize("mojo", *make(stats, count))
    with cc:
        ir = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.indexed_rows" in ir and b"cpu.score_terms = 2" in ir
        assert ir.count(b"cpu.panel_matmul") == 3
        assert ir.count(b"math.log2") == int(stats)
        out = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.register_panel" in out


@pytest.mark.parametrize("change", ["fill", "predicate", "alias", "strict"])
def test_incompatible_member_maps_keep_the_original_loops(change):
    import re

    fn, shapes = make(True)
    views = [None if not s else dict(shape=s, alias_group=i,
             strides=[math.prod(s[j+1:]) for j in range(len(s))]) for i, s in enumerate(shapes)]
    if change == "alias":
        views[-2]["alias_group"] = views[4]["alias_group"]
    with I.Compiler(configuration={"exits": {"mojo": {"options": {
            "arguments": views, "workers": 8, "vector_bits": 512,
            "vector_registers": 32, "calibration": "x86"}}}}) as cc:
        src = I.canonical_ir(fn)
        if change == "strict":
            src = src.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
        ir = cc.compile(src, exit="mojo", through="cpu@panels", text=True)
        bad = ir
        if change == "fill":
            bad = ir.replace(b"value = 0.000000e+00 : bf16", b"value = 1.000000e+00 : bf16", 1)
        if change == "predicate":
            # Keep the shape, but use a single lower bound on one gather.
            m = re.search(rb'"kir.map"\((%\w+), %\w+\) <\{opcode = "bit_and"', ir)
            bad = re.sub(rb'("kir.slice"\()(%\w+)(\) <\{layout = "an"\}> : \(tensor<[^>]*i1>)',
                         lambda x: x[1] + m[1] + x[3], ir, count=1)
        if change in ("fill", "predicate"):
            assert bad != ir
        out = cc.compile(bad, exit="mojo", after="cpu@panels", through="cpu@formed", text=True)
        assert b"cpu.indexed_rows" not in out


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("stats", [False, True])
def test_repeated_members_empty_group_and_partial_block(stats):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(133)
    fn, shapes = make(stats)
    def data(shape):
        return torch.randint(-2, 3, shape, generator=rng).bfloat16() * .5

    q, qr, k = [data(s) for s in shapes[:3]]
    kr = data((17, 16))
    v = k if stats else data((17, 48))
    ids = torch.randint(0, 16, (3, 69), dtype=torch.int32, generator=rng)
    ids[0].fill_(-1)
    ids[1, :4] = torch.tensor([2, 2, -1, 17])
    ids[2, -3:] = torch.tensor([0, 3, 0])
    k[-1] = kr[-1] = v[-1] = torch.nan
    args = (q, qr, k) if stats else (q, qr, k, v)
    actual = I.jit(fn, backend="mojo")(*args, kr, ids, math.log(2))
    out = torch.zeros((*q.shape[:2], v.size(1)), dtype=v.dtype)
    center = torch.zeros(q.shape[:2])
    logs = torch.full_like(center, -torch.inf)
    for i in (1, 2):
        pos = ids[i][(ids[i] >= 0) & (ids[i] < len(k))]
        dots = q[i].float() @ k[pos].float().T + qr[i].float() @ kr[pos].float().T
        center[i] = dots.amax(1)
        weights = (dots - center[i, :, None]).exp2()
        mass = weights.sum(1)
        logs[i] = center[i] + mass.log2()
        numer = weights.bfloat16().float() @ v[pos].float()
        out[i] = (numer * mass.reciprocal()[:, None]).bfloat16()
    torch.testing.assert_close(actual[0] if stats else actual, out, atol=0, rtol=0)
    if stats:
        torch.testing.assert_close(actual[1], center, atol=0, rtol=0)
        torch.testing.assert_close(actual[2], logs, atol=2e-6, rtol=1e-6)
