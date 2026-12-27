"""Composed contractions on ragged, indexed rows and conflicting writes."""
import json
import os
import shutil

import numpy as np
import pytest
import intentdsl as I
from examples.elementwise.updates import moe_expert_ffn
from test_segmented_programs import specialize


@I.kernel
def scatter_pair(x: I.In[I.f16, ("T", "D")],
                 cuts: I.In[I.i32, ("E1",)],
                 permutation: I.In[I.i32, ("R",)],
                 token: I.In[I.i32, ("R",)],
                 left: I.In[I.f16, ("E", "D", "F")],
                 right: I.In[I.f16, ("E", "F", "D")],
                 out: I.InOut[I.f32, ("T", "D")]):
    features = I.indices(I.domain(0, x.dim(1)))
    for i in I.parallel(left.dim(0)):
        lo, hi = I.cast(cuts[i], I.index), I.cast(cuts[i+1], I.index)
        records = I.cast(permutation[lo:hi], I.index)
        rows = I.cast(I.gather(token, records, True, I.i32(0)), I.index)
        values = I.gather(x, (rows[:, None], features[None, :]), True, I.f16(0))
        first = I.matmul(values, left[i, :, :], acc=I.f32)
        rounded = I.cast(first * 0.75, I.f16)
        updates = I.matmul(rounded, right[i, :, :], acc=I.f32)
        I.atomic.rmw(out, (rows[:, None], features[None, :]), updates, op="add")


def compile_pair(fn, n=32):
    shapes = [(13, n), (5,), (41,), (41,)]
    if fn is moe_expert_ffn:
        shapes.append((41,))
    shapes += [(4, n, 64), (4, 64, n), (13, n)]
    return specialize("mojo", fn, shapes)


@pytest.mark.parametrize("fn", [scatter_pair, moe_expert_ffn])
def test_two_panel_products_do_not_duplicate_the_first_contraction(fn):
    cc, src = compile_pair(fn)
    ir = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
    assert ir.count(b'"cpu.panel_matmul"') == 2
    assert ir.count(b'"cpu.relaxed_accumulate"') == 1
    assert b"arith.minsi" in ir
    body = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert body.count(b"cpu.register_panel") == 2
    # Both banked weights and the selected input strip enter by packets.
    rows = [line for line in body.splitlines() if b"vector.transfer_read" in line]
    assert sum(b"xf16," in row and b"vector<8xf16>" in row for row in rows) >= 3
    code = json.loads(cc.compile(src, exit="mojo"))
    assert "intent_accumulate_f32" in code["source"]
    assert "__atomic_compare_exchange" in code["host"]


def test_atomic_observability_and_masks_are_not_inferred_from_shapes():
    cc, src = compile_pair(moe_expert_ffn)
    for variant in (src.replace(b'value = true', b'value = false', 1),
                    src.replace(b'kir.structured', b'kir.strict_numerics, kir.structured')):
        assert variant != src
        plain = cc.compile(variant, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.relaxed_accumulate" not in plain
    formed = cc.compile(src, exit="mojo", through="cpu@formed", text=True)
    forged = formed.replace(b'ordering = "relaxed"', b'ordering = "acquire"')
    assert forged != formed
    with pytest.raises(I.CompilationError, match="ordering"):
        cc.compile(forged, exit="mojo", after="cpu@formed", through="cpu@tasked")


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fn", [scatter_pair, moe_expert_ffn])
def test_live_rows_empty_banks_collisions_and_existing_contents(fn):
    rng = np.random.default_rng(9812)
    def values(shape):
        return (rng.integers(-3, 4, size=shape) / 16).astype("e")
    x, left, right = values((13, 32)), values((4, 32, 64)), values((4, 64, 32))
    cuts = np.array([0, 0, 1, 36, 41], dtype=np.int32)
    routes = rng.permutation(41).astype(np.int32)
    token = rng.integers(0, 4, size=41, dtype=np.int32)
    weights = rng.choice([.25, -.125, .5], 41).astype("f")
    out = values((13, 32)).astype("f")
    expected = out.copy()
    for e, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        for r in routes[lo:hi]:
            t = token[r]
            hidden = x[t].astype("f") @ left[e].astype("f")
            hidden = np.maximum(hidden, 0) if fn is moe_expert_ffn else hidden * .75
            partial = hidden.astype("e").astype("f") @ right[e].astype("f")
            expected[t] += weights[r] * partial if fn is moe_expert_ffn else partial
    args = [x, cuts, routes, token]
    if fn is moe_expert_ffn:
        args.append(weights)
    I.jit(fn, backend="mojo")(*args, left, right, out)
    np.testing.assert_array_equal(out, expected)
