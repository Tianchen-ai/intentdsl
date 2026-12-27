"""Two independently grouped score products in a bounded row sweep."""
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples.attention.online import online_latent_prefill


def layouts(heads=2, rows=96, keys=128):
    return [(2, 6, rows, 32), (2, 6, rows, 16), (2, heads, keys, 32),
            (2, 1, keys, 16), (2, heads, keys, 48), (2, 6, rows, 48), None]


def settings(bound=True, joint=True, width=32):
    controls = {"levels/execution/cpu::bound-projected-segments": bound,
                "levels/execution/cpu::join-projected-moments": joint}
    return {"nodes": {"cpu": {"optimizations": controls}},
            "exits": {"mojo": {"options": dict(vector_bits=512, vector_registers=32,
                                                segment_width=width)}}}


@pytest.mark.parametrize("heads", [1, 2, 6])
@pytest.mark.parametrize("joint", [True, False])
def test_shared_position_bank_keeps_its_own_head_projection(heads, joint):
    cc, src = specialize("mojo", online_latent_prefill, layouts(heads))
    with cc.derive(settings(joint=joint)) as c:
        plan = c.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.segment_terms = 2" in plan
        assert b"cpu.score_panel = array<i64: 32, 32>" in plan
        assert plan.count(b'"cpu.panel_matmul"') == 3
        assert b"arith.minsi" in plan and b"arith.cmpi sle" in plan
        assert b"memref.load %arg3" in plan and b"memref.load %arg4" in plan
        assert b"f32 to f16" in plan
        assert (b"array<i32: 1, 1, 1, 1, 0>" in plan) == joint
        after = c.compile(plan, after="cpu@formed", through="cpu@vectorized",
                          exit="mojo", text=True)
        assert after.count(b"cpu.register_panel") == 3
        assert c.compile(after, after="cpu@vectorized", exit="mojo")


@pytest.mark.parametrize("change", ["wrong-mask", "no-prune", "strict", "pitch", "alias"])
def test_only_proven_members_and_disjoint_outputs_are_reordered(change):
    cc, src = specialize("mojo", online_latent_prefill, layouts())
    cfg = settings(bound=change != "no-prune")
    opts = cfg["exits"]["mojo"]["options"]
    if change == "wrong-mask":
        old = src
        src = src.replace(b'opcode = "le"', b'opcode = "lt"')
        assert old != src
    elif change == "strict":
        opts["fpmath_mode"] = "strict"
    elif change in ("pitch", "alias"):
        args = cc.configuration["exits"]["mojo"]["options"]["arguments"]
        if change == "pitch":
            args[3]["strides"][2] += 1
        else:
            args[5]["alias_group"] = args[4]["alias_group"]
        opts["arguments"] = args
    with cc.derive(cfg) as c:
        plan = c.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.segment_terms" not in plan


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("heads,joint", [(1, True), (2, False), (6, True)])
def test_diagonal_and_excluded_segments(heads, joint):
    rng = np.random.default_rng(602)
    q, qr, k, kr, v = (rng.normal(0, .4, shape).astype("e") for shape in layouts(heads)[:5])
    # The final segment is entirely excluded, so no value may be loaded
    # from it even for a row whose earlier panels have nonzero mass.
    v[:, :, 96:] = np.nan
    cfg = settings(joint=joint)
    cfg["exits"]["mojo"]["options"] = {"segment_width": 32}
    fn = I.jit(online_latent_prefill, backend="mojo", configuration=cfg)
    y = fn(q, qr, k, kr, v, 0.25)
    q, qr, k, kr, v = (x.astype("d") for x in (q, qr, k, kr, v))
    rows = np.arange(96)
    keys = k[:, :, :96].repeat(6 // heads, axis=1)
    values = v[:, :, :96].repeat(6 // heads, axis=1)
    score = (q @ keys.swapaxes(-1, -2) + qr @ kr[:, :, :96].swapaxes(-1, -2)) * .25
    score[..., rows[:, None] < rows[None, :]] = -np.inf
    w = np.exp(score - score.max(axis=-1, keepdims=True))
    expected = w @ values / w.sum(axis=-1, keepdims=True)
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y, expected, atol=.001, rtol=.004)
