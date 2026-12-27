"""Paired and single outer products over a shared, private score panel."""
import json
import pytest

import intentdsl as I
from examples.attention.backward import key_value_grad, output_inner_product, query_grad
from test_segmented_programs import specialize


def chain(backend, paired):
    b, hq, hk, q, k, d, v = 2, 6, 2, 128, 64, 32, 64
    query, key = (b, hq, q, d), (b, hk, k, d)
    value, dy = (b, hk, k, v), (b, hq, q, v)
    shapes = [query, key, value, dy, (b, hq, q), (b, hq, q)]
    shapes.extend([key, value] if paired else [query])
    compiler, _ = specialize(backend, output_inner_product, [*shapes, None])
    kernel = key_value_grad if paired else query_grad
    ir = I.canonical_ir(kernel, dimensions=dict(B=b, HQ=hq, HK=hk, Q=q, K=k, D=d, V=v))
    return compiler, ir.replace(kernel.name.encode(), b"unrelated_product")


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("paired", [True, False])
def test_projection_without_full_pair_materialization(backend, paired):
    compiler, ir = chain(backend, paired)
    formed = compiler.compile(ir, exit=backend, through="block@formed", text=True)
    assert b"block.panel_chain" in formed
    assert formed.count(b"block.tile_dot") == 3 + paired
    assert formed.count(b"scf.for ") == 1 + paired
    result = json.loads(compiler.compile(ir, exit=backend))
    assert result["source"].count("ct.mma(" if backend == "cutile" else "tl.dot(") == 3 + paired
    assert result["grid"] == ([4, 1, 1] if paired else [24, 1, 1])


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_grouped_transpose_uses_register_budget(backend):
    base, ir = chain(backend, True)
    opts = {"sm": 120, "sm_count": 170, "calibration": "sm120", "registers": 65536}
    with base.derive({"exits": {backend: {"options": opts}}}) as compiler:
        result = json.loads(compiler.compile(ir, exit=backend))
        assert result["grid"] == [8, 1, 1]
        # Both projections consume the same orientation. Only the two
        # inner contractions need a transposed 16-bit source panel.
        trans = "ct.transpose(" if backend == "cutile" else "tl.trans("
        assert result["source"].count(trans) == 2


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
@pytest.mark.parametrize("paired", [True, False])
def test_cpu_chain_packs_transposes_before_panel_products(backend, paired):
    compiler, ir = chain(backend, paired)
    formed = compiler.compile(ir, exit=backend, through="cpu@formed", text=True)
    assert formed.count(b'"cpu.panel_matmul"') == 3 + paired
    assert b"transpose_rhs = true" not in formed and b"transpose_lhs = true" not in formed
    compiler.compile(ir, exit=backend)


def test_cyclic_owner_projection_preserves_group_reduction():
    q, k, score = (2, 8, 1024, 64), (2, 2, 1024, 64), (2, 8, 1024)
    base, _ = specialize("mojo", output_inner_product, [q, k, k, q, score, score, k, k, None])
    opts = {"workers": 8, "vector_bits": 512, "vector_registers": 32, "calibration": "x86"}
    ir = I.canonical_ir(key_value_grad, dimensions=dict(B=2, HQ=8, HK=2, Q=1024, K=1024, D=64, V=64))
    with base.derive({"exits": {"mojo": {"options": opts}}}) as compiler:
        formed = compiler.compile(ir, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.owners = 8" in formed and formed.count(b'"cpu.panel_matmul"') == 4
        vector = compiler.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
        assert any(b"math.exp2" in line and b"vector<16xf32>" in line for line in vector.splitlines())


@pytest.mark.parametrize("group", [2, 3])
def test_mixed_width_grouped_gradients(group, monkeypatch):
    torch = pytest.importorskip("torch")
    from examples.attention.backward import flash_attention_backward

    monkeypatch.setenv("INTENT_CPU_THREADS", "4")
    rng = torch.Generator().manual_seed(1703)
    h = group * 2
    q, k, v, dy = [
        torch.randn(shape, generator=rng).half()
        for shape in ((1, h, 64, 32), (1, 2, 96, 32), (1, 2, 96, 64), (1, h, 64, 64))
    ]
    scale = .125
    keys, values = (x.float().repeat_interleave(group, 1) for x in (k, v))
    scores = (q.float() @ keys.mT) * scale
    scores.masked_fill_(torch.arange(96) > torch.arange(64)[:, None], -torch.inf)
    prob = scores.softmax(-1)
    logs = scores.logsumexp(-1)
    y = (prob @ values).half()
    delta = (dy.float() * y.float()).sum(-1)
    ds = (prob * ((dy.float() @ values.mT) - delta[..., None])).half().float()
    dq = ds @ keys * scale
    dk = (ds.mT @ q.float()).view(1, 2, group, 96, 32).sum(2) * scale
    dv = (prob.half().float().mT @ dy.float()).view(1, 2, group, 96, 64).sum(2)
    result = I.jit(flash_attention_backward, backend="mojo")(q, k, v, y, dy, logs, scale)
    for actual, expected in zip(result, (dq, dk, dv), strict=True):
        torch.testing.assert_close(actual, expected.half(), rtol=0.002, atol=0.002)
