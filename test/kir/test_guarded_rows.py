"""A uniform valid bit can predicate a row without exposing an invalid load."""

import json
import re

import intentdsl as I
import pytest

from examples.attention.context import token_sparse_mla_value_prefill
from test_segmented_programs import specialize


@I.kernel
def subset_product(q: I.In[I.f16, ("B", "H", "D")],
                   k: I.In[I.f16, ("K", "D")], ids: I.In[I.i32, ("B", "P")],
                   out: I.Out[I.f32, ("B", "H")],
                   feature_mask: I.Constexpr[I.bool] = False):
    for b in I.parallel(q.dim(0)):
        rows = I.cast(ids[b, :], I.index)
        cols = I.indices(I.domain(0, k.dim(1)))
        valid = ((rows >= 0) & (rows < k.dim(0)))[:, None]
        if feature_mask:
            valid = valid & (cols[None, :] < 7)
        keys = I.gather(k, (rows[:, None], cols[None, :]), valid, I.f16(0.5))
        values = I.matmul(q[b, :, :], keys, transpose_rhs=True, acc=I.f32)
        out[b, :] = I.sum(values, axis=1)


def sample_shapes(groups=2048, width=128, side=64, dim=128, heads=64, count=512):
    return [(groups, heads, width), (groups, heads, side),
            (4096, width), (4096, dim), (4096, side), (groups, count),
            (groups, heads, dim), None]


def test_dma_owner_retains_the_guard_and_typed_fill():
    cc, src = specialize("bangc", token_sparse_mla_value_prefill,
                         sample_shapes(groups=2, heads=4, width=16, side=8, dim=16, count=8))
    with cc:
        formed = cc.compile(src, exit="bangc", through="block@formed", text=True)
        assert b"scf.if" in formed
        assert not re.search(rb"arith.select .* : tensor<\?xbf16>", formed)
        cc.compile(src, exit="bangc")


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
def test_shared_rows_feed_score_and_projection_without_replaying_columns(target, sm):
    cc, _ = specialize(target, token_sparse_mla_value_prefill, sample_shapes())
    ir = I.canonical_ir(token_sparse_mla_value_prefill,
                        dimensions=dict(Q=2048, H=64, D=128, R=64, V=128, P=512, K=4096))
    opts = dict(sm=sm, calibration=f"sm{sm}", sm_count=132 if sm == 90 else 170,
                dynamic_shared_per_block=232448 if sm == 90 else 101376)
    with cc.derive({"exits": {target: {"options": opts}}}) as c:
        stage = c.compile(ir, exit=target, through="block@formed", text=True)
        code = json.loads(c.compile_runtime(ir, exit=target)[0])["source"]
    assert stage.count(b"scf.for ") == 2
    assert b"scf.if" not in stage
    assert re.search(rb"arith.select .* : index", stage)
    assert re.search(rb"arith.select .* : tensor<\?xbf16>", stage)
    # The mass and vector fold in the second sweep share their scores.
    assert code.count(".dot(" if target == "triton" else ".mma(") == 5


@pytest.mark.parametrize("enabled", [False, True])
def test_complete_safe_addresses_skip_only_payload_checks(enabled):
    cc, _ = specialize("cutile", token_sparse_mla_value_prefill, sample_shapes())
    ir = I.canonical_ir(token_sparse_mla_value_prefill,
                        dimensions=dict(Q=2048, H=64, D=128, R=64, V=128, P=512, K=4096))
    opts = {"fixed_indexed_views": enabled, "allow_tma": True, "index_bits": 32}
    with cc.derive({"exits": {"cutile": {"options": opts}}}) as c:
        stage = c.compile(ir, exit="cutile", through="cutile@callable", text=True)
        artifact = json.loads(c.compile_runtime(ir, exit="cutile")[0])
        code = artifact["source"]
        assert code.count("ct.mma(") == 5
        loads = [line for line in code.splitlines() if "ct.gather(" in line]
        assert len(loads) == 7
        for line in loads:
            assert ("check_bounds=False" in line) == (enabled and "ct.gather(v5," not in line)
        if enabled:
            assert "static_stride_dims" in code
            assert any(row["native"].get("num_worker_warps") == 8 for row in artifact["rows"])
            loose = stage.replace(b"arith.cmpi slt,", b"arith.cmpi sle,")
            assert loose != stage
            with pytest.raises((RuntimeError, ValueError), match="transfer bounds"):
                c.compile(loose, exit="cutile", after="cutile@callable")


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", ["switch", "feature", "alias", "overlap", "strict", "guarded"])
def test_only_a_whole_independent_input_row_can_be_read_speculatively(target, reason):
    cfg = {"nodes": {"block": {"optimizations": {
        "levels/execution/block::expose-guarded-row-reads": reason != "switch",
    }}}}
    cc, _ = specialize(target, subset_product, [(37, 32, 64), (99, 64), (37, 65), (37, 32)])
    ir = I.canonical_ir(subset_product, feature_mask=reason == "feature")
    opts = {}
    if reason == "strict":
        opts["fpmath_mode"] = "strict"
    if reason in ("alias", "overlap"):
        args = cc.configuration["exits"][target]["options"]["arguments"]
        if reason == "alias":
            args[1]["alias_group"] = args[0]["alias_group"]
        else:
            args[1]["strides"][0] = 1
        opts["arguments"] = args
    cfg["exits"] = {target: {"options": opts}}
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@formed", text=True)
    if reason == "guarded":
        assert b"scf.if" not in stage
        assert re.search(rb"arith.select .* : tensor<\?xf16>", stage)
    else:
        assert b"scf.if" in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_inactive_rows_keep_their_fill_and_repeated_rows_keep_multiplicity(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")

    ids = torch.arange(67, device="cuda", dtype=torch.int32)[None].repeat(7, 1)
    ids[0] = -1
    ids[1:, ::3] = 5
    ids[1:, 1::5] = 2147483647
    ids[1:, 2::5] = -2147483648
    ids[1:, 0] = -99
    valid = (ids > 0) & (ids < 39)
    q = torch.ones((7, 32, 64), device="cuda", dtype=torch.float16)
    keys = torch.arange(39, device="cuda", dtype=torch.float16)[:, None].expand(-1, 64).contiguous()
    keys[0] = torch.nan
    # Even if row zero is used as a safe address, its contents must never
    # replace the declared nonzero fill.
    result = I.jit(subset_product, backend=target)(q, keys, ids)
    oracle = torch.where(valid, ids.float(), 0.5).sum(1)[:, None] * 64
    torch.testing.assert_close(result, oracle.expand_as(result), rtol=0, atol=0)

    q, qrot = q.bfloat16() * 0, q[:, :, :32].contiguous().bfloat16() * 0
    k = keys.bfloat16()
    kr = k[:, :32].contiguous()
    values = (k / 64).bfloat16()
    actual = I.jit(token_sparse_mla_value_prefill, backend=target)(q, qrot, k, values, kr, ids, 0.125)
    total = torch.where(valid, ids.float(), 0).sum(1) / valid.sum(1).clamp_min(1)
    expected = (total / 64).bfloat16()[:, None, None].expand_as(actual)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
