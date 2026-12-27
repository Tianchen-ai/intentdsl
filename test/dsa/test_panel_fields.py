"""Projection of extra normalized FP32 reductions onto the same DSA score panel."""

import json
import math

import pytest

import intentdsl as I
from examples.attention.statistics import attention_entropy, attention_power, attention_statistics
from intentdsl.native import CompilationError


def config(joined):
    key = "levels/execution/block::join-projected-moments"
    return {"nodes": {"block": {"optimizations": {key: joined}}},
            "exits": {"bangc": {"options": {"segment_width": 64}}}}


def select(rows, count, joined, unsafe=None):
    query = (1, 2, rows, 64)
    keys = (1, 2, 257, 64)
    shapes = [query, keys, keys, query] + [query[:-1]] * count
    args = [dict(shape=list(s), strides=[math.prod(s[i+1:]) for i in range(len(s))],
                 alias_group=j) for j, s in enumerate(shapes)]
    if unsafe == "alias":
        args[-1]["alias_group"] = 0
    if unsafe == "pitch":
        args[-1]["strides"][-1] = 2
    cfg = config(joined)
    cfg["exits"]["bangc"]["options"].update(
        calibration="mlu370", clusters=4, cores=4, isa=372, nram_bytes=786432,
        sram_bytes=4194304, wram_bytes=1048576, arguments=[*args, None])
    return I.Compiler(configuration=cfg)


@pytest.mark.parametrize("kernel,count", [
    (attention_entropy, 1), (attention_power, 1), (attention_statistics, 3)
])
@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("rows", [35, 257])
def test_weighted_summaries_share_rounded_projection(kernel, count, joined, rows):
    with select(rows, count, joined) as cc:
        ir = cc.compile(I.canonical_ir(kernel), exit="bangc", through="dsa@supplied", text=True)
        code = json.loads(cc.compile(ir, exit="bangc", after="dsa@supplied"))["source"]
    assert ir.count(b'"dsa.panel_contract"') == 2
    assert ir.count(b'"dsa.panel_reduce"') == count + 2
    assert ir.count(b"accumulate = true") == int(joined)
    # The value panel and row offsets are transposed once. Joining adds
    # one broadcast of the rescale shared by all FP32 carries.
    assert ir.count(b'"dsa.transpose_panel"') == 2 + int(joined)
    assert code.count("NRAM2GDRAM") == count + 1
    assert code.count("__bang_conv(") == 2
    assert ("logf(" in code) == (kernel is not attention_power)
    assert "group_div_rn(" in code.split("__mlu_global__")[-1]


def test_strided_copy_assembles_banks_without_row_replay():
    cfg = config(True)
    cfg["exits"]["bangc"]["options"]["segment_width"] = 128
    with select(257, 3, True) as base, base.derive(cfg) as cc:
        ir = cc.compile(I.canonical_ir(attention_statistics), exit="bangc",
                        through="dsa@supplied", text=True)
        src = json.loads(cc.compile(ir, exit="bangc", after="dsa@supplied"))["source"]
    assert b'"dsa.strided_transfer"' in ir
    assert "NRAM2NRAM, (int)" in src


@pytest.mark.parametrize("unsafe", ["alias", "pitch"])
def test_nonindependent_publication_stays_off_the_panel_path(unsafe):
    with select(257, 3, True, unsafe) as cc:
        formed = cc.compile(I.canonical_ir(attention_statistics), exit="bangc",
                            through="dsa@formed", text=True)
    assert b"panel-fold" not in formed


def test_unknown_member_expression_cannot_restart_as_panel_fold():
    with select(257, 3, True) as cc:
        formed = cc.compile(I.canonical_ir(attention_statistics), exit="bangc",
                            through="dsa@formed", text=True).decode()
        assert "panel-fold" in formed
        bad = formed.replace('["mul", "weight", "centered"]',
                             '["fdiv", "weight", "centered"]')
        assert bad != formed
        with pytest.raises(CompilationError):
            cc.compile(bad, exit="bangc", after="dsa@formed")


@pytest.mark.parametrize("joined", [False, True])
def test_two_changes_of_origin_and_nonuniform_last_panel(joined):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    rng = torch.Generator().manual_seed(105)
    q, k, v = [torch.randn((1, 2, length, 64), generator=rng).half()
               for length in (143, 159, 159)]
    q[..., 0] = 4
    k[..., :64, 0] -= 3
    k[..., 64:128, 0] += 4
    k[..., 128:, 0] += 7
    kernel = I.jit(attention_statistics, backend="bangc", configuration=config(joined))
    out = kernel(q.to("mlu"), k.to("mlu"), v.to("mlu"), 0.125)
    y, entropy, pair, triple = [x.cpu() for x in out]
    logits = q.double() @ k.double().mT * 0.125
    masked = torch.arange(k.size(2))[None, :] > torch.arange(q.size(2))[:, None]
    prob = logits.masked_fill(masked, -math.inf).softmax(-1)
    torch.testing.assert_close(y, (prob @ v.double()).half(), rtol=.002, atol=.002)
    for got, want in zip((entropy, pair, triple),
                         (-torch.special.xlogy(prob, prob), prob**2, prob**3), strict=True):
        torch.testing.assert_close(got, want.sum(-1).float(), rtol=2e-5, atol=2e-5)

    # A nonempty prefix with no peak above -inf has the author's
    # neutral denominator. Later valid segments may still publish.
    q.zero_()
    q[..., 0] = 1
    k.zero_()
    k[..., :64, 0] = -math.inf
    v.fill_(1)
    out = kernel(q.to("mlu"), k.to("mlu"), v.to("mlu"), 0.125)
    y, entropy, pair, triple = [x.cpu() for x in out]
    # The centered moment includes a visible 0 * -inf, and multiplying
    # that NaN by zero during the merge cannot remove it.
    assert entropy.isnan().all()
    for x in (pair, triple):
        assert (x[..., :64] == 0).all()
    assert (y[..., :64, :] == 0).all()
    assert (y[..., 64:, :] == 1).all()
    k[..., 0, 0] = math.nan
    out = kernel(q.to("mlu"), k.to("mlu"), v.to("mlu"), 0.125)
    y, entropy, pair, triple = [x.cpu() for x in out]
    assert (y[..., :64, :] == 0).all()
    assert y[..., 64:, :].isnan().all()
    assert all(x.isnan().all() for x in (entropy, pair, triple))
