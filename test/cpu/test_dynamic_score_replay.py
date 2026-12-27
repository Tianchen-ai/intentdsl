"""Guarded reads may share scores only with equivalent predicates and fill values."""
import os
import re
import shutil

import intentdsl as I
import pytest
from compiler_profiles import specialize
from examples.attention.layouts import sparse_decode_parts


def specialization():
    shapes = [(8, 32, 128), (8, 8192, 8, 128), (8, 8192, 8, 128), (8, 8, 128),
              (8,), (5,), (8, 32, 4), (8, 32, 4, 128), None]
    cc, ir = specialize("mojo", sparse_decode_parts, shapes)
    return cc.derive({"exits": {"mojo": {"options": dict(
        vector_bits=512, vector_registers=32, workers=8, calibration="x86",
        l1_cache_bytes=49152, l2_cache_bytes=2097152)}}}), ir


def test_guarded_replay_uses_one_score_and_two_independent_carries():
    cc, ir = specialization()
    with cc:
        stage, report = cc.compile(ir, exit="mojo", through="cpu@buffers",
                                   text=True, explain=True)
        assert any(x["structure"].endswith("x4-scores") for x in report["decisions"])
        assert stage.count(b'"cpu.buffer_store"') == stage.count(b'"cpu.buffer_load"') == 1
        assert b'cpu.window_guard' in stage and b'cpu.window_branch' in stage
        # One original K sweep and one recompute arm for the long interval.
        assert stage.count(b'"cpu.slice_read"(%arg1,') == 2
        assert stage.count(b"math.exp2") == 2
        assert len(re.findall(rb"scf.for .*? -> \(f32, tensor<\?xf32>\)", stage)) == 2
        cc.compile(stage, after="cpu@buffers", exit="mojo", through="cpu@vectorized")


@pytest.mark.parametrize("change", ["predicate", "fallback", "address"])
def test_changed_gather_cannot_resume_a_score_plan(change):
    cc, ir = specialization()
    with cc:
        stage = cc.compile(ir, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.record_score" in stage and b"cpu.replay_score" in stage
        before, rest = stage.split(b"cpu.record_score", 1)
        if change == "predicate":
            updated = before.replace(b"arith.cmpi sge,", b"arith.cmpi sgt,", 1)
        elif change == "fallback":
            updated = before.replace(b"0.000000e+00 : f16", b"1.000000e+00 : f16", 1)
        else:
            updated = re.sub(rb'("cpu.slice_read"\(%arg1, %arg\d+, )%\d+,',
                             rb'\g<1>%c0,', before, count=1)
        assert updated != before
        with pytest.raises((RuntimeError, ValueError), match=r"score|window|shared|packed"):
            cc.compile(updated + b"cpu.record_score" + rest, after="cpu@formed",
                       through="cpu@buffers", exit="mojo")


def test_partial_empty_and_over_capacity_intervals():
    torch = pytest.importorskip("torch")
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    rng = torch.Generator().manual_seed(180)
    def rand(*shape):
        return torch.randn(shape, generator=rng).half()

    # The same launch contains an empty interval, a partial last block,
    # a window of exactly 4096 members and an interval one block larger.
    b, heads, groups, width = 2, 8, 2, 32
    q = rand(b, heads, width)
    k, v = [rand(b, 79, groups, width) for _ in range(2)]
    cuts = torch.tensor([0, 0, 4, 132, 261], dtype=torch.int32)
    selected = torch.randint(-1, 4, (b, groups, 261), dtype=torch.int32, generator=rng)
    selected[..., :4] = torch.tensor([2, -1, 0, 2])
    lengths = torch.tensor([73, 0], dtype=torch.int32)
    scale = width ** -.5
    result = torch.empty((b, heads, 4, width))
    logs = torch.empty((b, heads, 4))
    cfg = {"nodes": {"cpu": {"decisions": {"levels/execution/cpu::ordered-owners":
            {"candidate": "shared-4x4-scores"}}}}}
    fn = I.jit(sparse_decode_parts, backend="mojo", configuration=cfg)
    fn.prepare(q, k, v, selected, lengths, cuts, scale, outputs=(logs, result)).execute()
    for batch in range(b):
        for group in range(groups):
            h = slice(4 * group, 4 * group + 4)
            for s in range(4):
                ids = selected[batch, group, cuts[s]:cuts[s+1]].long()
                pos = (ids[:, None] * 32 + torch.arange(32)).flatten()
                pos = pos[(pos >= 0) & (pos < lengths[batch])]
                if not len(pos):
                    assert torch.isneginf(logs[batch, h, s]).all()
                    assert (result[batch, h, s] == 0).all()
                    continue
                scores = q[batch, h].float() @ k[batch, pos, group].float().T * scale
                w = (scores - scores.amax(1, keepdim=True)).exp()
                out = w.half().float() @ v[batch, pos, group].float() / w.sum(1, keepdim=True)
                expected = scores.logsumexp(1) / torch.log(torch.tensor(2.))
                torch.testing.assert_close(logs[batch, h, s], expected, rtol=3e-6, atol=2e-6)
                torch.testing.assert_close(result[batch, h, s], out, rtol=2e-4, atol=2e-5)
