"""Full-height CTA reductions reuse a single rectangle, without partials."""
import json
import re

import pytest
import intentdsl as I
from compiler_profiles import specialize
from examples import merge_counts


@I.kernel
def event_totals(x: I.In[I.i32, ("T", "D")], result: I.Out[I.i32, ("D",)]):
    for d in I.parallel(x.dim(1)):
        result[d] = I.sum(x[:, d], axis=0)


@I.kernel
def energies(x: I.In[I.f32, ("T", "D")], result: I.Out[I.f32, ("D",)]):
    for d in I.parallel(x.dim(1)):
        result[d] = I.sum(x[:, d] * x[:, d], axis=0)


@pytest.mark.parametrize("backend", ["cutile", "triton"])
@pytest.mark.parametrize("kernel", [event_totals, merge_counts, energies])
def test_sector_budget_and_panel_read(kernel, backend):
    rows, cols = 1024, 256
    cc, src = specialize(backend, kernel, [(rows, cols), (cols,)])
    _, report = cc.compile_measured(src, exit=backend)
    chosen = next(e["details"] for e in report["events"] if e.get("action") == "candidate"
                  and e["family"].endswith("::ordered-owners") and e["details"]["selected"])
    assert chosen["candidate"] == "columns-1024x8"
    t = chosen["terms"]
    assert t["column_sector_bytes"]["value"] == rows * cols * 4
    assert t["partial_buffer_bytes"]["value"] == t["column_index_bytes"]["value"] == 0
    assert t["column_reduction_steps"]["value"] == t["reduction_partitions"]["value"] == 1
    decided = cc.compile(src, exit=backend, through="block@decided", text=True)
    art = json.loads(cc.compile_runtime(src, exit=backend)[0])
    assert art["grid"] == [cols // 8, 1, 1]
    code = art["source"]
    assert "column_partials" not in code
    assert json.loads(cc.compile(decided, exit=backend, after="block@decided"))["source"] == code
    if backend == "cutile":
        assert "ct.gather(" not in code and "ct.scatter(" not in code
        assert "shape=(1024,8)" in code and "ct.sum(" in code and "ct.store(" in code
    else:
        assert "tl.sum(" in code and "tl.load(" in code and "tl.store(" in code


@pytest.mark.parametrize("rows,cols", [(1023, 256), (1024, 255), (32768, 256)])
def test_incomplete_or_out_of_budget_integer_panel_keeps_strips(rows, cols):
    cc, src = specialize("cutile", event_totals, [(rows, cols), (cols,)])
    _, report = cc.compile_measured(src, exit="cutile")
    assert not any(e["details"]["candidate"].startswith("columns-")
                   for e in report["events"] if e.get("action") == "candidate")


@pytest.mark.parametrize("flag", ["kir.sequential_state", "kir.reassociate", "nsw", "nuw"])
def test_direct_tree_cannot_override_order_or_overflow(flag):
    cc, src = specialize("cutile", merge_counts, [(1024, 256), (256,)])
    ir = cc.compile(src, exit="cutile", through="block@formed", text=True)
    if flag.startswith("kir."):
        altered = re.sub(rb'(scf.yield [^\n]+\n\s*\}) loc', rb'\1 {' + flag.encode() + b'} loc', ir)
    else:
        altered = re.sub(rb'(arith.addi %\w+, %\w+) : i32', rb'\1 overflow<' + flag.encode() + b'> : i32', ir)
    assert altered != ir
    try:
        decision = cc.compile(altered, exit="cutile", after="block@formed",
                              through="block@decided", text=True)
    except I.CompilationError as exc:
        assert "failed to parse" not in str(exc)
    else:
        assert b"split-column" not in decision


@pytest.mark.parametrize("backend", ["cutile", "triton"])
@pytest.mark.parametrize("kernel", [event_totals, merge_counts, energies])
def test_column_sum_and_wrap_on_device(backend, kernel):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if backend == "cutile" else "triton")
    rng = torch.Generator().manual_seed(975)
    if kernel is energies:
        x = torch.randn((1024, 256), generator=rng)
        x[:, 3] = 0
        x[33, 7] = torch.inf
        x[17, 5] = torch.nan
        expected = x.square().sum(0)
    else:
        x = torch.randint(-2**31, 2**31, (1024, 256), dtype=torch.int32, generator=rng)
        x[:, :4] = torch.tensor([2**31 - 1, -2**31, 1, -1], dtype=torch.int32)
        expected = x.long().sum(0).int()
    out = torch.empty(256, device="cuda", dtype=x.dtype)
    I.jit(kernel, backend=backend)(x.cuda(), outputs=[out])
    if kernel is energies:
        torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=3e-6, equal_nan=True)
    else:
        assert torch.equal(out.cpu(), expected)
