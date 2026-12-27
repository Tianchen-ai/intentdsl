"""A nonzero fill is valid only when the live mask proves every coordinate."""
import json

import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples.linalg.pooling import pool_positions


@I.kernel
def shifted(x: I.In[I.f32, ("N",)], y: I.Out[I.f32, ("N",)],
            offset: I.Constexpr[I.index], guarded: I.Constexpr[I.index]):
    for i in I.parallel(x.dim(0)):
        j = i - offset
        if guarded == 1:
            valid = (j >= 0) & (j < x.dim(0))
        else:
            valid = j >= 0
        y[i] = I.gather(x, (j,), valid, I.f32(-1.25))


def test_conditional_fill_keeps_bounds_check_and_rejects_weakened_mask():
    cc, src = specialize("cutile", pool_positions, [(8, 32, 128, 128), (8, 32, 64, 64), (8, 32, 64, 64)])
    with cc:
        stage = cc.compile(src, exit="cutile", through="cutile@callable", text=True)
        assert stage.count(b"ct_src.padding") == 9
        code = json.loads(cc.compile(stage, exit="cutile", after="cutile@callable"))["source"]
        reads = [s for s in code.splitlines() if "ct.gather(" in s]
        assert len(reads) == 9
        assert all("padding_value=-float('inf')" in s and "mask=" in s and "check_bounds=False" not in s
                   for s in reads)
        for stale in (stage.replace(b"arith.cmpi slt,", b"arith.cmpi sle,"),
                      stage.replace(b"arith.cmpi sge,", b"arith.cmpi sle,")):
            assert stale != stage
            with pytest.raises(ValueError, match="unproved cuTile masked fill"):
                cc.compile(stale, exit="cutile", after="cutile@callable")


@pytest.mark.parametrize("n", [512, 513])
def test_one_sided_and_distinct_tail_masks_keep_the_original_select(n):
    cc, _ = specialize("cutile", shifted, [(n,), (n,)])
    with cc:
        for guard in (0, 1):
            src = I.canonical_ir(shifted, offset=2, guarded=guard)
            code = json.loads(cc.compile(src, exit="cutile"))["source"]
            assert ("padding_value=-1.25" in code) == (bool(guard) and n == 512)


def test_masked_fill_on_full_and_partial_owners():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("cuda.tile")
    for n in (512, 513):
        x = torch.arange(n, dtype=torch.float32, device="cuda")
        x[3], x[4] = float("nan"), -0.
        expected = torch.cat([torch.full_like(x[:2], -1.25), x[:-2]])
        for guard in (0, 1):
            y = I.jit(shifted, backend="cutile").run(x, 2, guard)
            assert torch.equal(y.view(torch.int32), expected.view(torch.int32))
