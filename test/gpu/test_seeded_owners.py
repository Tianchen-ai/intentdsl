"""Small offset iteration spaces specialize coordinates without reordering."""
import json
import math

import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples.linalg.pooling import pool_positions


@I.kernel(fast_math=False)
def fold_suffix(x: I.In[I.f32, ("R", "N")], y: I.Out[I.f32, ("R",)]):
    for r in I.parallel(x.dim(0)):
        acc = x[r, 0]
        for t in I.ordered(3, x.dim(1)):
            acc = x[r, t] - acc
        y[r] = acc


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("width", [19, 20])
def test_count_from_actual_lower_bound(backend, width):
    cc, src = specialize(backend, fold_suffix, [(521, width), (521,)])
    with cc:
        body = cc.compile(src, exit=backend, through=backend + "@callable", text=True)
    # 16 remaining read-only steps fit the common expansion budget. 17 do not.
    assert (b"scf.for " in body) == (width == 20)


@pytest.mark.parametrize("backend,read", [("triton", "tl.load("), ("cutile", "ct.gather(")])
def test_window_taps_are_static(backend, read):
    cc, src = specialize(backend, pool_positions, [(8, 32, 128, 128), (8, 32, 64, 64), (8, 32, 64, 64)])
    with cc:
        code = json.loads(cc.compile(src, exit=backend))["source"]
    assert code.count(read) == 9
    assert "range(" not in code.replace("arange(", "")


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_suffix_preserves_order_and_tail(backend):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    for width in (4, 11, 19, 20):
        x = torch.arange(521 * width, dtype=torch.float32).reshape(521, width) % 31
        ref = x[:, 0]
        for t in range(3, width):
            ref = x[:, t] - ref
        y = I.jit(fold_suffix, backend=backend).run(x.cuda())
        torch.testing.assert_close(y.cpu(), ref, rtol=0, atol=0)


@I.kernel
def prior_position(x: I.In[I.i32, ("R", "N")], y: I.Out[I.i32, ("R",)],
                   seed: I.Constexpr[I.index], advance: I.Constexpr[I.index]):
    for r in I.parallel(x.dim(0)):
        last = I.cast(seed, I.index)
        flags = I.i32(0)
        for t in I.ordered(1, x.dim(1)):
            earlier = I.select(last < t, I.i32(1), I.i32(0))
            not_later = I.select(last <= t, I.i32(2), I.i32(0))
            flags = flags + earlier + not_later
            last = I.select(x[r, t] > I.i32(0), t + advance, last)
        y[r] = flags + I.cast(last, I.i32)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_seeded_index_proof_does_not_assume_later_positions_are_impossible(backend):
    cc, _ = specialize(backend, prior_position, [(512, 7), (512,)])
    with cc:
        def emit(seed, advance):
            src = I.canonical_ir(prior_position, seed=seed, advance=advance)
            return cc.compile(src, exit=backend, through=backend + "@callable", text=True)
        earlier, same, later, offset = (emit(0, 0), emit(1, 0), emit(5, 0), emit(0, 2))
    assert b"arith.cmpi sle" not in earlier and b"arith.cmpi slt" not in earlier
    assert b"arith.cmpi sle" not in same and b"arith.cmpi slt" in same
    for body in (later, offset):
        assert b"arith.cmpi sle" in body and b"arith.cmpi slt" in body


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_index_selection_and_non_monotone_updates(backend):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = (torch.arange(521 * 7, dtype=torch.int32).reshape(521, 7) % 5) - 2
    fn = I.jit(prior_position, backend=backend)
    for seed, advance in ((0, 0), (1, 0), (5, 0), (0, 2)):
        last = torch.full((521,), seed, dtype=torch.int32)
        flags = torch.zeros_like(last)
        for t in range(1, 7):
            flags += (last < t).int() + 2 * (last <= t).int()
            last = torch.where(x[:, t] > 0, t + advance, last)
        assert torch.equal(fn.run(x.cuda(), seed, advance).cpu(), flags + last)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_indexed_extremum_keeps_first_nan_zero_tie_and_real_padding_origin(backend):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.full((1, 3, 9, 13), -float("inf"), dtype=torch.float16)
    x[0, 0] = 0.
    x[0, 0, ::2, ::2] = -0.
    x[0, 0, 1::2, 1::2] = -0.
    x[0, 1, ::2, ::2] = float("nan")
    x[0, 1, 1::2, 1::2] = float("nan")
    ref = torch.empty((1, 3, 5, 7), dtype=x.dtype)
    pos = torch.empty_like(ref, dtype=torch.long)
    for c in range(3):
        for i in range(5):
            for j in range(7):
                best = None
                for r in range(max(2 * i - 1, 0), min(2 * i + 2, 9)):
                    for k in range(max(2 * j - 1, 0), min(2 * j + 2, 13)):
                        v = x[0, c, r, k].item()
                        if best is None or (not math.isnan(best) and (math.isnan(v) or v > best)):
                            best, index = v, 13 * r + k
                ref[0, c, i, j], pos[0, c, i, j] = best, index
    values, indices = torch.empty_like(ref, device="cuda"), torch.empty_like(pos, device="cuda")
    I.jit(pool_positions, backend=backend)(x.cuda(), values, indices)
    torch.testing.assert_close(values.cpu(), ref, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.signbit(values.cpu()[ref == 0]), torch.signbit(ref[ref == 0]))
    assert torch.equal(indices.cpu(), pos)
