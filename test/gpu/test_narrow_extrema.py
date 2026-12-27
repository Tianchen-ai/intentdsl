"""A narrowing proof for a local min never changes the public index type."""
import pytest
import intentdsl as I
from compiler_profiles import profile, specialize
from examples import classification_gradient


@I.fn
def positive_summary(values, ids, missing):
    return I.record(first=I.min(I.select(values > 0., ids, missing), axis=0),
                    mass=I.sum(values, axis=0))


@I.fn
def merge_positive(a, b):
    return I.record(first=I.minimum(a.first, b.first), mass=a.mass + b.mass)


@I.kernel
def first_positive(x: I.In[I.f32, ("R", "C")], first: I.Out[I.i64, ("R",)],
                   total: I.Out[I.f32, ("R",)], pad: I.Constexpr[I.index] = 0):
    ids = I.cast(I.indices(I.domain(0, x.dim(1))), I.i64)
    missing = I.cast(x.dim(1), I.i64) + I.cast(pad, I.i64)
    for r in I.parallel(x.dim(0)):
        s = I.region_fold((x[r, :], ids), axis=0,
                          identity=I.record(first=missing, mass=I.f32(0)),
                          summarize=positive_summary, combine=merge_positive, operands=(missing,))
        first[r] = s.first
        total[r] = s.mass


def lower(t, fn, n, *, enabled=True, pad=0):
    rows = 4
    shapes = [(rows, n)] + [(rows,)] * (3 if fn is classification_gradient else 2)
    cc, ir = specialize(t, fn, shapes)
    if fn is first_positive:
        ir = I.canonical_ir(fn, pad=pad)
    cfg = profile(t)
    if enabled is not None:
        cfg["nodes"] = {"block": {"optimizations": {
            "levels/execution/block::narrow-extrema": enabled}}}
    with cc.derive(cfg) as c:
        text = c.compile(ir, exit=t, through="block@normalized", text=True).decode()
        c.compile(ir, exit=t)
    minima = [line for line in text.splitlines() if '"block.tile_reduce"' in line
              and 'algebra = "min"' in line]
    assert minima
    return [" -> i32" in s for s in minima], text


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_publication_stays_wide_and_padding_participates_in_the_proof(target):
    assert lower(target, classification_gradient, 32768, enabled=None)[0] == [True]
    assert lower(target, classification_gradient, 32768, enabled=False)[0] == [False]
    narrow, text = lower(target, classification_gradient, 32768)
    assert narrow == [True] and "arith.extsi" in text
    assert "memref<?xi64" in text
    assert not any(lower(target, classification_gradient, 131)[0])


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_an_independent_summary_and_both_sides_of_signed_limit(target):
    for pad, expected in ((0, True), ((1 << 31) - 32769, True),
                          ((1 << 31) - 32768, False)):
        narrow, text = lower(target, first_positive, 32768, pad=pad)
        assert narrow == [expected]
        assert 'algebra = "sum"' in text


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_signed_extreme_across_segments_and_missing_sentinel(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    data = torch.zeros((5, 32768), device="cuda")
    data[1, -1] = 1
    data[2, 8191:8193] = 1
    data[3, 0] = 1
    data[4, 16384] = 1
    first = torch.empty(5, dtype=torch.int64, device="cuda")
    total = torch.empty(5, dtype=torch.float32, device="cuda")
    for enabled in (False, True):
        cfg = {"nodes": {"block": {"optimizations": {
            "levels/execution/block::narrow-extrema": enabled}}}}
        kernel = I.jit(first_positive, backend=target, configuration=cfg)
        for pad in (0, (1 << 31) - 32768):
            kernel(data, first, total, pad)
            assert first.tolist() == [32768 + pad, 32767, 8191, 0, 16384]
            assert total.tolist() == [0., 1., 2., 1., 1.]
