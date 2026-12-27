"""An imported row statistic must dominate its projected uses."""
import intentdsl as I
import pytest

from examples.attention.context import sink_partials
from examples.attention.layouts import sparse_decode_parts
from test_segmented_programs import specialize


def formed(target, kernel, shapes, **dims):
    compiler, _ = specialize(target, kernel, shapes)
    ir = I.canonical_ir(kernel, dimensions=dims)
    stage = "cpu@formed" if target == "mojo" else "block@formed"
    return compiler.compile(ir, exit=target, through=stage, text=True)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_unit_row_broadcast_reuses_sink_peak(target):
    q, cache = (32, 32, 128), (32, 8192, 8, 128)
    source = formed(target, sink_partials,
                    [q, cache, cache, (32,), (1,), (32, 32, 32), (32, 32, 32, 128), None],
                    B=32, HQ=32, HK=8, K=8192, D=128, V=128, S=32)
    assert source.count(b"arith.maxnumf") == 1
    assert source.count(b"scf.for") <= 2


@pytest.mark.parametrize("target", ["mojo", "triton", "cutile"])
def test_unit_row_broadcast_reuses_indexed_peak(target):
    q, cache = (8, 32, 128), (8, 8192, 8, 128)
    source = formed(target, sparse_decode_parts,
                    [q, cache, cache, (8, 8, 128), (8,), (5,), (8, 32, 4), (8, 32, 4, 128), None],
                    B=8, HQ=32, HK=8, K=8192, D=128, V=128, P=128, S=4, S1=5)
    assert source.count(b"arith.maxnumf") == 1
    assert source.count(b"scf.for") <= 7
    if target == "mojo":
        assert source.count(b"scf.for") == 3
        assert source.count(b'"cpu.lane_sum"') == 3
        assert b'"cpu.slice_write"' in source


def test_sparse_projection_skips_invalid_rows():
    import shutil

    if not shutil.which("mojo"):
        pytest.skip("requires Mojo")
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(517)
    q = torch.randn((2, 6, 32), dtype=torch.float16, generator=rng)
    k = torch.randn((2, 37, 2, 32), dtype=q.dtype, generator=rng)
    v = torch.randn((2, 37, 2, 48), dtype=q.dtype, generator=rng)
    ids = torch.tensor([[[2, 4, 1, -1, 0, 3], [-1, 2, 3, 0, 1, 7]],
                        [[3, 2, 1, 0, 2, 7], [4, 0, 1, 2, 3, 0]]], dtype=torch.int32)
    lengths = torch.tensor([35, 26], dtype=torch.int32)
    cuts = torch.tensor([0, 1, 3, 6], dtype=torch.int32)
    for b, length in enumerate(lengths):
        k[b, length:] = float("nan")
        v[b, length:] = float("inf")
    logs, parts = torch.empty((2, 6, 3)), torch.empty((2, 6, 3, 48))
    I.jit(sparse_decode_parts, backend="mojo")(
        q, k, v, ids, lengths, cuts, 0.125, 8, outputs=(logs, parts))
    for b in range(2):
        for h in range(6):
            kv = h // 3
            for split, blocks in enumerate(ids[b, kv].split([1, 2, 3])):
                indices = (blocks[:, None] * 8 + torch.arange(8)).flatten()
                valid = indices[(indices >= 0) & (indices < lengths[b])]
                if not valid.numel():
                    assert logs[b, h, split].isneginf()
                    assert (parts[b, h, split] == 0.).all()
                    continue
                scores = k[b, valid, kv].float() @ q[b, h].float() * .125
                weights = (scores - scores.max()).exp()
                expected = weights.half().float() @ v[b, valid, kv].float() / weights.sum()
                log = scores.logsumexp(0) / torch.tensor(2.).log()
                torch.testing.assert_close(logs[b, h, split], log, atol=2.e-5, rtol=2.e-5)
                torch.testing.assert_close(parts[b, h, split], expected, atol=5.e-4, rtol=.002)


def test_cpu_guarded_projection_respects_strict_and_aliasing():
    import math

    q, cache = (8, 32, 128), (8, 8192, 8, 128)
    shapes = [q, cache, cache, (8, 8, 128), (8,), (5,), (8, 32, 4), (8, 32, 4, 128), None]
    cc, _ = specialize("mojo", sparse_decode_parts, shapes)
    ir = I.canonical_ir(sparse_decode_parts, dimensions=dict(
        B=8, HQ=32, HK=8, D=128, V=128, K=8192, S=4, S1=5, P=128))
    strict = ir.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
    original = cc.compile(strict, exit="mojo", through="cpu@formed", text=True)
    assert b'"cpu.lane_sum"' not in original and b'"cpu.slice_write"' not in original
    args = [None if s is None else dict(shape=list(s), alias_group=2 if i == 7 else i,
             strides=[math.prod(s[j + 1:]) for j in range(len(s))]) for i, s in enumerate(shapes)]
    with cc.derive({"exits": {"mojo": {"options": {"arguments": args}}}}) as shared:
        lowered = shared.compile(ir, exit="mojo", through="cpu@formed", text=True)
        assert b'"cpu.slice_write"' not in lowered
