"""The generated expression and its resource bounds determine what survives a sweep."""
import os
import shutil
import pytest

import intentdsl as I
from examples.reductions.ops import softmax, softmax_reciprocal, softmax_row_scale
from test_segmented_programs import specialize


def test_row_scale_is_an_explicit_author_choice():
    def division(kernel):
        ir = I.canonical_ir(kernel, dimensions={"Element": "f16", "*M": (17,), "N": 4093})
        lines = [line for line in ir.splitlines() if b'opcode = "fdiv"' in line]
        assert len(lines) == 1 and b"approximate" not in lines[0]
        return lines[0]
    assert b"-> tensor<17x4093xf32>" in division(softmax)
    assert b"-> tensor<17xf32>" in division(softmax_row_scale)


@I.kernel
def normalize_weights(x: I.In[I.f16, ("M", "N")], y: I.Out[I.f16, ("M", "N")],
                      share: I.Constexpr[I.bool]):
    w = I.cast(x[:, :], I.f32)
    total = I.sum(w, axis=1, acc=I.f32)
    if share:
        scale = I.f32(1) / total
        y[:, :] = I.cast(w * scale[:, None], I.f16)
    else:
        y[:, :] = I.cast(w / total[:, None], I.f16)


@pytest.fixture(params=["mojo", "rvv", "triton", "cutile", "bangc"])
def row_target(request):
    backend = request.param
    torch = pytest.importorskip("torch")
    if backend == "rvv":
        from rvv_support import require_rvv
        require_rvv()
        device = "cpu"
    elif backend == "mojo":
        if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
            pytest.skip("requires Mojo")
        device = "cpu"
    elif backend == "bangc":
        pytest.importorskip("torch_mlu")
        if not torch.mlu.is_available():
            pytest.skip("requires MLU")
        device = "mlu"
    else:
        pytest.importorskip("triton" if backend == "triton" else "cuda.tile")
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        device = "cuda"
    return torch, backend, device


@pytest.mark.parametrize("width", [4096, 4093])
def test_divisor_sharing_can_change_the_stored_half(row_target, width):
    torch, backend, device = row_target
    # Both operands and their sum are exact. At 97/3439 only the final
    # division versus reciprocal-multiply can account for the one-bit gap.
    data = torch.zeros((17, width), dtype=torch.float16)
    data[:, 0], data[:, -1] = 97 / 4096, 3342 / 4096
    x = data.to(device)
    for share, bits in ((False, 10041), (True, 10040)):
        result = I.jit(normalize_weights, backend=backend)(x, share).cpu()
        assert torch.all(result[:, 0].view(torch.int16) == bits)
        assert not torch.count_nonzero(result[:, 1:-1])
        assert torch.equal(result[:, -1], torch.full_like(result[:, -1], 3342 / 3439))


def test_softmax_row_scale_handles_partial_rows_and_nonfinite_logits(row_target):
    torch, backend, device = row_target
    data = torch.randn(17, 4093, generator=torch.Generator().manual_seed(31)).half()
    data[0] = -torch.inf
    data[1, -1] = torch.inf
    data[2, 17] = torch.nan
    data[3, 1::2] = -torch.inf
    data[4, -1] = 65504.
    result = I.jit(softmax_row_scale, backend=backend)(data.to(device)).cpu()
    torch.testing.assert_close(result, data.double().softmax(-1).half(),
                               rtol=1e-3, atol=2**-24, equal_nan=True)


def lower(width, capacity=2097152, stride=1):
    base, src = specialize("mojo", softmax, [(4, width)] * 2)
    opts = base.configuration["exits"]["mojo"]["options"]
    opts.update(l1_cache_bytes=49152, l2_cache_bytes=capacity, workers=4)
    opts["arguments"][0]["strides"] = [width * stride, stride]
    with base.derive({"exits": {"mojo": {"options": opts}}}) as cc:
        return cc.compile(src, exit="mojo", through="cpu@buffers", text=True)


@pytest.mark.parametrize("width", [8192, 8193, 32768])
def test_one_exponential_stream_with_budget(width):
    ir = lower(width)
    assert ir.count(b"memref.alloca(") == 1
    assert ir.count(b"math.exp ") == 1
    assert f"cpu.row_workspace_bytes = {width * 4}".encode() in ir


def test_capacity_and_contiguity_are_obligations():
    short_cache = lower(32768, 131072)
    strided = lower(32768, stride=2)
    for ir in (short_cache, strided):
        assert b"cpu.row_workspace_bytes" not in ir and b"memref.alloca(" not in ir
    assert short_cache.count(b"math.exp ") == 2
    # The strided variant uses an online triple, followed by writeback.
    assert b"(f32, f32, i1)" in strided and strided.count(b"math.exp ") == 3


@I.kernel
def weighted_projection(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        v = x[r, :]
        origin = I.reduce(v, axis=0, combine=I.max_num, init=-I.inf)
        weight = I.exp(v - origin)
        y[r, :] = weight * I.sum(weight, axis=0)


def destination_option(enabled):
    return {"nodes": {"cpu": {"optimizations": {
        "levels/execution/cpu::reuse-row-destination": enabled}}}}


@pytest.mark.parametrize("fn", [softmax_reciprocal, weighted_projection])
@pytest.mark.parametrize("n,pad,alias,enabled,expected", [
    (8192, 0, False, True, True), (8193, 0, False, True, True),
    (8192, 0, False, False, False), (8192, 0, True, True, False),
    (8192, 1, False, True, False), (1024, 0, False, True, False),
])
def test_replay_requires_a_complete_disjoint_destination(fn, n, pad, alias, enabled, expected):
    base, src = specialize("mojo", fn, [(4, n)] * 2)
    opts = base.configuration["exits"]["mojo"]["options"]
    opts.update(vector_bits=512, vector_registers=32, l1_cache_bytes=49152,
                l2_cache_bytes=2097152, workers=4)
    opts["arguments"][1]["strides"] = [n + pad, 1]
    if alias:
        opts["arguments"][1]["alias_group"] = opts["arguments"][0]["alias_group"]
    cfg = destination_option(enabled)
    cfg["nodes"]["cpu"]["optimizations"]["levels/execution/cpu::schedule-mapped-sums"] = False
    cfg["exits"] = {"mojo": {"options": opts}}
    with base.derive(cfg) as cc:
        ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert (b"cpu.row_destination" in ir) == expected
    if expected:
        assert b"memref.alloca" not in ir and b"cpu.row_workspace_bytes" not in ir
        assert ir.count(b"math.exp ") == 1
        assert ir.count(b"vector.transfer_write") == 2
        assert ir.count(b"vector.transfer_read %arg1") == 1


@pytest.mark.parametrize("n,registers,packets", [(8192, 32, 4), (8192, 16, 2), (8208, 32, 1)])
@pytest.mark.parametrize("direct", [False, True])
def test_mapped_sums_schedule_only_complete_leaves(n, registers, packets, direct):
    base, src = specialize("mojo", softmax_reciprocal, [(4, n)] * 2)
    cfg = destination_option(direct)
    cfg["exits"] = {"mojo": {"options": dict(
        vector_bits=512, vector_registers=registers, workers=4,
        l1_cache_bytes=49152, l2_cache_bytes=2097152)}}
    with base.derive(cfg) as cc:
        ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert (b"cpu.row_destination" in ir) == direct
    assert (b"cpu.map_packets" in ir) == (packets > 1)
    assert ir.count(b"math.exp ") == packets
    assert ir.count(b"vector.transfer_write") == packets + 1


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fn", [softmax_reciprocal, weighted_projection])
def test_replayed_output_has_identical_rounding_and_no_stale_lanes(fn):
    torch = pytest.importorskip("torch")
    a = I.jit(fn, backend="mojo", configuration=destination_option(False))
    b = I.jit(fn, backend="mojo", configuration=destination_option(True))
    cfg = destination_option(False)
    cfg["nodes"]["cpu"]["optimizations"]["levels/execution/cpu::schedule-mapped-sums"] = False
    c = I.jit(fn, backend="mojo", configuration=cfg)
    for width in (8192, 8193):
        x = torch.randn(17, width, generator=torch.Generator().manual_seed(122))
        x[0] = -torch.inf
        x[1, -1] = 103.
        x[2, -9] = torch.nan
        x[3, 0] = torch.inf
        x[4, 1::2] = -0.
        ref, got = a(x), b(x)
        assert torch.equal(ref.view(torch.int32), got.view(torch.int32))
        assert torch.equal(ref.view(torch.int32), c(x).view(torch.int32))
        if fn is softmax_reciprocal:
            torch.testing.assert_close(got, x.double().softmax(-1).float(), equal_nan=True,
                                       atol=2e-7, rtol=2e-6)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("dtype,width", [("float16", 8193), ("bfloat16", 32768)])
def test_row_retention_preserves_extremes_and_unordered_values(dtype, width):
    torch = pytest.importorskip("torch")
    x = torch.randn(9, width, generator=torch.Generator().manual_seed(713)).to(getattr(torch, dtype))
    x[0, -1] = 50.
    x[1, 13] = torch.nan
    x[2, -3] = -torch.inf
    x[3, :] = -torch.inf
    x[4, 7] = torch.inf
    x[5, 1::2] = -100.
    y = I.jit(softmax, backend="mojo")(x)
    expected = x.float().softmax(-1).to(x.dtype)
    torch.testing.assert_close(y, expected, equal_nan=True, atol=2.e-6, rtol=torch.finfo(x.dtype).eps)
