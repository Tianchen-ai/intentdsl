"""BF16 stores use RNE for normal, exceptional and subnormal lanes."""
import json
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import specialize


@I.kernel
def publish(x: I.In[I.f32, ("M", "N")], out: I.Out[I.bf16, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        out[row, :] = I.cast(x[row, :], I.bf16)


@I.kernel
def packed(x: I.In[I.bf16, ("M", "N")], out: I.Out[I.bf16, ("M", "N")], scale: I.f32):
    for row in I.parallel(x.dim(0)):
        out[row, :] = I.cast(I.cast(x[row, :], I.f32) * scale, I.bf16)


def profile(fast, available=True):
    return {"exits": {"mojo": {"options": dict(
        vector_bits=512, vector_registers=32, calibration="x86", workers=8,
        avx512_bf16=available, native_bf16_round=fast)}}}


def test_physical_conversion_binding_and_replay():
    cc, src = specialize("mojo", publish, [(7, 512)] * 2)
    with cc.derive(profile(True)) as fast, cc.derive(profile(False)) as plain, (
        cc.derive(profile(True, False))
    ) as absent:
        ready = fast.compile(src, exit="mojo", through="mojo@realized", text=True)
        assert b'exits/mojo::round-bf16-guarded' in ready
        code = json.loads(fast.compile(src, exit="mojo"))["source"]
        assert "llvm.x86.avx512bf16.cvtne" in code
        for slower in (plain, absent):
            assert "llvm.x86.avx512bf16.cvtne" not in json.loads(
                slower.compile(src, exit="mojo"))["source"]
            with pytest.raises(I.CompilationError, match="BF16 conversion|round-bf16-guarded"):
                slower.compile(ready, exit="mojo", after="mojo@realized")
        damaged = ready.replace(b"width = 16 : i64", b"width = 32 : i64")
        assert damaged != ready
        with pytest.raises(I.CompilationError, match="BF16 conversion width"):
            fast.compile(damaged, exit="mojo", after="mojo@realized")


def test_projected_owner_packets_keep_rank_and_width():
    from examples import attention
    shape = (1, 2, 4, 8)
    cc, _ = specialize("mojo", attention, [shape] * 4 + [None])
    with cc.derive(profile(True)) as c:
        src = I.canonical_ir(attention, dimensions={"Element": "bf16", "*B": (1,),
                                                   "HQ": 2, "HK": 2, "Q": 4, "K": 4,
                                                   "D": 8, "DV": 8})
        ir = c.compile(src, exit="mojo", through="mojo@realized", text=True)
        assert b"mojo_row.epilogue_round_bf16" in ir
        assert b"tensor<8xf32>) -> tensor<8xbf16>" in ir
        assert c.compile(ir, exit="mojo", after="mojo@realized")


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fast", [False, True])
def test_all_bf16_bins_both_sides_of_halfway_and_nan_payloads(fast):
    torch = pytest.importorskip("torch")
    # Adjacent values share a top word, so normal packets cannot all take
    # the exceptional fallback. Also mix them to exercise the guard.
    high = np.arange(65536, dtype=np.uint32)
    low = np.array([0, 1, 0x7fff, 0x8000, 0x8001, 0xffff], dtype=np.uint32)
    bits = (high[:, None] << 16) | low[None, :]
    bits = np.concatenate((bits.ravel(), bits.T.ravel(), bits[:3].ravel()))
    top = bits >> 16
    expected = np.where((bits & 0x7fffffff) > 0x7f800000, top | 0x40,
                        (bits + 0x7fff + (top & 1)) >> 16).astype(np.uint16)
    x = torch.from_numpy(bits.view(np.float32).reshape(3, -1))
    kernel = I.jit(publish, backend="mojo",
                   configuration={"exits": {"mojo": {"options": {"native_bf16_round": fast}}}})
    with kernel.compilation_target(x) as compiler:
        options = compiler.configuration["exits"]["mojo"]["options"]
        if fast and not (options.get("avx512_bf16") and options["vector_bits"] == 512):
            pytest.skip("AVX-512 BF16 unavailable")
        program = json.loads(compiler.compile(I.canonical_ir(publish), exit="mojo"))
        assert ("llvm.x86.avx512bf16.cvtne" in program["source"]) == fast
    actual = kernel(x).view(torch.int16).numpy().view(np.uint16).ravel()
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_two_packet_order_and_near_zero_values():
    torch = pytest.importorskip("torch")
    high = np.arange(1 << 16, dtype=np.uint16).reshape(128, 512)
    x = torch.from_numpy(high.view(np.int16)).view(torch.bfloat16)
    kernel = I.jit(packed, backend="mojo")
    with kernel.compilation_target(x, 1.5) as cc:
        opts = cc.configuration["exits"]["mojo"]["options"]
        if not (opts.get("avx512_bf16") and opts.get("vector_bits") == 512):
            pytest.skip("AVX-512 BF16 unavailable")
        code = json.loads(cc.compile(I.canonical_ir(packed), exit="mojo"))["source"]
        assert "round_bf16_guarded[32]" in code
    actual = kernel(x, 1.5).view(torch.int16).numpy().view(np.uint16)
    with np.errstate(over="ignore", invalid="ignore"):
        exact = (high.astype(np.uint32) << 16).view(np.float32) * np.float32(1.5)
    bits = exact.view(np.uint32)
    expected = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    mask = ~np.isnan(exact)
    np.testing.assert_array_equal(actual[mask], expected[mask])
    assert ((actual[~mask] & 0x7fc0) == 0x7fc0).all()
