"""The reduced-weight exponential flushes its subnormal outputs."""

import os
import shutil
import intentdsl as I
import pytest
from rvv_support import require_rvv
import examples
from intentdsl.native import Compiler
from conftest import resolve_compiler_library


@I.kernel
def pointwise_exp(x: I.In[I.f32, ("N",)], out: I.Out[I.f32, ("N",)]):
    out[:] = I.exp(x[:])


@I.kernel
def pointwise_exp2(x: I.In[I.f32, ("N",)], out: I.Out[I.f32, ("N",)]):
    out[:] = I.exp2(x[:])


@I.kernel
def narrow_rows(x: I.In[I.bf16, ("R", "N")], out: I.Out[I.bf16, ("R", "N")]):
    for r in I.parallel(x.dim(0)):
        out[r, :] = I.cast(I.exp(I.cast(x[r, :], I.f32)), I.bf16)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_narrow_row_exponential_keeps_packet_order_and_rounded_bits():
    import json
    import numpy as np
    torch = pytest.importorskip("torch")

    # Spread every BF16 encoding across the low and high halves. Include
    # inf, signed zero, signalling NaNs and the finite overflow boundary.
    bits = np.random.default_rng(95).permutation(65536).astype(np.uint16)
    x = torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).reshape(256, 256)
    kernel = I.jit(narrow_rows, backend="mojo")
    with kernel.compilation_target(x) as cc:
        opts = cc.configuration["exits"]["mojo"]["options"]
        if opts["vector_bits"] == 512:
            code = json.loads(cc.compile(I.canonical_ir(narrow_rows), exit="mojo"))["source"]
            assert "intent_expf_u10" in code and "unsafe_load[width=32]" in code
    actual = kernel(x)
    wide = I.jit(pointwise_exp, backend="mojo")(x.float().reshape(-1))
    reference = wide.reshape(x.shape).bfloat16()
    valid = ~torch.isnan(reference)
    assert torch.equal(torch.isnan(actual), ~valid)
    assert torch.equal(actual.view(torch.int16)[valid], reference.view(torch.int16)[valid])


@pytest.mark.parametrize(
    "denormal, reduced", [(None, False), ("ieee", False), ("preserve-sign", True)]
)
def test_weight_exp_requires_ftz(denormal, reduced):
    q = dict(shape=[2, 32, 2048, 128], strides=[8388608, 262144, 128, 1])
    kv = dict(shape=[2, 8, 2048, 128], strides=[2097152, 262144, 128, 1])
    options = dict(
        arch="x86_64",
        vector_bits=512,
        vector_registers=32,
        workers=8,
        amx_bf16=True,
        onednn_runtime=True,
        calibration="x86",
        arguments=[dict(a, alias_group=i) for i, a in enumerate([q, kv, kv, q])] + [None],
    )
    if denormal:
        options["denormal_fp_math"] = denormal
    with (
        Compiler(resolve_compiler_library()) as base,
        base.derive({"exits": {"mojo": {"options": options}}}) as cc,
    ):
        source = I.canonical_ir(examples.attention_unscaled_max_approximate_exp)
        ir = cc.compile(source, exit="mojo", through="cpu@tasked", text=True)
        assert (b"fexp_u20" in ir.split(b'"cpu.owner_space"', 1)[-1]) == reduced


@pytest.mark.parametrize("backend", ["rvv", "mojo"])
def test_reduced_weight_exp_executes(backend):
    torch = pytest.importorskip("torch")
    if backend == "rvv":
        require_rvv()
    elif not shutil.which(os.environ.get("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    lib = resolve_compiler_library()
    kernel = I.jit(examples.attention_unscaled_max_approximate_exp,
                   backend=backend, library=lib, denormal_fp_math="preserve-sign")
    q = torch.ones((1, 2, 4, 1), dtype=torch.bfloat16)
    k = torch.tensor([0, -1, -87, -100], dtype=torch.bfloat16).reshape(1, 1, 4, 1)
    v = torch.eye(4, dtype=torch.bfloat16).reshape(1, 1, 4, 4)
    actual = kernel.run(q, k, v, 1.0)
    scores = (q.float() @ k.float().transpose(-1, -2)).masked_fill(
        torch.ones((4, 4), dtype=torch.bool).triu(1), -torch.inf)
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    weights[weights < torch.finfo(torch.float32).tiny] = 0
    expected = (weights.bfloat16().float() / weights.sum(-1, keepdim=True)).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0.008)


def test_native_ieee_exp_subnormal():
    import numpy as np

    require_rvv()
    x = np.array([-87.0, -88.0, -90.0, -100.0, -103.0, -104.0], dtype="f")
    y = I.jit(pointwise_exp, backend="rvv", library=resolve_compiler_library()).run(x)
    ref = np.exp(x.astype("d")).astype("f")
    np.testing.assert_array_equal(y == 0, ref == 0)
    np.testing.assert_array_max_ulp(y, ref, 1)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fn", [pointwise_exp, pointwise_exp2])
def test_mojo_exp_scaled_packets_and_remainder(fn):
    import numpy as np

    # Probe both sides of range reduction transitions and the endpoints of
    # normal, subnormal and finite results. Repeat off a packet boundary.
    q = np.arange(-151, 130, dtype=np.float64)
    t = ((q + 0.5) * (np.log(2.) if fn is pointwise_exp else 1.)).astype("f")
    edge = np.array([-np.inf, -151, -150, -149, -127, -126, -105, -104, -103, -100, -90, -88, -87,
                     -0., 0., 88, 89, 100, 127, 128, 129, np.inf, np.nan], dtype="f")
    row = np.concatenate([np.nextafter(t, -np.float32(np.inf)), t,
                          np.nextafter(t, np.float32(np.inf)), edge])
    x = np.concatenate([np.tile(row, 4), edge])
    kernel = I.jit(fn, backend="mojo", library=resolve_compiler_library())
    y = kernel(x)
    with np.errstate(over="ignore", under="ignore"):
        exact = np.exp if fn is pointwise_exp else np.exp2
        ref = exact(x.astype("d")).astype("f")
    for check in (np.isnan, np.isinf, np.signbit):
        np.testing.assert_array_equal(check(y), check(ref))
    np.testing.assert_array_equal(y == 0, ref == 0)
    finite = np.isfinite(ref)
    np.testing.assert_array_max_ulp(y[finite], ref[finite], 1)
