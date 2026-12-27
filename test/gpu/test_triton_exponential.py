"""Ordinary and explicitly approximate exponentials must remain distinct."""
import json

import intentdsl as I
import pytest
from compiler_profiles import profile, specialize


@I.kernel
def exponentials(x: I.In[I.f32, ("M", "N")], a: I.Out[I.f32, ("M", "N")],
                 b: I.Out[I.f32, ("M", "N")]):
    for r in I.parallel(x.dim(0)):
        a[r, :] = I.exp(x[r, :])
        b[r, :] = I.exp(x[r, :], approximate=True)


@pytest.mark.parametrize("sm", [90, 120])
def test_only_afn_allows_a_scaled_power(sm):
    compiler, ir = specialize("triton", exponentials, [(8, 1024)] * 3)
    with compiler.derive(profile("triton", sm)) as c:
        src = json.loads(c.compile_runtime(ir, exit="triton")[0])["source"]
    assert "libdevice.exp(" in src
    assert "tl.exp2(" in src
    assert "tl.exp(" not in src


def test_exp_large_exponents_and_special_inputs():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    x = torch.linspace(-103., 88., 1 << 20, device="cuda").view(-1, 1024)
    x[0, :8] = torch.tensor([0., -0., -float("inf"), float("inf"), float("nan"),
                             85.95011138916016, -78.65604400634766, -104.], device="cuda")
    ordinary, fast = I.jit(exponentials, backend="triton").run(x)
    # Check against the real value, using the spacing in its true binade.
    # This is a sampled accuracy test, not a proof for every binary32 value.
    ref = x.double().exp()
    torch.testing.assert_close(ordinary[0, :5].double(), ref[0, :5], equal_nan=True,
                               atol=0, rtol=0)
    finite = ref.isfinite()
    _, exponent = torch.frexp(ref[finite])
    spacing = torch.ldexp(torch.ones_like(exponent, dtype=torch.float64),
                          (exponent - 24).clamp_min(-149))
    assert ((ordinary[finite].double() - ref[finite]).abs() / spacing).max().item() <= 2.
    assert fast[0, 0] == 1. and fast[0, 2] == 0.
