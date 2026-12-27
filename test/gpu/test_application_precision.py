"""The precision applied to each RHS is an explicit choice in the author."""

import json

import intentdsl as I
import pytest

from examples.recurrences.delta import chunk_gated_delta, delta_prepare
from compiler_profiles import profile, specialize


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("sm", [90, 120])
def test_only_the_two_completed_rhs_products_use_the_application_type(target, sm):
    x = (2, 2048, 8, 128)
    w = (32, 2, 8, 64, 128)
    args = [x, x, x, x[:-1], x[:-1], w, w, w, (*w[:-1], 64), w, w[:3], None]
    dims = dict(B=2, H=8, T=2048, K=128, V=128, C=32, S=64)
    cc, _ = specialize(target, delta_prepare, args)
    with cc.derive(profile(target, sm)) as c:
        default = I.canonical_ir(delta_prepare, dimensions=dims)
        default_src = json.loads(c.compile_runtime(default, exit=target)[0])["source"]
        for narrow in (False, True):
            ir = I.canonical_ir(delta_prepare, dimensions=dims, bf16_application=narrow)
            formed = c.compile(ir, exit=target, through="block@formed", text=True)
            products = [line for line in formed.splitlines() if b'"block.tile_dot"' in line]
            assert len(products) == 34
            assert all(b"bf16" not in row for row in products[2:-2])
            assert all((b"bf16" in row) == narrow for row in products[-2:])
            assert all(b"xf32>" in row.split(b"->")[-1] for row in products)
            if target == "triton" and not narrow:
                for row in products[-2:]:
                    assert b"(tensor<64x64xf32>, tensor<64x8xf32>) -> tensor<64x8xf32>" in row
                stage = c.compile(ir, exit=target, through="triton@callable", text=True)
                reads = [line for line in stage.splitlines() if b'"triton_src.tile_dot"' in line]
                assert all(b'input_precision = "ieee"' in line for line in reads[-2:])
                stale = stage.replace(reads[-1], reads[-1].replace(b'"ieee"', b'"tf32"'))
                with pytest.raises(ValueError):
                    c.compile(stale, exit=target, after="triton@callable")
            src = json.loads(c.compile_runtime(ir, exit=target)[0])["source"]
            assert (src != default_src) == narrow
            other = I.canonical_ir(delta_prepare, dimensions=dims, bf16_application=narrow, beta_first=True)
            alternate = c.compile(other, exit=target, through="block@formed", text=True)
            assert alternate != formed
            assert [x.partition(b" : ")[2].split(b" loc(")[0] for x in products] == [
                x.partition(b" : ")[2].split(b" loc(")[0]
                for x in alternate.splitlines() if b'"block.tile_dot"' in x
            ]
    for option in ("bf16_application", "beta_first"):
        assert chunk_gated_delta.signature.parameters[option].default is False


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("narrow", [False, True])
@pytest.mark.parametrize("beta_first", [False, True])
def test_inversion_before_applying_the_rounded_panels(target, narrow, beta_first):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    # A single nonzero subdiagonal has magnitude > 1. Its inverse is
    # I - L exactly. Rounding neither side, the inverse only, the RHS
    # only, or both sides gives four distinct BF16 answers on each RHS.
    def column(left, right):
        panel = torch.zeros((1, 64, 1, 128), device="cuda", dtype=torch.bfloat16)
        panel[0, 0, 0, 0] = left
        panel[0, 1, 0, 0] = right
        return panel

    k = column(1.390625, 1.5390625)
    v = column(1.5234375, 1.3125)
    beta = column(.5, .8125)[..., 0].contiguous()
    q, gate = torch.zeros_like(k), torch.zeros_like(beta)
    shape = (1, 1, 1, 64, 128)
    w, u, query, keys = (torch.empty(shape, device=k.device, dtype=k.dtype) for _ in range(4))
    weight = torch.empty((*shape[:-1], 64), device=k.device, dtype=k.dtype)
    decay = torch.empty(shape[:3], device=k.device, dtype=torch.float32)
    I.jit(delta_prepare, backend=target)(
        q, k, v, gate, beta, w, u, query, weight, keys, decay, .125, narrow, beta_first,
    )
    inv = -k[0, 0, 0, 0].float() * k[0, 1, 0, 0].float() * beta[0, 1, 0].float()
    assert inv.item() < -1
    for x, actual in ((k, w), (v, u)):
        rhs = x.float() * beta.float().unsqueeze(-1)
        def second(cast_inverse, cast_rhs):
            a = inv.bfloat16().float() if cast_inverse else inv
            b = rhs.bfloat16().float() if cast_rhs else rhs
            return (b[:, 1] + a * b[:, 0]).bfloat16()
        assert len({second(i, j)[0, 0, 0].item() for i in (False, True) for j in (False, True)}) == 4
        expected = rhs.bfloat16()
        expected[:, 1] = second(narrow, narrow)
        torch.testing.assert_close(actual[0].transpose(1, 2), expected, rtol=0, atol=0)
