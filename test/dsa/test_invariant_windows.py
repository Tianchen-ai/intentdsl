"""Private windows may follow WRAM filter lifetime only on fixed coordinates."""
import json

import pytest
import intentdsl as I
from compiler_profiles import specialize
from examples import mamba_chunk_scan, mamba_chunk_state, seeded_chunk_scan


def lower(length=128, alias=False, pitch=1):
    shapes = [(1, 2, 2, 64, 64), (1, length, 8, 64),
              (1, 8, 2, 64), (1, 8, 2, 64),
              (1, length, 2, 64), (1, 2, 8, 64, 64),
              (8,), (1, length, 8, 64)]
    cc, source = specialize("bangc", mamba_chunk_scan, shapes)
    opts = cc.configuration["exits"]["bangc"]["options"]
    if alias:
        opts["arguments"][2]["alias_group"] = 7
    opts["arguments"][2]["strides"] = [pitch * s for s in (1024, 128, 64, 1)]
    with cc.derive({"exits": {"bangc": {"options": opts}}}) as c:
        ir = c.compile(source, exit="bangc", through="dsa@supplied", text=True)
        code = json.loads(c.compile(ir, exit="bangc", after="dsa@supplied"))["source"]
    return ir, code.split("__mlu_global__", 1)[1]


@pytest.mark.parametrize("pitch", [1, 2])
def test_distinguish_fixed_windows_from_moving_inputs(pitch):
    ir, code = lower(pitch=pitch)
    assert b"dsa.shared_filter_rows = 64" in ir
    _, prelude, body = code.split("for (long long", 2)
    # Both state strips are loaded once. The scalar point in one of them
    # must reuse the same local window, including the first row.
    assert prelude.count("sizeof(float), GDRAM2NRAM") == 3
    assert "sizeof(float), GDRAM2NRAM" not in body
    assert b"memref.load %arg3" not in ir
    assert "sizeof(unsigned short), GDRAM2NRAM" in body
    assert "__bang_conv(" in body


@pytest.mark.parametrize("options", [dict(length=127), dict(alias=True)])
def test_no_invariant_group_over_ragged_or_aliased_filter(options):
    ir, _ = lower(**options)
    assert b"dsa.shared_filter_rows" not in ir


def test_device_endpoint_and_inner_read_share_fp32_decay():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires MLU")
    # Select each time step independently. A different endpoint or a
    # missing FP16 rounding point changes the corresponding output row.
    basis = torch.full((1, 128, 1, 8), .75, dtype=torch.float16)
    x = torch.eye(64).half().repeat(2, 1).reshape(1, 128, 1, 64)
    dt = torch.linspace(.11, .91, 128).reshape(1, 1, 2, 64)
    decay = torch.zeros_like(dt)
    decay[0, 0, :, -1] = torch.tensor([-.25, -.5])
    output = torch.empty((1, 2, 1, 64, 8), device="mlu")
    I.jit(mamba_chunk_state, backend="bangc")(
        basis.mlu(), x.mlu(), dt.mlu(), decay.mlu(), output)
    coeff = dt * (decay[..., -1:] - decay).clamp_max(0).exp()
    expected = (.75 * coeff).half().float().transpose(1, 2).unsqueeze(-1)
    torch.testing.assert_close(output.cpu(), expected.expand(output.shape),
                               atol=0, rtol=0)


@pytest.mark.parametrize("pitch", [1, 2])
def test_device_independent_state_windows_and_row_points(pitch):
    compare_state_windows(mamba_chunk_scan, pitch)


@pytest.mark.parametrize("pitch", [1, 2])
def test_device_explicit_product_initializer(pitch):
    compare_state_windows(seeded_chunk_scan, pitch)


def compare_state_windows(author, pitch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires MLU")
    generator = torch.Generator().manual_seed(582)
    def sample(*shape):
        return (torch.randint(-2, 3, shape, generator=generator) / 8).bfloat16()

    cb = sample(1, 2, 2, 64, 64)
    x = sample(1, 128, 8, 64)
    dt = sample(1, 8, 2, 64 * pitch).float()
    decay = sample(1, 8, 2, 64).float()
    basis = sample(1, 128, 2, 64)
    previous = sample(1, 2, 8, 64, 64).float()
    residual = sample(8).float()
    device = [t.to("mlu") for t in (cb, x, dt, decay, basis, previous, residual)]
    device[2] = device[2][..., ::pitch]
    actual = I.jit(author, backend="bangc")(*device).cpu()

    a = decay.transpose(1, 2)
    coeff = cb.float().repeat_interleave(4, dim=2)
    weight = coeff * (a.unsqueeze(-1) - a.unsqueeze(-2)).clamp_max(0).exp()
    weight = (weight * dt[..., ::pitch].transpose(1, 2).unsqueeze(-2)).tril()
    inputs = x.reshape(1, 2, 64, 8, 64).transpose(2, 3).float()
    matrix = basis.reshape(1, 2, 64, 2, 64).transpose(2, 3).float()
    prior = matrix.repeat_interleave(4, dim=2) @ previous.transpose(-1, -2)
    value = prior * a.exp().unsqueeze(-1) + weight.bfloat16().float() @ inputs
    expected = (value + inputs * residual[:, None, None]).transpose(2, 3)
    torch.testing.assert_close(actual, expected.reshape_as(x).bfloat16(),
                               atol=2**-9, rtol=2**-7)
