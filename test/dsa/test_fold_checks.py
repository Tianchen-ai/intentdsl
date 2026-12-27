"""Numerical contracts across the MTP-372 fast and exceptional paths."""
import pytest
import intentdsl as I
from compiler_profiles import specialize


@I.kernel
def row_exponential(x: I.In[I.f32, ("M", "N")],
                    out: I.Out[I.f32, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        out[row, :] = I.exp(x[row, :])


@I.kernel
def row_binary_exponential(x: I.In[I.f32, ("M", "N")],
                           out: I.Out[I.f32, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        out[row, :] = I.exp2(x[row, :])


@I.kernel
def row_divide(x: I.In[I.f32, ("M", "N")],
               out: I.Out[I.f32, ("M", "N")], divisor: I.f32):
    for row in I.parallel(x.dim(0)):
        out[row, :] = x[row, :] / divisor


def test_strict_maps_retain_the_floating_point_implementation():
    shapes = [(64, 4096)] * 2
    cc, source = specialize("bangc", row_exponential, shapes)
    code = cc.compile(source, exit="bangc")
    assert b".lt(%[limit]), .mul(0x3f800000)" in code
    assert b"exp_chunk512_full_ieee" in code
    cc, source = specialize("bangc", row_divide, shapes + [None])
    code = cc.compile(source, exit="bangc")
    assert b".lt(%[span]), .mul([%[equal]])" in code
    assert b"__cn_scalar_div_f32_rn" in code


def device():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires MLU")
    return torch


def test_exp_panel_every_guarded_binary32_magnitude():
    """Check separately rounded MTP-372 stages before any half conversion."""
    torch = device()
    import numpy as np

    fn = I.jit(row_exponential, backend="bangc")
    # Below 2^-30 the centered residual is constant on either side of
    # zero. Sweep both signs and include the change of algorithm at 16.
    first, stop = (int(np.float32(x).view(np.uint32)) for x in (2.**-30, 87.335))
    block = 512 * 8192
    for sign in (0, 1 << 31):
        for start in range(first, stop, block):
            size = min(stop - start, block)
            bits = np.arange(start, start + block, dtype=np.uint32)
            bits[size:] = 0
            x = (bits | np.uint32(sign)).view(np.float32)
            actual = fn(torch.from_numpy(x.reshape(512, 8192)).to("mlu")).cpu().numpy().ravel()
            reference = np.exp(x.astype(np.float64))
            # Measure distance to the real value, including the small side
            # of a binade edge. Do not round the reference to float first.
            spacing = np.ldexp(1., np.frexp(reference)[1] - 24)
            assert np.max(np.abs(actual - reference) / spacing) < 1.


def test_centered_exp_keeps_ordinary_neighbors_bit_exact():
    torch = device()
    x = torch.linspace(-16., 16., 32 * 4096).reshape(32, 4096)
    x[:, :7] = torch.tensor([0., -0., -2.**-35, 2.**-35, -.006051875650882721,
                             -.00587391, -.016796372830867767])
    kernel = I.jit(row_exponential, backend="bangc")
    expected = kernel(x.mlu()).cpu()
    assert torch.equal(expected[:, :4], torch.ones_like(expected[:, :4]))
    x[:, -4:] = torch.tensor([-16.01, -torch.inf, torch.inf, torch.nan])
    mixed = kernel(x.mlu()).cpu()
    assert torch.equal(mixed[:, :-4], expected[:, :-4])
    assert not mixed[:, -3].count_nonzero()
    assert mixed[:, -2].isposinf().all() and mixed[:, -1].isnan().all()


@pytest.mark.parametrize("width", [256, 4096, 4093])
@pytest.mark.parametrize("fn", [row_exponential, row_binary_exponential])
def test_exp_range_and_specials(width, fn):
    torch = device()
    g = torch.Generator().manual_seed(972)
    binary = fn is row_binary_exponential
    span = 125. if binary else 87.
    x = (torch.rand((32, width), generator=g) * 2 - 1) * span
    edge = torch.tensor(126. if binary else 87.335, dtype=torch.float32)
    near = torch.nextafter(edge, torch.tensor(0.))
    x[0, :2] = torch.stack([near, -near])
    x[1, :2] = torch.stack([edge, -edge])
    x[2, 0] = -torch.nan
    x[3, -1] = torch.nan
    x[4, ::2] = -torch.inf
    x[5, 1::2] = torch.inf
    x[6, -2:] = torch.tensor([-100., -104.])
    x[7, 0] = -0.
    x[8, :5] = torch.tensor([-150., -149., -126., 88.75, 128.])
    x[9, :3] = torch.tensor([-0.49965468, -9.479695, 15.520305])
    x[10:] = (torch.rand((22, width), generator=g) * 2 - 1) * 16.
    real = x.double().exp2() if binary else x.double().exp()
    expected = real.float()
    actual = I.jit(fn, backend="bangc")(x.mlu()).cpu()
    assert torch.equal(actual.isnan(), expected.isnan())
    finite = expected.isfinite()
    assert torch.equal(actual.isinf(), expected.isinf())
    # Rounding the reference to binary32 first hides errors up to 1.5 ULP.
    truth = real[finite]
    exponent = torch.frexp(truth).exponent
    step = torch.ldexp(torch.ones_like(truth), (exponent - 24).clamp_min(-149))
    assert torch.all((actual[finite].double() - truth).abs() <= step)
    assert torch.all(actual[expected == 0] == 0)


@pytest.mark.parametrize("width", [256, 4096, 4093])
def test_sparse_and_dense_failed_certificates(width):
    torch = device()
    g = torch.Generator().manual_seed(375)
    x = torch.randn((32, width), generator=g)
    x[0, -1] = torch.nan
    x[1, 0] = -torch.inf
    x[2, 63] = torch.inf
    x[3, 30] = -0.
    x[4, ::3] = 0.
    x[5, 1::4] = 2.**-145
    x[6, 2::4] = -(2.**-78)
    x[7, ::2] = 2.**121
    data = x.to("mlu")
    kernel = I.jit(row_divide, backend="bangc")
    for scale in (1.75, 117.25, -1.25, 2., 0.):
        actual = kernel(data, scale).cpu()
        expected = x / scale
        assert torch.equal(actual.isnan(), expected.isnan())
        valid = ~expected.isnan()
        assert torch.equal(actual.view(torch.int32)[valid], expected.view(torch.int32)[valid])
