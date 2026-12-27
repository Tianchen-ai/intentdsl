"""A single rounded binary64 inverse is insufficient for general RN32."""
import json

import pytest
import intentdsl as I
from compiler_profiles import profile, specialize


@I.fn
def partial(x):
    return I.record(total=I.sum(x, axis=0), peak=I.reduce(x, axis=0, combine=I.max_num, init=-I.inf))


@I.fn
def combine(a, b):
    return I.record(total=a.total + b.total, peak=I.max_num(a.peak, b.peak))


@I.kernel
def normalize(x: I.In[I.f32, ("M", "N")], d: I.In[I.f32, ("M",)],
              peak: I.Out[I.f32, ("M",)], out: I.Out[I.f32, ("M", "N")]):
    for i in I.parallel(x.dim(0)):
        row = x[i, :]
        state = I.region_fold((row,), axis=0,
                              identity=I.record(total=I.f32(0), peak=I.f32(-I.inf)),
                              summarize=partial, combine=combine)
        peak[i] = state.peak
        out[i, :] = row / d[i]


def test_split_scalar_reciprocal_is_local_to_wide_rows_with_native_f64():
    def emit(sm=90, **options):
        shapes = [(128, 16384), (128,), (128,), (128, 16384)]
        cc, src = specialize("cutile", normalize, shapes)
        cfg = profile("cutile", sm)
        cfg["exits"]["cutile"]["options"].update(options)
        with cc.derive(cfg) as c:
            return json.loads(c.compile(src, exit="cutile"))["source"]

    code = emit()
    assert code.count("ct.truediv(") == 1 and "ct.float64" in code
    assert code.count("ct.mul(") >= 4
    assert "ct.float64" not in emit(wide_broadcast_division=False)
    assert "ct.float64" not in emit(sm=120)
    assert "ct.float64" not in emit(fpmath_mode="strict")


def test_shared_quotient_preserves_subnormal_midpoints_and_signed_zeros():
    torch = pytest.importorskip("torch")
    pytest.importorskip("cuda.tile")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires SM90")
    n = 16384
    gen = torch.Generator().manual_seed(513)
    # 147 * 2^-60 / (49 * 2^90) = 1.5 * 2^-149. RN32 chooses
    # significand 2. A product with RN64(1/d) instead chooses 1.
    edge = torch.tensor([0., -0., 2.**-149, -(2.**-149), 2.**-126, 1., -1.,
                         2.**127, -2.**127, torch.inf, -torch.inf, torch.nan,
                         147 * 2.**-60, -147 * 2.**-60, 49 * 2.**90, -49 * 2.**90])
    def random_bits(shape):
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32, generator=gen).view(torch.float32)
    d = torch.cat((edge, random_bits((112,))))
    x = random_bits((len(d), n))
    x[:, :len(edge)] = edge
    # Binary64 division followed by RN32 is exact at every binary32
    # midpoint, including underflow. Compare all non-NaN result bits.
    ref = (x.double() / d.double()[:, None]).float()
    assert ref.view(torch.int32)[14, 12] == 2
    y = torch.empty_like(x, device="cuda")
    peak = torch.empty_like(d, device="cuda")
    I.jit(normalize, backend="cutile")(x.cuda(), d.cuda(), peak, y)
    got = y.cpu()
    valid = ~ref.isnan()
    assert torch.equal(valid, ~got.isnan())
    assert torch.equal(ref.view(torch.int32)[valid], got.view(torch.int32)[valid])
