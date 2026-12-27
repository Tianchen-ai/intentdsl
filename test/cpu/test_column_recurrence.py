"""Adjacent independent columns share reads without changing K order."""
import json
import os
import shutil

import pytest
import intentdsl as I
from examples import vector_matrix


@I.kernel
def reverse_updates(scale: I.In[I.f32, ("K",)], x: I.In[I.f32, ("K", "D")],
                    y: I.Out[I.f32, ("D",)]):
    for column in I.parallel(x.dim(1)):
        state = I.f32(1)
        for t in I.ordered(x.dim(0)):
            state = (x[t, column] - scale[t]) - state
        y[column] = state


def render(fn, *, extent=1024, step=1, pad=0, alias=2, registers=32, bits=512, enabled=True):
    depth = 257
    args = [
        dict(shape=[depth], strides=[1], alias_group=0),
        dict(shape=[depth, extent], strides=[extent * step + pad, step], alias_group=1),
        dict(shape=[extent], strides=[1], alias_group=alias),
    ]
    opts = dict(vector_bits=bits, vector_registers=registers, workers=8, calibration="x86",
                arguments=args, block_packed_columns=enabled)
    with I.Compiler(configuration={"exits": {"mojo": {"options": opts}}}) as c:
        return json.loads(c.compile(I.canonical_ir(fn), exit="mojo"))["source"]


@pytest.mark.parametrize("fn", [vector_matrix, reverse_updates])
@pytest.mark.parametrize("pad", [0, 5])
def test_packets_share_one_leading_coordinate(fn, pad):
    src = render(fn, pad=pad)
    assert src.count("unsafe_load[width=16]") == 8
    assert src.count(".unsafe_store(") == 8
    assert src.count("[unsafe_offset=") == 1
    assert src.count(" in range(") == 2


def test_packets_respect_storage_and_target_width():
    assert render(vector_matrix, registers=16).count("unsafe_load[width=16]") == 4
    assert render(vector_matrix, bits=256, registers=16).count("unsafe_load[width=8]") == 4
    for limit in (dict(enabled=False), dict(registers=6), dict(alias=0),
                  dict(step=2), dict(extent=1031)):
        assert render(vector_matrix, **limit).count("unsafe_load[width=16]") < 2


@pytest.mark.parametrize("width", [1024, 1031])
def test_packet_state_preserves_every_subtraction(width):
    if not shutil.which(os.environ.get("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(619)
    step = I.jit(reverse_updates, backend="mojo")
    for pad in (0, 5):
        scale = torch.randn(257, generator=gen)
        x = torch.randn((257, width + pad), generator=gen)[:, :width]
        x[0, :4] = torch.tensor([torch.nan, -torch.inf, torch.inf, -0.])
        expected = torch.ones(width)
        for row, factor in zip(x, scale):
            expected = (row - factor) - expected
        out = step(scale, x)
        torch.testing.assert_close(out, expected, equal_nan=True, rtol=0, atol=0)
        valid = ~expected.isnan()
        assert torch.equal(out.view(torch.int32)[valid], expected.view(torch.int32)[valid])
