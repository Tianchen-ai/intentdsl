"""Uniform control recurrences may share a strip, feature-dependent state may not."""

import json

import pytest

import intentdsl as I
from compiler_profiles import specialize


@I.kernel
def changing_gain(
    x: I.In[I.f32, ("B", "T", "D")],
    gain: I.In[I.f32, ("B", "T")],
    labels: I.In[I.i64, ("B", "L")],
    seed: I.In[I.f32, ("B", "D")],
    path: I.Out[I.f32, ("B", "T", "D")],
    result: I.Out[I.f32, ("B", "D")],
):
    for b in I.parallel(x.dim(0)):
        for lane in I.parallel(x.dim(2)):
            y = seed[b, lane]
            last = I.i64(0)
            factor = I.f32(1)
            for t in I.ordered(x.dim(1)):
                index = I.minimum(3 * t + 1, labels.dim(1) - 1)
                tag = labels[b, index]
                factor = I.select(tag == last, factor * gain[b, t], 1.0)
                y = y * factor + x[b, t, lane]
                path[b, t, lane] = y
                last = tag
            result[b, lane] = y


@I.kernel
def feedback(x: I.In[I.f32, ("T", "D")], seed: I.In[I.f32, ("D",)],
             result: I.Out[I.f32, ("D",)]):
    for lane in I.parallel(x.dim(1)):
        state = seed[lane]
        gain = I.f32(1)
        for t in I.ordered(x.dim(0)):
            state = state * gain + x[t, lane]
            gain = gain + state
        result[lane] = state


def gain_ir(features, length=19, conflict=False):
    shape = (3, 8, features)
    state = (3, features)
    cc, ir = specialize("bangc", changing_gain, [shape, shape[:2], (3, length), state, shape, state])
    if conflict:
        options = cc.configuration["exits"]["bangc"]["options"]
        args = options["arguments"]
        args[2]["alias_group"] = args[5]["alias_group"]
        cc = I.Compiler(configuration=cc.configuration)
    return cc, ir


@pytest.mark.parametrize("features", [33, 256, 8192])
def test_mixed_scalar_carries_do_not_split_the_lane_state(features):
    compiler, ir = gain_ir(features)
    stage = compiler.compile(ir, exit="bangc", through="dsa@supplied", text=True)
    assert stage.count(b'"dsa.local_map"') == 2
    assert stage.count(b'"dsa.load_element"') == 2
    assert stage.count(b'"dsa.transfer"') == 4
    assert stage.count(b"scf.for ") == 2
    code = json.loads(compiler.compile(ir, exit="bangc"))["source"]
    assert "__bang_mul_scalar" in code and "__bang_add(" in code
    assert "NRAM2NRAM" not in code
    assert code.count("GDRAM2NRAM") == code.count("NRAM2GDRAM") == 2
    assert "long long _carry_" not in code and code.count("int _carry_") == 2


def test_scalar_metadata_cannot_alias_an_output():
    compiler, ir = gain_ir(256, conflict=True)
    stage = compiler.compile(ir, exit="bangc", through="dsa@supplied", text=True)
    assert b'"dsa.local_map"' not in stage


def test_a_scalar_backedge_depending_on_a_lane_cannot_be_broadcast():
    compiler, ir = specialize("bangc", feedback, [(8, 256), (256,), (256,)])
    stage = compiler.compile(ir, exit="bangc", through="dsa@supplied", text=True)
    # A constant seed does not make a carried value uniform. Both
    # accumulators must reside in strips, including the unpublished gain.
    assert stage.count(b'"dsa.local_map"') == 3
    code = json.loads(compiler.compile(ir, exit="bangc"))["source"]
    assert "__bang_mul(" in code and "__bang_mul_scalar" not in code


@pytest.mark.parametrize("features", [67, 8192])
def test_mixed_control_and_post_update_publication_on_device(features):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    gen = torch.Generator().manual_seed(417)
    x = torch.randn((3, 8, features), generator=gen)
    seed = torch.randn((3, features), generator=gen)
    gain = torch.rand((3, 8), generator=gen) * .5 + .25
    labels = (torch.arange(19)[None, :] // 7 + torch.arange(3)[:, None]) * (2**51)
    state = seed
    last = torch.zeros(3, dtype=torch.int64)
    scale = torch.ones(3)
    expected = []
    for i in range(8):
        tag = labels[:, min(3*i + 1, 18)]
        scale = torch.where(tag == last, scale * gain[:, i], 1.)
        state = state * scale[:, None] + x[:, i]
        expected.append(state)
        last = tag
    args = tuple(t.to("mlu") for t in (x, gain, labels, seed))
    path, final = I.jit(changing_gain, backend="bangc")(*args)
    torch.testing.assert_close(path.cpu(), torch.stack(expected, 1), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(final.cpu(), state, atol=1e-6, rtol=1e-6)
