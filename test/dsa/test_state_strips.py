"""Check state dependencies, simultaneous publication and lane selection."""
import json

import pytest

import intentdsl as I
from compiler_profiles import specialize


@I.kernel
def rotate(x: I.In[I.f32, ("B", "T", "D")], p: I.In[I.f32, ("B", "D")],
           q: I.In[I.f32, ("B", "D")], a: I.Out[I.f32, ("B", "D")],
           b: I.Out[I.f32, ("B", "D")]):
    for n in I.parallel(x.dim(0)):
        for j in I.parallel(x.dim(2)):
            first = p[n, j]
            second = q[n, j]
            for i in I.ordered(x.dim(1)):
                old = first
                first = second + x[n, i, j]
                second = old
            a[n, j] = first
            b[n, j] = second


@I.kernel
def conditional(x: I.In[I.f32, ("B", "T", "D")], weights: I.In[I.f32, ("B", "T")],
                prefix: I.Out[I.f32, ("B", "T", "D")],
                result: I.Out[I.f32, ("B", "D")]):
    for n in I.parallel(x.dim(0)):
        for j in I.parallel(x.dim(2)):
            state = I.f32(0)
            for i in I.ordered(x.dim(1)):
                value = x[n, i, j]
                candidate = weights[n, i] * state + value
                state = I.select(weights[n, i] < 0.0, value, candidate)
                prefix[n, i, j] = state
            result[n, j] = state


@I.kernel
def signals(x: I.In[I.f32, ("B", "T", "D")], peak: I.Out[I.f32, ("B", "D")],
            energy: I.Out[I.f32, ("B", "D")]):
    for n in I.parallel(x.dim(0)):
        for j in I.parallel(x.dim(2)):
            pos = I.f32(0.)
            acc = I.f32(0.)
            for i in I.ordered(x.dim(1)):
                value = x[n, i, j]
                pos = I.select(value > pos, value, pos)
                acc = acc + I.sqrt(value * value + 0.25)
            peak[n, j] = pos
            energy[n, j] = acc


@I.kernel
def delayed_gain(x: I.In[I.f32, ("B", "T", "D")], out: I.Out[I.f32, ("B", "T", "D")]):
    for n in I.parallel(x.dim(0)):
        for j in I.parallel(x.dim(2)):
            gain = I.f32(1)
            factor = I.f32(1)
            state = I.f32(0)
            for i in I.ordered(x.dim(1)):
                prior = gain
                gain = state + 0.5
                state = state * factor + x[n, i, j]
                factor = prior
                out[n, i, j] = state


def shapes(kernel, width):
    x = (3, 9, width)
    row = (3, width)
    if kernel is rotate:
        return [x, row, row, row, row]
    if kernel is conditional:
        return [x, x[:2], x, row]
    if kernel is delayed_gain:
        return [x, x]
    return [x, row, row]


@pytest.mark.parametrize("width", [67, 8192, 99001])
@pytest.mark.parametrize("kernel", [rotate, conditional, signals, delayed_gain])
def test_strip_transfer_and_carry_structure(kernel, width):
    compiler, ir = specialize("bangc", kernel, shapes(kernel, width))
    body = compiler.compile(ir, exit="bangc", through="dsa@supplied", text=True)
    assert body.count(b"scf.for ") == 2
    assert b'"dsa.local_map"' in body and b'"dsa.transfer"' in body
    source = json.loads(compiler.compile(ir, exit="bangc"))["source"]
    assert "NRAM2GDRAM" in source and "GDRAM2NRAM" in source
    if kernel is rotate:
        assert source.count("NRAM2NRAM") >= 3
    elif kernel is conditional:
        assert b"scf.if" in body and "__bang_mul_scalar" in source
    elif kernel is signals:
        assert "vec_bitselect_vv(" in source and "vec_cmpf_mask_vv(" in source
    else:
        assert "__bang_mul(" in source and "__bang_mul_scalar" not in source


@pytest.mark.parametrize("bad", ["overlap", "pitch", "alias"])
def test_strips_require_disjoint_views_and_unit_lane_pitch(bad):
    cc, ir = specialize("bangc", rotate, shapes(rotate, 67))
    args = cc.configuration["exits"]["bangc"]["options"]["arguments"]
    if bad == "overlap":
        args[-1]["strides"] = [1, 1]
    elif bad == "pitch":
        args[0]["strides"] = [1206, 134, 2]
    else:
        args[0]["alias_group"] = args[-1]["alias_group"]
    stage = I.Compiler(configuration=cc.configuration).compile(
        ir, exit="bangc", through="dsa@supplied", text=True)
    assert b'"dsa.local_map"' not in stage


@pytest.mark.parametrize("kernel", [rotate, conditional, signals, delayed_gain])
@pytest.mark.parametrize("width", [67, 8192, 99001])
def test_multiple_time_steps_and_tail_on_device(kernel, width):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    rng = torch.Generator().manual_seed(4021)
    def rand(*dims):
        return torch.randn(dims, generator=rng) * .125

    x, a, b = rand(3, 9, width), rand(3, width), rand(3, width)
    args = [x]
    if kernel is rotate:
        args.extend([a, b])
        for v in x.unbind(1):
            a, b = b + v, a
        expected = a, b
    elif kernel is conditional:
        weights = rand(3, 9)
        x[:, 0, :4] = torch.nan
        x[:, 1, :4] = -0.
        weights[:, 1] = -1.
        args.append(weights)
        state = torch.zeros_like(a)
        path = []
        for step, value in enumerate(x.unbind(1)):
            w = weights[:, step, None]
            state = torch.where(w < 0, value, state * w + value)
            path.append(state)
        expected = torch.stack(path, 1), state
    elif kernel is signals:
        pos = acc = torch.zeros_like(a)
        for value in x.unbind(1):
            pos = torch.where(value > pos, value, pos)
            acc = acc + torch.sqrt(value * value + .25)
        expected = pos, acc
    else:
        gain = factor = torch.ones_like(a)
        state = torch.zeros_like(a)
        path = []
        for v in x.unbind(1):
            gain, factor, state = state + .5, gain, state * factor + v
            path.append(state)
        expected = (torch.stack(path, 1),)
    out = I.jit(kernel, backend="bangc")(*(t.to("mlu") for t in args))
    outputs = out if isinstance(out, tuple) else (out,)
    for got, gold in zip(outputs, expected, strict=True):
        torch.testing.assert_close(got.cpu(), gold, atol=2e-6, rtol=2e-6, equal_nan=True)
    if kernel is conditional:
        assert torch.signbit(outputs[0].cpu()[:, 1, :4]).all()


@pytest.mark.parametrize("width", [67, 8192, 99001])
@pytest.mark.parametrize("element", ["f16", "bf16"])
def test_narrow_stream_widens_in_local_memory(width, element):
    from examples import state_passing
    update = (1, 9, 7, width)
    state = (1, 7, width)
    compiler, _ = specialize("bangc", state_passing, [update, (1, 7, 9), state, update, state])
    ir = I.canonical_ir(state_passing, dimensions={"Element": element})
    stage = compiler.compile(ir, exit="bangc", through="dsa@supplied", text=True)
    # Initial load and final store, one read and publication per step.
    # The dead prior state is reused, without a fifth local copy.
    assert stage.count(b'"dsa.transfer"') == 4
    assert stage.count(b'"dsa.local_map"') == 3
    assert b"arith.extf" in stage
    source = json.loads(compiler.compile(ir, exit="bangc"))["source"]
    assert "GDRAM2NRAM" in source and "NRAM2GDRAM" in source
    assert "NRAM2NRAM" not in source
    assert ("sizeof(half)" if element == "f16" else "sizeof(unsigned short)") in source
    assert "__bang_add(" in source and "__bang_mul_scalar(" in source


@pytest.mark.parametrize("width", [67, 8192, 99001])
@pytest.mark.parametrize("element", ["float16", "bfloat16"])
def test_narrow_input_keeps_wide_carry_on_device(width, element):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    from examples import state_passing
    rng = torch.Generator().manual_seed(4319)
    update = torch.randn((1, 9, 7, width), generator=rng).to(getattr(torch, element))
    scale = -torch.rand((1, 7, 9), generator=rng)
    initial = torch.randn((1, 7, width), generator=rng)
    update[:, 0, :, :4] = torch.tensor([0., -0., 2. ** -24, -(2. ** -24)])
    reference = initial.double()
    path = []
    for t in range(9):
        path.append(reference)
        reference = torch.exp(scale[..., t, None].double()) * reference + update[:, t].double()
    call = I.jit(state_passing, backend="bangc")
    result = call(update.to("mlu"), scale.to("mlu"), initial.to("mlu"))
    for got, gold in zip(result, (torch.stack(path, 1), reference), strict=True):
        assert got.dtype == torch.float32
        torch.testing.assert_close(got.cpu().double(), gold, atol=1e-5, rtol=1e-5)


@I.kernel
def ordered_columns(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("N",)]):
    for j in I.parallel(x.dim(1)):
        total = I.f32(0)
        for i in I.ordered(x.dim(0)):
            total = total + x[i, j]
        y[j] = total


@I.kernel
def sum_columns(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("N",)]):
    y[:] = I.sum(x[:, :], axis=0)


def test_only_permutable_columns_can_replace_the_time_loop():
    for kernel in (ordered_columns, sum_columns):
        cc, ir = specialize("bangc", kernel, [(103, 257), (257,)])
        body = cc.compile(ir, exit="bangc", through="dsa@supplied", text=True)
        if kernel is ordered_columns:
            assert b'"dsa.local_map"' in body and b'"dsa.column_sum"' not in body
            assert body.count(b"scf.for ") == 2
        else:
            assert b'"dsa.column_sum"' in body and b'"dsa.strided_transfer"' in body


@I.kernel
def switched_gain(x: I.In[I.f32, ("B", "T", "D")], p: I.In[I.f32, ("B", "D")],
                  y: I.Out[I.f32, ("B", "T", "D")]):
    for n in I.parallel(x.dim(0)):
        for j in I.parallel(x.dim(2)):
            a = p[n, j]
            for i in I.ordered(x.dim(1)):
                gain = I.select(a >= 0.0, 2.0, -0.5)
                a = a * gain + x[n, i, j]
                y[n, i, j] = I.select(a >= 0.0, 2.0, -0.5)


@I.kernel
def distinct_boundaries(x: I.In[I.f32, ("B", "T", "D")], p: I.In[I.f32, ("B", "D")],
                        y: I.Out[I.f32, ("B", "T", "D")]):
    for n in I.parallel(x.dim(0)):
        for j in I.parallel(x.dim(2)):
            a = p[n, j]
            for i in I.ordered(x.dim(1)):
                gain = I.select(a > 0.0, 2.0, -0.5)
                a = a * 0.5 + gain * x[n, i, j]
                y[n, i, j] = I.select(a >= 0.0, 2.0, -0.5)


@pytest.mark.parametrize("kernel", [switched_gain, distinct_boundaries])
def test_step_reuse_requires_the_same_predicate_and_dead_prior_state(kernel):
    cc, src = specialize("bangc", kernel, [(2, 5, 333), (2, 333), (2, 5, 333)])
    code = json.loads(cc.compile(src, exit="bangc"))["source"]
    body = code.split("__mlu_global__")[-1].split('extern "C"')[0]
    assert "NRAM2NRAM" not in body
    assert body.count("vec_cmpf_mask_vs(") == 2
    assert body.rsplit("for (", 1)[1].count("vec_cmpf_mask_vs(") == (
        1 if kernel is switched_gain else 2)


@pytest.mark.parametrize("kernel", [switched_gain, distinct_boundaries])
def test_recurrent_gain_matches_every_step(kernel):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    rng = torch.Generator().manual_seed(2948)
    x = torch.randint(-1, 2, (2, 5, 333), generator=rng).float()
    p = torch.randint(-1, 2, (2, 333), generator=rng).float()
    result = I.jit(kernel, backend="bangc")(x.mlu(), p.mlu()).cpu()
    a = p
    for src, event in zip(x.unbind(1), result.unbind(1)):
        if kernel is switched_gain:
            a = a * torch.where(a >= 0, 2., -.5) + src
        else:
            a = a * .5 + src * torch.where(a > 0, 2., -.5)
        assert torch.equal(event, torch.where(a >= 0, 2., -.5))


@I.kernel
def flag_stream(x: I.In[I.f32, ("B", "T", "D")], p: I.In[I.f32, ("B", "D")],
                y: I.Out[I.f32, ("B", "T", "D")], z: I.Out[I.f32, ("B", "T", "D")]):
    for n in I.parallel(x.dim(0)):
        for j in I.parallel(x.dim(2)):
            a = p[n, j]
            for i in I.ordered(x.dim(1)):
                prev = I.select(a <= 0.5, 1.0, 0.0)
                v = x[n, i, j]
                a = a * 0.5 + v + prev
                y[n, i, j] = I.select(a <= 0.5, 1.0, 0.0)
                z[n, i, j] = I.select(v >= a, 1.0, 0.0)


def test_numeric_comparisons_do_not_materialize_a_word_mask():
    cc, src = specialize("bangc", flag_stream, [(3, 8, 65), (3, 65), (3, 8, 65), (3, 8, 65)])
    body = cc.compile(src, exit="bangc", through="dsa@supplied", text=True)
    assert body.count(b"arith.uitofp") == 3
    source = json.loads(cc.compile(src, exit="bangc"))["source"]
    assert source.count("__bang_le_scalar(") == 2 and "__bang_ge(" in source
    assert "vec_bitselect_" not in source and "NRAM2NRAM" not in source


def test_numeric_flag_handles_nan_ties_and_pad_on_device():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    x = torch.randint(-3, 4, (3, 8, 65), generator=torch.Generator().manual_seed(58)).float() * .5
    p = torch.zeros((3, 65))
    p[:, :5] = torch.tensor([.5, float("nan"), float("inf"), -float("inf"), -.0])
    x[1, 3, -1] = float("nan")
    y, z = [u.cpu() for u in I.jit(flag_stream, backend="bangc")(x.mlu(), p.mlu())]
    a = p
    for i, step in enumerate(x.unbind(1)):
        a = a * .5 + step + (a <= .5).float()
        assert torch.equal(y[:, i], (a <= .5).float())
        assert torch.equal(z[:, i], (step >= a).float())
