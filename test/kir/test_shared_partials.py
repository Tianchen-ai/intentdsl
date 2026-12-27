"""Adjacent reductions can reuse complete input partitions, independent of formulas."""
import json
import re
import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import profile, target_options
from examples import group_norm_backward


@I.kernel
def scale_samples(
    x: I.In[I.f32, ("B", "C", "T")],
    scale: I.In[I.f32, ("B", "G")],
    out: I.Out[I.f32, ("B", "C", "T")],
):
    width = x.dim(1) // scale.dim(1)
    for b in I.parallel(x.dim(0)):
        for g in I.parallel(scale.dim(1)):
            a = g * width
            out[b, a:a + width, :] = x[b, a:a + width, :] * scale[b, g]


@I.kernel
def maxima(
    x: I.In[I.f32, ("B", "C", "T")],
    scale: I.In[I.f32, ("B", "G")],
    peak: I.Out[I.f32, ("C",)],
):
    width = x.dim(1) // scale.dim(1)
    for c in I.parallel(x.dim(1)):
        energy = I.abs(x[:, c, :]) * scale[:, c // width, None]
        peak[c] = I.max(I.max(energy, axis=1), axis=0)


@I.program
def envelope(x, scale):
    y = I.output(x.dtype, (x.dim(0), x.dim(1), x.dim(2)))
    z = I.output(x.dtype, (x.dim(1),))
    scale_samples(x, scale, y)
    maxima(x, scale, z)
    return y, z


@I.kernel
def shifted_maxima(
    x: I.In[I.f32, ("B", "C", "T")],
    scale: I.In[I.f32, ("B", "G")],
    peak: I.Out[I.f32, ("C",)],
):
    width = x.dim(1) // scale.dim(1)
    for c in I.parallel(x.dim(1)):
        y = x[:, c, :] * scale[:, (c // width + 1) % scale.dim(1), None]
        peak[c] = I.max(I.max(y, axis=1), axis=0)


@I.program
def shifted(x, scale):
    y = I.output(x.dtype, (x.dim(0), x.dim(1), x.dim(2)))
    z = I.output(x.dtype, (x.dim(1),))
    scale_samples(x, scale, y)
    shifted_maxima(x, scale, z)
    return y, z


def plan(fn, args, *, limit=8192, bindings=None):
    roots = [s.decode() for s in I.canonical_ir(fn, *args)]
    if bindings is None:
        bindings = [[v if isinstance(v, str) else "" for v in s[2]] for s in fn.steps if s[0] == "call"]
    with I.Compiler() as compiler:
        return compiler.plan_program(roots, bindings, limit)


def metadata(b=32, c=256, g=32, t=1024):
    def f(dims):
        return np.broadcast_to(np.float16(0), dims)
    return (f((b, c, t)), f((b, c, t)), f((c,)), f((b, g)), f((b, g)), g / (c * t))


def compile_member(backend, entry, sm):
    from math import prod
    options = target_options(backend)
    options["arguments"] = [
        None if a["direction"] == "Scalar" else dict(
            shape=a["dims"], alias_group=i,
            strides=[prod(a["dims"][j + 1:]) for j in range(len(a["dims"]))])
        for i, a in enumerate(entry["arguments"])
    ]
    cfg = {"exits": {backend: {"options": options}}}
    with I.Compiler(configuration=cfg).derive(profile(backend, sm)) as c:
        data = json.loads(c.compile(entry["source"].encode(), exit=backend))
    assert data["domain"].get("public_abi", data["abi"]) == entry["arguments"]
    return data["source"]


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
def test_original_normalization_and_independent_max_reuse_inputs(backend, sm):
    a = plan(group_norm_backward, metadata())
    assert a["transform"] == "share-inner-reductions"
    assert [t["dims"] for t in a["temporaries"]] == [[32, 256], [32, 256]]
    assert a["shared_inputs"] == 2 and a["strip"] == 8
    b = plan(envelope, (np.empty((5, 32, 128), "f"), np.empty((5, 4), "f")))
    assert b["shared_inputs"] == 1 and b["strip"] == 8
    assert [t["dims"] for t in b["temporaries"]] == [[5, 32]]
    for result in (a, b):
        first, second = result["members"]
        assert first["source"].count('"kir.view_store"') == 1 + len(result["temporaries"])
        assert second["source"].count('"kir.view_load"') == len(result["temporaries"])
        assert all('layout = "ai"' in row for row in second["source"].splitlines()
                   if '"kir.view_load"' in row)
        assert compile_member(backend, first, sm)
        assert compile_member(backend, second, sm)


def test_partition_coverage_and_call_effects_are_required():
    a = np.empty((5, 32, 128), "f"), np.empty((5, 4), "f")
    assert not plan(shifted, a)
    assert not plan(envelope, a, limit=512)
    assert not plan(envelope, a, bindings=[["x", "s", "y"], ["other", "s", "z"]])
    assert not plan(envelope, a, bindings=[["x", "s", "y"], ["x", "s", "y"]])
    assert not plan(envelope, (np.empty((5, 33, 128), "f"), a[1]))
    assert not plan(envelope, (np.empty((5, 32, 2), "f"), a[1]))


@pytest.mark.parametrize("options", [
    {"fpmath_mode": "strict"},
    {"configuration": {"numerical": {"fastmath": "none"}}},
    {"configuration": {"exits": {"triton": {"options": {"fpmath_mode": "strict"}}}}},
])
def test_source_order_retains_original_program(options):
    args = np.empty((5, 32, 128), "f"), np.empty((5, 4), "f")
    kernel = I.jit(envelope, backend="triton", **options)
    assert kernel._physical(args, {}) is kernel


def test_cloning_requires_compatible_modes_and_self_contained_regions():
    args = np.empty((5, 32, 128), "f"), np.empty((5, 4), "f")
    slots = [["x", "s", "y"], ["x", "s", "z"]]
    a, b = [ir.decode() for ir in I.canonical_ir(envelope, *args)]
    with I.Compiler() as compiler:
        def project(x, y):
            return compiler.plan_program([x, y], slots, 8192)

        assert project(a, b)
        strict = "kir.strict_numerics, kir.structured"
        assert not project(a.replace("kir.structured", strict), b.replace("kir.structured", strict))
        attr = '"denormal-fp-math" = "preserve-sign", kir.structured'
        assert not project(a, b.replace("kir.structured", attr))

        # The inner combiner may only use its region arguments. Capturing
        # the initializer from the outer function would leave a dangling SSA use.
        init = re.search(r'"kir.reduce"\(%\w+, (%\w+)\)', b)[1]
        captured = re.sub(r'("kir.map"\(%\w+, )%\w+(\) \{opcode = "maximum")',
                          rf'\g<1>{init}\g<2>', b, count=1)
        assert captured != b
        with pytest.raises(I.CompilationError, match="invalid program member"):
            project(a, captured)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("tuning", [None, "launch"])
def test_replay_of_one_program_alternates_shapes_and_values(backend, tuning):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if backend == "cutile" else "triton")
    fused = I.jit(envelope, backend=backend, tuning=tuning)
    separate = I.jit(envelope, backend=backend, program_fusion=False, tuning=tuning)
    for n in (128, 64, 128):
        x = torch.randn(5, 32, n, device="cuda")
        scale = torch.rand(5, 4, device="cuda")
        call = fused.prepare(x, scale)
        call.execute()
        first, peak = call.result()
        assert call.tuning_report()["sharing"][0]["extent"] == n
        expected = x * scale.repeat_interleave(8, dim=1)[:, :, None]
        torch.testing.assert_close(first, expected)
        torch.testing.assert_close(peak, expected.abs().amax((0, 2)))
        torch.testing.assert_close(fused(x, scale), separate(x, scale))
