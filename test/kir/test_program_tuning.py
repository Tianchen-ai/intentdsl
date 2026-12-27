"""One scheduled call stays one budget even with host allocation."""
import os
import shutil

import numpy as np
import pytest

import intentdsl as I
from examples import softmax


@I.program
def allocated(x):
    y = I.output(x.dtype, (x.dim(0), x.dim(1)))
    softmax(x, y)
    return y


@I.program
def repeated(x):
    y = I.workspace(x.dtype, (x.dim(0), x.dim(1)))
    z = I.output(x.dtype, (x.dim(0), x.dim(1)))
    softmax(x, y)
    softmax(y, z)
    return z


@I.kernel
def add_into(x: I.In[I.f32, ("M", "N")], y: I.InOut[I.f32, ("M", "N")]):
    y[:, :] = y[:, :] + x[:, :]


@I.program
def filled_updates(x):
    tmp = I.output(I.f32, (x.dim(0), x.dim(1)))
    I.fill(tmp, 3.0)
    add_into(x, tmp)
    add_into(tmp, x)
    return tmp, x


def test_typed_program_values_round_before_publication():
    @I.program
    def typed(x):
        dst = I.output(I.f32, (I.index(2),))
        I.fill(dst, I.f32(-0.0))
        I.fill(dst, I.f16(x))
        I.fill(dst, I.bf16(x))
        I.fill(dst, I.f32(x))
        return dst

    x = 1.00390625 + 2. ** -36
    fills = [actual[1] for _, _, actual in typed.walk({"x": x}, lambda dims, ty: dims)]
    assert np.signbit(fills[0])
    assert fills[1:] == [1.00390625, 1.0078125, 1.00390625]
    with pytest.raises(TypeError, match="not a host scalar"):
        list(typed.walk({"x": np.ones(1)}, lambda dims, ty: dims))

    @I.program
    def bounded(i):
        dst = I.output(I.i32, (2,))
        I.fill(dst, I.i8(i))
        return dst

    with pytest.raises(ValueError, match="out of range"):
        list(bounded.walk({"i": 128}, lambda dims, ty: dims))


def test_program_budget_counts_sites_and_never_expands_the_full_product():
    from intentdsl.runtime.kir.binding.sequence import _program_choices

    class Member:
        def __init__(self, n):
            self.n = n
            self.read = 0

        def _pairs(self):
            for i in range(self.n):
                self.read += 1
                yield i

    a, b = Member(3), Member(2)
    it = _program_choices((a, b))
    assert next(it) == (0, 0) and a.read == b.read == 1
    assert next(it) == (1, 0) and a.read == 2 and b.read == 1
    assert next(it) == (0, 1) and a.read == b.read == 2
    assert sorted(it) == [(1, 1), (2, 0), (2, 1)]
    assert len(I.jit(repeated, backend="mojo").kernels) == 1
    with pytest.raises(ValueError, match="each of 2 calls"):
        I.jit(repeated, backend="mojo", tuning={"fixed": [{"row_id": 0}]})
    with pytest.raises(ValueError, match="duplicate"):
        I.jit(repeated, backend="mojo", tuning={"candidates": [[{"row_id": 0}] * 2] * 2})


def test_model_cost_orders_complete_program_trials_without_reading_new_timings():
    from itertools import islice, product
    from types import SimpleNamespace
    from intentdsl.runtime.kir.binding.sequence import _program_choices

    def stage(ns, *, uncertain=False):
        return SimpleNamespace(ranked=[dict(ns=ns, uncertain=uncertain)],
                               _pairs=lambda: iter(range(12)))

    def plans(left, right):
        return list(islice(_program_choices([left, right], 12), 12))

    first = plans(stage(12.), stage(1.))
    assert first == [(y, x) for x, y in plans(stage(1.), stage(12.))]
    assert first == plans(stage(1200.), stage(100.))
    assert len(set(first)) == 12 and first[0] == (0, 0)
    assert (8, 0) in first and (0, 1) in first
    balanced = plans(stage(1.), stage(1.))
    for missing in (None, 0., float("nan"), float("inf")):
        assert plans(stage(missing), stage(1.)) == balanced
    assert plans(stage(1.), stage(100., uncertain=True)) == balanced
    # Price influences visitation order only. Exhaustion at one site
    # must never prune legal combinations at the other.
    all_plans = _program_choices([stage(1.), stage(50.)], 12)
    assert sorted(all_plans) == list(product(range(12), repeat=2))


@pytest.fixture(params=["mojo", "triton", "cutile"])
def program_target(request, monkeypatch, tmp_path):
    monkeypatch.delenv("INTENT_AUTOTUNE", raising=False)
    monkeypatch.delenv("INTENT_ALWAYS_COMPILE", raising=False)
    monkeypatch.setenv("INTENT_CACHE_DIR", str(tmp_path))
    target = request.param
    if target == "mojo":
        if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
            pytest.skip("requires Mojo")
        return target, lambda v: v, lambda v: v
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    return target, lambda v: torch.from_numpy(v).cuda(), lambda v: v.cpu().numpy()


def test_program_tunes_complete_private_plans_and_replays_the_winner(program_target):
    backend, put, get = program_target
    x = np.random.default_rng(543).normal(size=(256, 1024)).astype("float32")

    def reference(a):
        e = np.exp(a - a.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    a = put(x)
    jit = I.jit(repeated, backend=backend, tuning={"budget": 3})
    call = jit.prepare(a)
    call.compile()
    assert call.compilation_report()["schedule_count"] == 3
    call.tune()
    report = call.tuning_report()
    plan = report["schedule"]
    assert plan["budget"] == 3 and len(plan["entries"]) == 3
    assert all(len(e["steps"]) == 2 and e["samples_us"] for e in plan["entries"])
    assert all("schedule" not in step for step in report["steps"])
    call.execute()
    y = get(call.result()).copy()
    np.testing.assert_allclose(y, reference(reference(x)), atol=1e-7, rtol=2e-5)
    again = jit.prepare(a)
    again.compile()
    assert again.tuning_report()["schedule"]["cached"]
    assert again.compilation_report()["schedule_count"] == 1
    again.execute()
    np.testing.assert_array_equal(get(again.result()), y)
    fixed = I.jit(repeated, backend=backend, tuning={"fixed": plan["winner"]})
    np.testing.assert_array_equal(get(fixed(a)), y)
    np.testing.assert_array_equal(get(fixed(put(x * 0))), np.full_like(x, 1 / x.shape[1]))
    requested = [e["steps"] for e in reversed(plan["entries"][:2])]
    limited = I.jit(repeated, backend=backend, tuning={"candidates": requested}).prepare(a)
    limited.tune()
    assert limited.tuning_report()["schedule"]["winner"] in requested
    bad = [*plan["winner"][:-1], {"row_id": 999999}]
    with pytest.raises(ValueError, match="unique legal launch"):
        I.jit(repeated, backend=backend, tuning={"fixed": bad}).prepare(a).compile()


def test_program_restores_shared_allocations_including_fills(program_target):
    backend, put, get = program_target
    values = np.arange(256 * 128, dtype=np.float32).reshape(256, 128)
    x = put(values.copy())
    call = I.jit(filled_updates, backend=backend, tuning={"budget": 3}).prepare(x)
    out, _ = call.result()
    out.fill(-7) if backend == "mojo" else out.fill_(-7)
    call.tune()
    np.testing.assert_array_equal(get(x), values)
    np.testing.assert_array_equal(get(out), np.full_like(values, -7))
    call.execute()
    np.testing.assert_array_equal(get(out), values + 3)
    np.testing.assert_array_equal(get(x), 2 * values + 3)
    assert call.tuning_report()["steps"][0]["op"] == "fill"
    if backend == "mojo":
        assert len(call.native_calls()) == 3


@pytest.mark.parametrize("target", ["mojo", "triton", "cutile"])
def test_budget_and_public_replay_across_output_allocation(target, monkeypatch, tmp_path):
    monkeypatch.delenv("INTENT_AUTOTUNE", raising=False)
    monkeypatch.delenv("INTENT_ALWAYS_COMPILE", raising=False)
    monkeypatch.setenv("INTENT_CACHE_DIR", str(tmp_path))
    x = np.random.default_rng(91).normal(size=(64, 256)).astype("float32")
    if target == "mojo":
        if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
            pytest.skip("requires Mojo")
    else:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        if target == "cutile":
            pytest.importorskip("cuda.tile")
        x = torch.from_numpy(x).cuda()
    jit = I.jit(allocated, backend=target, tuning={"budget": 2})
    run = jit.prepare(x)
    run.execute()
    report, = run.tuning_report()["steps"]
    plan = report["schedule"]
    assert len(plan["entries"]) == 2
    assert run.receipt["steps"][0] == run.steps[0].receipt
    structure, row = plan["winner"]
    pair = {"structure": structure, "row_id": row}
    fixed = I.jit(allocated, backend=target, tuning={"fixed": pair})
    expected = run.result()
    again = fixed.prepare(x)
    again.execute()
    trial, = again.tuning_report()["steps"]
    assert trial["runtime_identity"]["structures"] == report["runtime_identity"]["structures"]
    assert trial["runtime_identity"]["row_id"] == row
    assert len(trial["schedule"]["entries"]) == 1
    if target == "mojo":
        np.testing.assert_array_equal(again.result(), expected)
    else:
        torch.testing.assert_close(again.result(), expected, atol=0., rtol=0.)
    # Rebinding a new output must use the selected structure, even on a
    # fast call that does not construct a new prepared sequence.
    first = fixed(x)
    changed = x * 0.
    second = fixed(changed)
    if target == "mojo":
        np.testing.assert_array_equal(first, expected)
        np.testing.assert_allclose(second, 1. / 256)
    else:
        torch.testing.assert_close(first, expected, rtol=0., atol=0.)
        torch.testing.assert_close(second, torch.full_like(second, 1. / 256))


def test_automatic_program_has_one_budget_even_with_shared_updates(program_target, monkeypatch):
    from intentdsl.runtime.kir.binding.schedules import DEFAULT_BUDGET

    target, put, get = program_target
    a = np.arange(32 * 256, dtype="float32").reshape(32, 256)
    x = put(a.copy())
    op = I.jit(filled_updates, backend=target)
    call = op.prepare(x)
    call.tune()
    report = call.tuning_report()
    plan = report["schedule"]
    assert plan["family"] == "program"
    assert 1 <= len(plan["entries"]) <= plan["budget"] <= DEFAULT_BUDGET
    assert all(len(entry["steps"]) == 2 for entry in plan["entries"])
    assert not any("schedule" in step for step in report["steps"])
    assert report["steps"][0]["op"] == "fill"
    np.testing.assert_array_equal(get(x), a)
    call.execute()
    np.testing.assert_array_equal(get(x), a * 2 + 3)
    fresh = put(a.copy())
    replay = op.prepare(fresh)
    replay.compile()
    if len(plan["entries"]) > 1:
        assert replay.tuning_report()["schedule"]["cached"]
    replay.execute()
    np.testing.assert_array_equal(get(fresh), a * 2 + 3)
    assert replay.tuning_report()["schedule"]["winner"] == plan["winner"]
    # A change in the environment at prepare time still disables trials.
    monkeypatch.setenv("INTENT_AUTOTUNE", "0")
    disabled = op.prepare(put(a.copy()))
    disabled.execute()
    assert "schedule" not in disabled.tuning_report()
    assert not any("schedule" in step for step in disabled.tuning_report()["steps"])


def test_automatic_program_considers_complete_repeated_call_plans(program_target):
    from intentdsl.runtime.kir.binding.schedules import DEFAULT_BUDGET

    target, put, get = program_target
    data = put(np.zeros((256, 1024), dtype="float32"))
    call = I.jit(repeated, backend=target).prepare(data)
    call.execute()
    summary = call.tuning_report()["schedule"]
    assert 2 <= len(summary["entries"]) <= summary["budget"] <= DEFAULT_BUDGET
    assert all(e.get("samples_us") for e in summary["entries"])
    assert len(summary["winner"]) == 2
    np.testing.assert_array_equal(get(call.result()), np.full((256, 1024), 1 / 1024))
    fixed = I.jit(repeated, backend=target, tuning={"fixed": summary["winner"]})
    np.testing.assert_array_equal(get(fixed(data)), get(call.result()))
    launch = I.jit(repeated, backend=target, tuning="launch").prepare(data)
    assert "schedule" not in launch.tuning_report()
