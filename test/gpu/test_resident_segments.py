"""A complete scalar record fold can reuse the row for its final map."""
import json

import pytest
import intentdsl as I
from compiler_profiles import profile, segment_config, specialize
from examples import classification_gradient, classification_gradient_f32


@I.fn
def moments(x):
    return I.record(total=I.sum(x, axis=0), energy=I.sum(x * x, axis=0))


@I.fn
def combine(a, b):
    return I.record(total=a.total + b.total, energy=a.energy + b.energy)


@I.kernel
def recenter(x: I.In[I.f32, ("M", "N")], energy: I.Out[I.f32, ("M",)],
             out: I.Out[I.f32, ("M", "N")], scale: I.f32):
    for r in I.parallel(x.dim(0)):
        v = x[r, :]
        state = I.region_fold((v,), axis=0, identity=I.record(total=I.f32(0), energy=I.f32(0)),
                              summarize=moments, combine=combine)
        energy[r] = state.energy
        out[r, :] = v - state.total * scale


def lower(target, n, *, fn=classification_gradient, stride=1, registers=65536, strict=False,
          allow_tma=True):
    rows = 9
    shapes = ([(rows, n)] + [(rows,)] * 3 if fn is classification_gradient
              else [(rows, n), (rows,), (rows, n), None])
    cc, ir = specialize(target, fn, shapes)
    cfg = profile(target)
    opts = cfg["exits"][target]["options"]
    opts.update(registers=registers, allow_tma=allow_tma,
                arguments=cc.configuration["exits"][target]["options"]["arguments"])
    opts["arguments"][0]["strides"] = [stride * n, stride]
    if strict:
        opts["fpmath_mode"] = "strict"
    with cc.derive(cfg) as c:
        text = c.compile(ir, exit=target, through="block@normalized", text=True).decode()
        return text, json.loads(c.compile(ir, exit=target))


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("fn", [classification_gradient, recenter])
def test_complete_fold_and_map_share_a_row(target, fn):
    ir, p = lower(target, 32768, fn=fn)
    assert "block.resident_row" in ir and "scf.for " not in ir
    assert ir.count('"block.tile_read"') == (3 if fn is classification_gradient else 1)
    if fn is classification_gradient:
        assert p["source"].count(".exp(") == 1
    if target == "cutile":
        assert p["source"].count("ct.load(") == p["source"].count("ct.store(") == 1
        # A full resident row is large enough to stage once, while its
        # destination stays a direct store. There is no software pipeline.
        read, = (line for line in p["source"].splitlines() if "ct.load(" in line)
        write, = (line for line in p["source"].splitlines() if "ct.store(" in line)
        assert "allow_tma=True" in read
        assert "allow_tma=False" in write
        _, direct = lower(target, 32768, fn=fn, allow_tma=False)
        assert direct["source"].count("ct.load(") == 1
        assert "allow_tma=True" not in direct["source"]
        assert p["rows"][0]["native"]["num_worker_warps"] == 8
    else:
        assert p["rows"][0]["native"]["num_warps"] >= 16


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("n,opts", [(32769, {}), (65536, {}), (32768, {"registers": 32768}),
                                     (32768, {"stride": 2}), (32768, {"strict": True})])
def test_sweep_stays_partitioned_outside_the_contract(target, n, opts):
    ir, _ = lower(target, n, **opts)
    assert "block.resident_row" not in ir and "scf.for " in ir


def row_choice(fn, sm, n, *, force=None):
    cc, ir = specialize("triton", fn, [(8192, n)] + [(8192,)] * 3)
    cfg = profile("triton", sm)
    if force:
        cfg["nodes"] = segment_config("triton", force)["nodes"]
    with cc.derive(cfg) as c:
        _, report = c.compile(ir, exit="triton", explain=True)
    chosen = next(d["structure"] for d in report["decisions"]
                  if d["family"].endswith("::segment-partition"))
    terms = {e["details"]["candidate"]: e["details"]["terms"]
             for e in report["events"] if e["action"] == "candidate"}
    return chosen, terms


def test_coordinate_pressure_prices_both_schedules_and_preserves_overrides():
    chosen, terms = row_choice(classification_gradient, 120, 32768)
    assert chosen == "1x8192"
    full, short = terms["1x32768"], terms[chosen]
    assert full["bytes"]["value"] < short["bytes"]["value"]
    assert full["row_panel_words"]["value"] == 3 * 32768
    assert full["estimated_spill_bytes"]["value"] > 0
    assert short["estimated_spill_bytes"]["value"] == 0
    assert row_choice(classification_gradient, 120, 32768, force="1x32768")[0] == "1x32768"


@pytest.mark.parametrize("fn,sm,n", [(classification_gradient, 90, 32768),
                                      (classification_gradient, 120, 16384),
                                      (classification_gradient_f32, 120, 32768)])
def test_coordinate_pressure_is_not_a_blanket_width_cap(fn, sm, n):
    chosen, terms = row_choice(fn, sm, n)
    assert chosen == f"1x{n}"
    assert terms[chosen].get("estimated_spill_bytes", {}).get("value", 0) == 0


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("n", [32768, 32769])
def test_uniform_function_argument_and_independent_row_image(target, n):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    # Exact integer moments isolate any row or lane indexing errors.
    v = ((torch.arange(7 * n, device="cuda") % 9) - 3).float().reshape(7, n)
    energy = torch.empty(7, device="cuda")
    out = torch.empty_like(v)
    fn = I.jit(recenter, backend=target)
    for scale in (2. ** -15, -0.5):
        fn(v, energy, out, scale)
        torch.testing.assert_close(energy, (v * v).sum(1), atol=0, rtol=0)
        torch.testing.assert_close(out, v - v.sum(1, keepdim=True) * scale, atol=0, rtol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_inplace_scalar_capture_and_ties(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    n = 32768
    data = torch.randn((5, n), device="cuda", dtype=torch.bfloat16)
    data[1, :] = 1
    data[2, 8191:8193] = 11
    data[3, -1] = 11
    data[4, 3] = data[4, -1] = 11
    labels = torch.tensor([-100, n - 1, 8192, 0, n - 1], dtype=torch.int64, device="cuda")
    x = data.clone()
    loss = torch.empty(5, device="cuda")
    pred = torch.empty_like(labels)
    I.jit(classification_gradient, backend=target)(x, labels, loss, pred)
    ref = torch.nn.functional.cross_entropy(data.double(), labels, reduction="none")
    grad = data.double().softmax(-1) - torch.nn.functional.one_hot(labels.clamp_min(0), n)
    grad[0] = 0
    torch.testing.assert_close(loss, ref.float(), rtol=1.e-5, atol=1.e-5)
    torch.testing.assert_close(x, grad.bfloat16(), rtol=.008, atol=2.e-6)
    assert pred.tolist() == [-1, 0, 8191, n - 1, 3]
