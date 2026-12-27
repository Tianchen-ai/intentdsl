"""A split update is free to interleave only when the author's RMW allows it."""
from dataclasses import replace
import json
from itertools import permutations

import pytest

import intentdsl as I
from compiler_profiles import profile, specialize
from examples import scaled_fp8_splitk_atomic, scaled_fp8_splitk_matmul


@I.kernel
def accumulate_views(x: I.In[I.f16, ("M", "K", "P", "R")],
                     y: I.In[I.f16, ("K", "P", "R", "N")],
                     z: I.InOut[I.f16, ("M", "N")]):
    for j in I.parallel(y.dim(3)):
        for p in I.parallel(x.dim(2)):
            for i in I.parallel(x.dim(0)):
                term = I.contract(x[i, :, p, :], y[:, p, :, j], axes=((0, 1), (0, 1)), acc=I.f32)
                I.atomic.rmw(z, (i, j), I.cast(term, I.f16), op="add")


def compile_case(fn=scaled_fp8_splitk_atomic, target="cutile", sm=120,
                 sizes=(256, 384, 2, 3, 128), *, alias=False, **args):
    m, n, g, s, k = sizes
    shapes = [(m, g, s, k), (g, s, k, n), (m, n)]
    if fn != accumulate_views:
        shapes += [None, None]
    cc, ir = specialize(target, fn, shapes)
    cfg = profile(target, sm)
    options = cfg["exits"][target]["options"]
    options.update(args)
    if alias:
        facts = cc.configuration["exits"][target]["options"]["arguments"]
        facts[2]["alias_group"] = facts[1]["alias_group"]
        options["arguments"] = facts
    return cc.derive(cfg), ir


@pytest.mark.parametrize("fn,depth", [(scaled_fp8_splitk_atomic, 64), (accumulate_views, 32)])
def test_parallel_contractions_share_a_native_publication(fn, depth):
    compiler, ir = compile_case(fn)
    with compiler as c:
        block = c.compile(ir, exit="cutile", through="block@segments", text=True)
        assert b"block.rect_atomic_add" in block and b"block.rect_write" not in block
        assert block.count(b"scf.for ") == 1
        output = json.loads(c.compile(ir, exit="cutile"))
        assert output["grid"] == [2 * 3 * 3, 1, 1]
        row, = output["rows"]
        assert row["native"]["num_worker_warps"] == 4
        assert row["native"]["occupancy"] == 2
        src = output["source"]
        assert src.count("ct.mma(") == 1
        assert ".atomic_store_add(" in src and "ct.store(" not in src
        assert src.count("ct.load(") == 2
        assert "static_stride_dims" in src
        assert "ct.where(" not in src
        assert f"shape=(128,1,1,{depth})" in src
        assert src.index("ct.mma(") < src.rindex("ct.float16)") < src.index(".atomic_store_add(")
        stage = c.compile(ir, exit="cutile", through="cutile@callable", text=True)
        assert b"exits/cutile::rectangular-atomic-add" in stage
        key = f"block.atomic_panels = array<i64: 128, 128, {depth}, 4, 2>".encode()
        assert key in stage
        with pytest.raises(I.CompilationError):
            c.compile(stage.replace(key, key.replace(b", 4, 2>", b", 8, 1>")),
                      exit="cutile", after="cutile@callable")
    low, _ = compile_case(fn, registers=32768)
    with low as c:
        with pytest.raises(I.CompilationError):
            c.compile(stage, exit="cutile", after="cutile@callable")


@pytest.mark.parametrize("fn,k", [(scaled_fp8_splitk_atomic, 256), (accumulate_views, 128)])
@pytest.mark.parametrize("rows,sms,cache_mib,expected", [
    (4096, 170, 96, 512),     # 448 independent CTAs cover both resident groups
    (4096, 96, 96, 256),      # a smaller device needs only 224
    (4096, 170, 72, 512),     # 56 MiB right + 2 MiB left + 14 MiB destination
    (4096, 170, 71, None),
    (4096, 170, 0, None),
    (1024, 170, 96, None),    # all inputs and outputs already fit
    (3968, 170, 96, None),    # a partial last band would leave holes
])
def test_atomic_bands_require_a_wave_and_resident_slices(fn, k, rows, sms, cache_mib, expected):
    sizes = (rows, 14336, 4, 4, k)
    compiler, ir = compile_case(fn, sizes=sizes, sm_count=sms, l2_cache_bytes=cache_mib << 20)
    with compiler as c:
        block = c.compile(ir, exit="cutile", through="block@segments", text=True)
        assert block.count(b"block.rect_atomic_add") == 1
        assert block.count(b"scf.for ") == 1
        if expected:
            assert f"block.atomic_sweep_rows = {expected} : i64".encode() in block
        else:
            assert b"block.atomic_sweep_rows" not in block
        emitted = json.loads(c.compile(ir, exit="cutile"))
        assert emitted["grid"] == [(rows // 128) * 112 * 4, 1, 1]
        assert emitted["source"].count(".atomic_store_add(") == 1


@pytest.mark.parametrize("target,sm,opts", [
    ("triton", 90, {}), ("triton", 120, {}), ("cutile", 90, {}),
    ("cutile", 120, {"atomic_panel_updates": False}),
    ("cutile", 120, {"registers": 32768}),
    ("cutile", 120, {"dynamic_shared_per_block": 96 * 1024}),
])
def test_private_owners_are_one_permitted_interleaving(target, sm, opts):
    compiler, ir = compile_case(target=target, sm=sm, **opts)
    with compiler as c:
        block = c.compile(ir, exit=target, through="block@segments", text=True)
        assert block.count(b"scf.for ") == 2
        assert b"block.ordered_panels" in block and b"rect_atomic_add" not in block
        assert "atomic_store_add" not in json.loads(c.compile(ir, exit=target))["source"]


@pytest.mark.parametrize("reason", ["ordered", "alias", "overlap", "order", "old_value", "strict"])
def test_no_distribution_of_a_visible_update(reason):
    fn = scaled_fp8_splitk_atomic
    if reason == "ordered":
        fn = scaled_fp8_splitk_matmul
    elif reason in ("overlap", "order", "old_value"):
        old, new = {
            "overlap": (b"(m, n), update", b"(m, m), update"),
            "order": (b'order="relaxed"', b'order="acq_rel"'),
            "old_value": (b"I.atomic.rmw(", b"old = I.atomic.rmw("),
        }[reason]
        source = fn.source.replace(old, new)
        if reason == "old_value":
            source = source.rstrip() + b"\n                out[m, n] = old\n"
        assert source != fn.source
        fn = replace(fn, source=source)
    cc, ir = compile_case(fn, alias=reason == "alias")
    if reason == "strict":
        ir = ir.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
    with cc as c:
        block = c.compile(ir, exit="cutile", through="block@segments", text=True)
        assert b"rect_atomic_add" not in block
        if reason != "ordered":
            assert b"block.ordered_panels" not in block


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_rounded_contributions_add_to_nonzero_storage(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 12):
        pytest.skip("requires FP8 CUDA")
    from rvv_support import require_backend
    require_backend(target)
    # Each element may see a different serial order. Check membership in
    # the exact set of legal FP16 outcomes, including the incoming value.
    x = torch.zeros((128, 2, 3, 128))
    y = torch.zeros((2, 3, 128, 256))
    x[:, 1, :, 0] = torch.tensor([16., 1., 16.])
    y[1, :, 0, :] = torch.tensor([256., 1., -256.])[:, None]
    y[1, :, 0, 1::2] = torch.tensor([.125, -3., .4375])[:, None]
    a, b = (v.to(torch.float8_e4m3fn).cuda() for v in (x, y))
    out = (torch.arange(128 * 256, device="cuda").reshape(128, 256) % 11).half()
    possibilities = []
    contributions = torch.einsum("misk,iskn->smn", x, y).half().cuda()
    for order in permutations(contributions.unbind()):
        ref = out.clone()
        for value in order:
            ref += value
        possibilities.append(ref)
    I.jit(scaled_fp8_splitk_atomic, backend=target)(a, b, out, -2., -.5)
    assert (torch.stack(possibilities) == out).any(0).all()


@pytest.mark.parametrize("halves", [False, True])
def test_wide_atomic_sweep_visits_every_split_once(halves):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires register-fed CUDA matrix products")
    from rvv_support import require_backend
    require_backend("cutile")

    # Three independent updates with distinct values per row, column and
    # split. Integer products and all partial sums are exact in binary16.
    m, n = 4096, 12288
    row = torch.arange(m, device="cuda")[:, None] % 7
    col = torch.arange(n, device="cuda")[None, :] % 3
    parts = torch.arange(1, 4, device="cuda")
    a = torch.zeros(m, 1, 3, 128, device="cuda")
    b = torch.zeros(1, 3, 128, n, device="cuda")
    a[:, 0, :, 0] = row + parts
    b[0, :, 0, :] = col + parts[:, None]
    z = torch.full((m, n), 5, dtype=torch.float16, device="cuda")
    if halves:
        I.jit(accumulate_views, backend="cutile")(a.half(), b.half(), z)
    else:
        dtype = torch.float8_e4m3fn
        I.jit(scaled_fp8_splitk_atomic, backend="cutile")(a.to(dtype), b.to(dtype), z, .5, 2.)
    for offset in range(0, m, 512):
        block = row[offset:offset + 512]
        expected = 5 + sum((block + i) * (col + i) for i in (1, 2, 3))
        torch.testing.assert_close(z[offset:offset + 512], expected.half(), rtol=0, atol=0)
