"""An observation domain must not replace the reduction domain."""
import json

import numpy as np
import pytest

import intentdsl as I
from compiler_profiles import profile, specialize
from examples import attention_entropy, attention_statistics, interval_mass


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("defect", ["missing", "rank", "strides"])
def test_low_level_binding_rejects_incomplete_output_layouts(backend, defect):
    q = (2, 8, 1024, 64)
    cc, _ = specialize(backend, attention_entropy, [q] * 4 + [q[:-1], None])
    facts = cc.configuration["exits"][backend]["options"]["arguments"]
    if defect == "missing":
        del facts[4]
    elif defect == "rank":
        facts[4]["strides"].pop()
    else:
        facts[4]["strides"][-1] = None
    ir = I.canonical_ir(attention_entropy, by_members=True)
    cfg = profile(backend, 90)
    cfg["exits"][backend]["options"]["arguments"] = facts
    with cc.derive(cfg) as c, pytest.raises(I.CompilationError):
        c.compile_runtime(ir, exit=backend)


def compile_case(target, rows=1024, width=None, rewrite=None, by_members=False):
    dims = (1, 8, rows, 64)
    shapes = [dims] * 4 + [dims[:-1]] * 4 + [None] * 3
    cc, ir = specialize(target, interval_mass, shapes)
    if by_members:
        ir = I.canonical_ir(interval_mass, by_members=True)
    if rewrite:
        changed = rewrite(ir)
        assert changed != ir
        ir = changed
    gpu = target in ("triton", "cutile")
    stage = "dsa@supplied" if target == "bangc" else "cpu@vectorized"
    cfg = profile(target) if gpu else {"exits": {target: {"options": {}}}}
    if target == "mojo":
        cfg["exits"][target]["options"].update(
            workers=8, vector_bits=512, vector_registers=32, calibration="x86")
    if width:
        cfg["exits"][target]["options"]["segment_width"] = width
    with cc.derive(cfg) as compiler:
        if gpu:
            stage = target + "@fragments"
        panel = compiler.compile(ir, exit=target, through=stage, text=True)
        native = json.loads(compiler.compile(ir, exit=target))["source"]
    return panel, native


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("rows", [257, 1024])
@pytest.mark.parametrize("by_members", [False, True])
def test_observable_reuses_both_gpu_products(backend, rows, by_members):
    ir, src = compile_case(backend, rows, by_members=by_members)
    # Prefix and diagonal paths each perform one score and one value product.
    assert ir.count(b"tile_dot") == 4
    assert src.count("tl.dot(" if backend == "triton" else "ct.mma(") == 4
    assert ("tl.where(" if backend == "triton" else "ct.where(") in src


@pytest.mark.parametrize("program,fields,scalars,n,local", [
    (attention_statistics, 3, 1, 2048, True),
    (attention_statistics, 3, 1, 2045, False),
    (interval_mass, 4, 3, 2048, False),
])
def test_independent_panel_predicates_keep_ordinary_invariant_motion(program, fields, scalars, n, local):
    from compiler_profiles import segment_config

    shape = (2, 8, n, 128)
    cc, _ = specialize("triton", program, [shape] * 4 + [shape[:-1]] * fields + [None] * scalars)
    cfg = profile("triton", 120)
    cfg["exits"]["triton"]["options"].update(range_licm_abi=True)
    cfg["nodes"] = segment_config("triton", "128x64")["nodes"]
    with cc.derive(cfg) as compiler:
        ir = I.canonical_ir(program, by_members=True)
        native = json.loads(compiler.compile(ir, exit="triton"))["source"]
    assert native.count("disable_licm=True") == (2 if local else 0)


@pytest.mark.parametrize("program,fields,scalars", [
    (attention_statistics, 3, 1), (interval_mass, 4, 3),
])
def test_warp_prefix_counts_each_output_and_honors_fixed_controls(program, fields, scalars):
    from compiler_profiles import segment_config

    shape = (2, 8, 2048, 128)
    shapes = [shape] * 4 + [shape[:-1]] * fields + [None] * scalars
    cc, _ = specialize("triton", program, shapes)
    ir = I.canonical_ir(program, by_members=True)

    def transfers(cache, **policies):
        cfg = profile("triton", 120)
        options = cfg["exits"]["triton"]["options"]
        options.pop("host_descriptors")
        options.update(host_descriptor_abi=True, registers=65536, l2_cache_bytes=cache)
        cfg["nodes"] = segment_config("triton", "128x64", **policies)["nodes"]
        with cc.derive(cfg) as c:
            data = json.loads(c.compile(ir, exit="triton"))
        return bool(data.get("host_descriptors"))

    # Two independent K/V views and one launch wave of Q, output,
    # and scalar stores. Even the last observable must fit.
    needed = 2 * 2 * 2048 * 128 * 2 + 170 * 128 * (2 * 128 * 2 + fields * 4)
    assert not transfers(needed)
    assert transfers(needed - 1)
    assert transfers(96 << 20, **{"joint-moment": True})
    assert transfers(96 << 20, **{"segment-transfers": True})


@pytest.mark.parametrize("backend", ["mojo", "bangc"])
@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("by_members", [False, True])
def test_observation_restricts_one_member_term(backend, width, by_members):
    ir, src = compile_case(backend, width=width, by_members=by_members)
    assert ir.count(b'"restrict", "weight"') == 1
    assert b'["ge", 9]' in ir and b'["lt", 10]' in ir
    if backend == "bangc":
        assert ir.count(b'"dsa.panel_contract"') == 2 and "__bang_conv(" in src
    else:
        assert b"cpu.segment_panel" in ir or b"cpu.score_panel" in ir


@pytest.mark.parametrize("kernel,count", [(attention_statistics, 4), (interval_mass, 5)])
@pytest.mark.parametrize("enabled", [True, False])
def test_coupled_collective_matches_field_arity(kernel, count, enabled):
    from compiler_profiles import segment_config
    shape = (1, 4, 513, 64)
    shapes = [shape] * 4 + [shape[:-1]] * (count - 1) + [None] * (3 if count == 5 else 1)
    cc, ir = specialize("cutile", kernel, shapes)
    cfg = segment_config("cutile", "64x64")
    cfg["exits"]["cutile"]["options"]["joint_row_sums"] = enabled
    with cc.derive(cfg) as compiler:
        source = json.loads(compiler.compile(ir, exit="cutile"))["source"]
    assert source.count(f"def add_fields_{count}(") == int(enabled)
    assert source.count("ct.reduce((") == (2 if enabled else 0)
    assert source.count("ct.sum(") == (0 if enabled else 2 * count)
    assert source.count("ct.mma(") == 4


@pytest.mark.parametrize("sm,arity,rest", [(90, (4,), 1), (120, (3, 2), 0)])
def test_extra_observable_retains_full_collectives_that_fit(sm, arity, rest):
    from compiler_profiles import segment_config
    shape = (1, 1, 257, 64)
    shapes = [shape] * 4 + [shape[:-1]] * 4 + [None] * 3
    cc, ir = specialize("cutile", interval_mass, shapes)
    cfg = profile("cutile", sm)
    cfg["exits"]["cutile"]["options"]["registers"] = 65536
    cfg["nodes"] = segment_config("cutile", "64x128")["nodes"]
    with cc.derive(cfg) as compiler:
        source = json.loads(compiler.compile_runtime(ir, exit="cutile")[0])["source"]
    # Each boundary and prefix has five reductions of 8192 FP32 values.
    assert source.count("ct.mma(") == 4
    assert source.count("ct.sum(") == 2 * rest
    assert source.count("ct.reduce((") == 2 * len(arity)
    for n in arity:
        assert source.count(f",1,add_fields_{n},") == 2


def test_segment_callback_choice_is_static():
    assert I.canonical_ir(interval_mass) == I.canonical_ir(interval_mass, by_members=False)
    assert I.canonical_ir(interval_mass) != I.canonical_ir(interval_mass, by_members=True)


def test_disjoint_bounds_are_not_an_intersection():
    ir, _ = compile_case("mojo", rows=257, rewrite=lambda s: s.replace(b'"bit_and"', b'"bit_or"'))
    assert b'"restrict"' not in ir


@pytest.mark.parametrize("target,syntax", [("triton", "tl"), ("cutile", "ct")])
def test_only_shorten_bounds_with_a_signed_range_proof(target, syntax):
    # The coordinate has a bounded domain. An arbitrary i64 argument does
    # not, even when the observed sequence happens to be short.
    _, normal = compile_case(target, rows=257)
    _, wide = compile_case(target, rows=257, rewrite=lambda s: s.replace(b"i32", b"i64"))
    for bound in ("v9", "v10"):
        assert f"({bound},{syntax}.int32)" in normal
        assert f"({bound},{syntax}.int32)" not in wide
        assert f"({bound},{syntax}.int64)" in wide


def test_misaligned_statistic_pitch_does_not_disable_matrix_transfers():
    torch = pytest.importorskip("torch")
    pytest.importorskip("cuda.tile")
    from intentdsl.runtime.cutile.binding.target import Target
    from compiler_profiles import segment_config

    shape = (2, 4, 4093, 128)
    buffers = [torch.empty((2, 4, 9, 128), dtype=torch.float16) for _ in range(4)]
    observed = torch.empty(shape[:-1], dtype=torch.float32)
    assert observed.stride(1) * observed.element_size() % 16 != 0
    device = torch.device("cuda:0")
    assert Target().profile(device, [*buffers, observed])[-1]
    assert not Target().profile(device, [*buffers, observed.view(-1)[1:]])[-1]
    assert not Target().profile(device, [*buffers, buffers[1]])[-1]
    cc, ir = specialize("cutile", interval_mass, [shape] * 4 + [shape[:-1]] * 4 + [None] * 3)
    cfg = segment_config("cutile", "128x64")
    for pitch in (128, 129):
        args = cc.configuration["exits"]["cutile"]["options"]["arguments"]
        args[1]["strides"] = [4*4093*pitch, 4093*pitch, pitch, 1]
        with cc.derive(cfg) as compiler:
            source = json.loads(compiler.compile(ir, exit="cutile"))["source"]
        reads = [line for line in source.splitlines() if "ct.load(" in line]
        assert len(reads) == 5
        for line in reads:
            aligned = pitch == 128 or "ct.load(v1," not in line
            assert f"allow_tma={aligned}" in line
        assert all("allow_tma=False" in s for s in source.splitlines() if "ct.store(" in s)


@pytest.mark.parametrize("target", ["mojo", "triton", "cutile"])
@pytest.mark.parametrize("width", [64, 128])
def test_observed_mass_does_not_renormalize_the_row(width, target):
    n = 257
    rng = np.random.default_rng(271)
    q, k, v = (rng.normal(size=(1, 1, n, 64)).astype("float16") for _ in range(3))
    # Uniform rows have an exact analytic answer. On the others, the
    # maximum moves twice, once inside and once outside the interval.
    q.fill(0)
    q[..., 1::2, 0] = 8
    k[..., 0] = 0
    k[..., 79, 0] = 4
    k[..., 192, 0] = 8
    if target == "mojo":
        import os
        import shutil
        if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
            pytest.skip("requires Mojo")
        config = {"exits": {"mojo": {"options": {"segment_width": width}}}}
        args = q, k, v, 0.125
    else:
        from compiler_profiles import segment_config
        from rvv_support import require_backend
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        require_backend(target)
        config = segment_config(target, f"64x{width}")
        args = *(torch.from_numpy(x).cuda() for x in (q, k, v)), 0.125

    def host(values):
        return tuple(t.detach().cpu().numpy() if hasattr(t, "detach") else t for t in values)

    base = host(I.jit(attention_statistics, backend=target, configuration=config)(*args))
    observe = I.jit(interval_mass, backend=target, configuration=config)
    score = (q.astype("float64") @ k.astype("float64").swapaxes(-1, -2)) / 8
    score[..., np.triu(np.ones((n, n), bool), 1)] = -np.inf
    w = np.exp(score - score.max(-1, keepdims=True))
    p = w / w.sum(-1, keepdims=True)
    pos = np.arange(n)
    for lo, hi in ((47, 138), (138, 47), (-10, 73), (192, 399), (64, 64)):
        *other, mass = host(observe(*args, lo, hi))
        for actual, expected in zip(other, base, strict=True):
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        wanted = p[..., (pos >= lo) & (pos < hi)].sum(-1)
        np.testing.assert_allclose(mass, wanted, atol=1e-6, rtol=1e-6)
    # In a row with uniform scores, an illegal rewrite that also masked
    # the denominator would return one, not this fraction.
    assert abs(observe(*args, 47, 138)[-1][0, 0, 256] - 91 / 257) < 1e-6
