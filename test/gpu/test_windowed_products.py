"""Contiguous rectangles in grouped windows and successive panel products."""

import json
import math
import re

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples import mamba_chunk_scan, mamba_chunk_state, seeded_chunk_scan


@I.kernel
def batched_product_update(a: I.In[I.bf16, ("B", "M", "K")],
                           b: I.In[I.bf16, ("B", "N", "K")],
                           init: I.In[I.f32, ("B", "M", "N")],
                           dst: I.Out[I.f32, ("B", "M", "N")]):
    for i in I.parallel(a.dim(0)):
        dst[i, :, :] = I.matmul(a[i, :, :], b[i, :, :], transpose_rhs=True,
                                init=init[i, :, :], acc=I.f32)


@pytest.mark.parametrize("target", ["cutile", "triton"])
def test_explicit_matrix_seed_is_applied_once_across_three_panels(target):
    shapes = [(2, 128, 96), (2, 32, 96), (2, 128, 32), (2, 128, 32)]
    cc, ir = specialize(target, batched_product_update, shapes)
    with cc.derive(profile(target)) as c:
        norm = c.compile(ir, exit=target, through="block@normalized", text=True)
        assert norm.count(b'"block.tile_dot"') == 1
        assert norm.index(b"%arg2,", norm.index(b'"block.tile_program"')) < norm.index(b"scf.for")
        assert b"arith.addf" not in norm
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    gen = torch.Generator().manual_seed(770)
    lhs, rhs = [torch.randint(-2, 3, s, generator=gen).bfloat16() for s in shapes[:2]]
    initial = torch.arange(math.prod(shapes[2]), dtype=torch.float32).reshape(shapes[2]) / 8
    expected = lhs.float() @ rhs.mT.float() + initial
    result = I.jit(batched_product_update, backend=target)(lhs.cuda(), rhs.cuda(), initial.cuda())
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("extent,groups", [(256, 8), (127, 32)])
def test_mapped_panel_cost_separates_shared_inputs_from_tile_requests(target, extent, groups):
    chunks, heads, rows, cols = 8, 32, 64, 128
    dt = (1, heads, chunks, extent)
    shapes = [(1, chunks * extent, groups, cols), (1, chunks * extent, heads, rows),
              dt, dt, (1, chunks, heads, rows, cols)]
    cc, ir = specialize(target, mamba_chunk_state, shapes)
    with cc.derive(profile(target)) as kernel:
        _, report = kernel.compile(ir, exit=target, through="block@decided", explain=True)
    candidates = {d["candidate"]: d for e in report["events"] if e["action"] == "candidate"
                  and "serial_panel_bytes_per_sm" in (d := e["details"]).get("terms", {})}
    assert {"64x64x32", "64x64x64", "64x128x64"} <= candidates.keys()
    for name, details in candidates.items():
        m, n, k = map(int, name.split("x"))
        terms = {key: term["value"] for key, term in details["terms"].items()}
        batches = chunks * heads
        jobs = batches * math.ceil(rows / m) * math.ceil(cols / n)
        waves = math.ceil(jobs / 132)
        assert "sync" not in details["machine_versions"]
        assert terms["member_read_bytes"] == jobs * (8 * extent + 4)
        assert terms["operand_bytes"] == terms["member_read_bytes"] + 2 * batches * extent * (
            rows * math.ceil(cols / n) + cols * math.ceil(rows / m))
        assert terms["input_footprint"] == chunks * extent * (
            heads * (2 * rows + 8) + groups * 2 * cols)
        assert terms["output_bytes"] == batches * rows * cols * 4
        assert terms["panel_load_issues"] == waves * (4 * math.ceil(extent / k) + 1)
        hint = terms["pipeline_residency_hint"]
        assert terms["serial_panel_bytes_per_sm"] == math.ceil(waves / hint) * (
            math.ceil(extent / k) * (2 * (m + n) + 8) * k + 4)
    if extent == 256:
        assert candidates["64x64x64"]["predicted_ns"] == candidates["64x64x32"]["predicted_ns"]
        assert not candidates["64x64x32"]["selected"]


def lower(target, kernel, extent=256, *, enabled=None, guard=None,
          transposed=False, shortened=False, explain=False, seed=None):
    length = 2 * extent - int(shortened)
    x = (1, length, 8, 64)
    a = (1, length, 2, 128)
    dt = (1, 8, 2, extent)
    state = (1, 2, 8, 64, 128)
    if kernel is mamba_chunk_state:
        shapes = [a, x, dt, dt, state]
    else:
        shapes = [(1, 2, 2, extent, extent), x, dt, dt, a, state, (8,), x]
    if seed:
        kernel = seeded_chunk_scan
    cc, ir = specialize(target, kernel, shapes)
    cfg = profile(target)
    switches = {"encoded-panels": enabled, "guard-zero-panels": guard}
    cfg["nodes"] = {"block": {"optimizations": {
        "levels/execution/block::" + key: val
        for key, val in switches.items() if val is not None
    }}}
    if transposed:
        args = cc.configuration["exits"][target]["options"]["arguments"]
        args[4]["strides"][-2:] = [1, 2]
        cfg["exits"][target]["options"]["arguments"] = args
    with cc.derive(cfg) as c:
        if seed is not None:
            return (c.compile(ir, exit=target, through="block@normalized", text=True),
                    json.loads(c.compile_runtime(ir, exit=target)[0]))
        if explain:
            _, report = c.compile(ir, exit=target, explain=True)
            return {d["candidate"]: d for e in report["events"]
                    if e["action"] == "candidate" and
                    "strip_read_ns" in (d := e["details"]).get("terms", {})}
        selected = c.compile(ir, exit=target, through="block@decided", text=True)
        return selected, json.loads(c.compile_runtime(ir, exit=target)[0])


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("depth", [128, 256])
def test_multi_product_pricing_counts_each_projection_before_conversion(target, depth):
    choices = lower(target, mamba_chunk_scan, depth, guard=False, explain=True)
    launch = []
    for m in (64, 128):
        item = choices[f"owners-{m}"]
        terms = {key: value["value"] for key, value in item["terms"].items()}
        tiles = 2 * depth * 8 // m
        # A BF16 panel, the FP32 state before narrowing, a BF16 score
        # panel, two column vectors and a BF16 value panel. The shared
        # row, residual and output projection are outside both K loops.
        first = m * 128 * 2 + 64 * 128 * 4
        second = depth * (m * 2 + 2 * 4 + 64 * 2)
        other = m * 4 + m * 64 * 2 + 4
        assert terms["panel_bytes"] == tiles * (first + second + other)
        assert terms["strip_output_bytes"] == tiles * m * 64 * 2
        assert terms["contraction_steps"] == (depth + 128) // 32
        launch.append(item["predicted_ns"] - terms["strip_write_ns"] -
                      max(terms["strip_read_ns"], terms["strip_issue_ns"]))
    assert launch[0] > 0 and launch[0] == pytest.approx(launch[1])


@pytest.mark.parametrize("target", ["cutile", "triton"])
def test_encoded_window_uses_the_chosen_matrix_transfer(target):
    ir, native = lower(target, mamba_chunk_state, enabled=True)
    control, plain = lower(target, mamba_chunk_state, enabled=False)
    assert b"block.encoded_panel" in ir and b"block.encoded_panel" not in control
    assert native["grid"] == plain["grid"]
    _, default = lower(target, mamba_chunk_state)
    assert default["source"] == (native if target == "cutile" else plain)["source"]
    if target == "cutile":
        assert "static_stride_dims=" in native["source"]
        assert native["source"].count("ct.load(") == 4
        assert native["source"].count("ct.gather(") == 1  # scalar end coefficient
        assert plain["source"].count("ct.gather(") == 5
    else:
        assert native["source"].count(".load([") == 2
        assert ".load([" not in plain["source"]


def test_window_remainder_retains_its_mask():
    _, unaligned = lower("cutile", mamba_chunk_state, extent=127)
    assert "ct.gather(" in unaligned["source"] and "mask=" in unaligned["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_window_map_uses_the_variation_of_each_operand(target):
    shapes = [(1, 512, 2, 128), (1, 512, 8, 64), (1, 8, 2, 256),
              (1, 8, 2, 256), (1, 2, 8, 64, 128)]
    cc, ir = specialize(target, mamba_chunk_state, shapes)
    with cc.derive(profile(target)) as kernel:
        formed = kernel.compile(ir, exit=target, through="block@formed", text=True)

        def placed(algorithm):
            return kernel.compile(algorithm, exit=target, after="block@formed",
                                  through="block@normalized", text=True)

        reduced = placed(formed)
        # Read the matrix element before exp in the second map. It must
        # retain both axes even with the same arithmetic and launch shape.
        basis = re.search(rb"(%\w+) = arith.extf .*? : bf16 to f32", formed)
        assert basis
        changed = re.sub(rb"math.exp %\w+", b"math.exp " + basis[1], formed, count=1)
        assert changed != formed
        full = placed(changed)
        assert re.search(rb"math.exp .*? : tensor<\d+xf32>", reduced)
        shape = re.search(rb"arith.extf .*? to (tensor<\d+x\d+xf32>)", full)
        assert shape and re.search(rb"math.exp .*? : " + re.escape(shape[1]), full)
        assert reduced.count(b'"block.tile_dot"') == full.count(b'"block.tile_dot"') == 1


def test_constant_unsigned_divisors_lower_independently_of_view_specialization():
    _, native = lower("cutile", mamba_chunk_state)
    src = native["source"]
    assert ">>" in src and "//" not in src and "%" not in src
    assert "ct.mma(" in src and src.count("ct.load(") == 4


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("cols", [32, 64, 128])
def test_mapped_operand_orientation_requires_a_complete_native_group(target, cols):
    shapes = [(1, 2048, 8, cols), (1, 2048, 32, 64), (1, 32, 8, 256),
              (1, 32, 8, 256), (1, 8, 32, 64, cols)]
    cc, ir = specialize(target, mamba_chunk_state, shapes)
    cfg = profile(target)
    cfg["nodes"] = {"block": {
        "decisions": {"levels/execution/block::contraction": {"candidate": f"64x{cols}x64"}},
    }}
    def variant(settings):
        with cc.derive(settings) as c:
            return json.loads(c.compile_runtime(ir, exit=target)[0])

    regular = variant(cfg)
    cfg["nodes"]["block"]["optimizations"] = {
        "levels/execution/block::orient-mapped-product": False,
    }
    control = variant(cfg)
    assert regular["grid"] == control["grid"]
    if target == "cutile" and cols >= 64:
        assert regular["source"].count("ct.transpose(") == 2
        assert control["source"].count("ct.transpose(") == 1
        assert regular["source"].count("ct.mma(") == 1
    else:
        assert regular["source"] == control["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("extent", [64, 256])
def test_complete_window_proof_reaches_the_arithmetic_mask(target, extent):
    x = (1, 2 * extent, 8, 64)
    dt = (1, 8, 2, extent)
    shapes = [(1, 2, 2, extent, extent), x, dt, dt, (1, 2 * extent, 2, 128),
              (1, 2, 8, 64, 128), (8,), x]
    cc, ir = specialize(target, mamba_chunk_scan, shapes)
    cfg = profile(target)
    cfg["nodes"] = {"block": {"optimizations": {
        "levels/execution/block::guard-zero-panels": True,
    }}}
    with cc.derive(cfg) as kernel:
        result = kernel.compile(ir, exit=target, through="block@normalized", text=True)
    # The two products keep their reduction order. Positions within a
    # full window cannot broadcast, even when used by the triangular
    # predicate instead of an address.
    assert result.count(b'"block.tile_dot"') == 2
    selects = [s for s in result.splitlines() if b"arith.select" in s]
    assert len(selects) == 1 and b"xf32>" in selects[0]
    assert b"arith.cmpi sge" in result
    if extent == 256:
        _, second, _ = result.split(b'"block.tile_dot"')
        active, inactive = second.split(b"scf.if")[1].split(b"} else {")
        assert b"math.exp" in active and b"arith.select" in active
        assert b"math.exp" not in inactive and b"scf.yield" in inactive


def test_mapped_operand_respects_nonsquare_output_and_grouped_views():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires an SM90 device with register matrix operands")
    pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(81)

    def sample(shape):
        return (torch.randint(-2, 3, shape, generator=rng) / 4).to("cuda", torch.bfloat16)

    basis = sample((1, 512, 2, 128))
    x = sample((1, 512, 8, 64))
    dt = sample((1, 8, 2, 256)).float()
    decay = torch.zeros_like(dt)
    panel = basis.double().repeat_interleave(4, dim=2).reshape(1, 2, 256, 8, 128).transpose(2, 3)
    rows = x.double().reshape(1, 2, 256, 8, 64).transpose(2, 3)
    reference = rows.mT @ (panel * dt.double().transpose(1, 2)[..., None])
    for enable in (True, False):
        cfg = {"nodes": {"block": {
            "decisions": {"levels/execution/block::contraction": {"candidate": "64x128x64"}},
            "optimizations": {"levels/execution/block::orient-mapped-product": enable},
        }}}
        state = torch.full(reference.shape, torch.nan, dtype=torch.float32, device=x.device)
        I.jit(mamba_chunk_state, backend="cutile", configuration=cfg)(basis, x, dt, decay, state)
        torch.testing.assert_close(state.double(), reference, atol=0, rtol=0)


@pytest.mark.parametrize("target", ["cutile", "triton"])
def test_panel_guard_can_be_isolated_from_transfer_selection(target):
    _, default = lower(target, mamba_chunk_scan)
    assert ("else:" in default["source"]) == (target == "cutile")
    plain_ir, plain = lower(target, mamba_chunk_scan, guard=False)
    assert b"block.guard_zero_panels" not in plain_ir and "else:" not in plain["source"]
    assert plain["grid"] == default["grid"]
    if target == "cutile":
        assert plain["source"].count("ct.load(") == default["source"].count("ct.load(")
        assert plain["source"].count("ct.mma(") == 2


@pytest.mark.parametrize("target", ["cutile", "triton"])
def test_explicit_accumulator_is_the_only_license_to_move_the_outer_add(target):
    plain_ir, plain = lower(target, mamba_chunk_scan, seed=False)
    fused_ir, seeded = lower(target, mamba_chunk_scan, seed=True)
    assert plain["grid"] == seeded["grid"]
    assert plain["source"] == lower(target, mamba_chunk_scan)[1]["source"]
    # This short grid selects one native group. The explicit zero
    # suffix has its own static dot site and inherits the active carry.
    split = target == "triton"
    for ir, use_seed in [(plain_ir, False), (fused_ir, True)]:
        assert ir.count(b'"block.tile_dot"') == 2 + split
        loops = re.findall(rb"(%\w+) = scf.for .*?iter_args\(%\w+ = (%\w+)\)", ir)
        assert len(loops) == 2 + split
        if split:
            assert loops[2][1] == loops[1][0]
        prior, init = loops[0][0], loops[1][1]
        assert (init + b" = arith.mulf " + prior + b"," in ir) == use_seed
        assert ir.count(b"arith.addf") == (1 if use_seed else 2)
    # A clipped final group must not reuse the full rectangle proof.
    tail, _ = lower(target, mamba_chunk_scan, shortened=True, seed=True)
    assert b'"block.tile_dot"' not in tail


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("rows", [64, 128])
def test_strip_order_shortens_live_results_only_for_independent_products(target, rows):
    x, dt = (1, 2048, 32, 64), (1, 32, 8, 256)
    shapes = [(1, 8, 8, 256, 256), x, dt, dt, (1, 2048, 8, 128),
              (1, 8, 32, 64, 128), (32,), x]

    def variant(author, enable):
        cc, ir = specialize(target, author, shapes)
        cfg = profile(target)
        cfg["nodes"] = {"block": {
            "decisions": {"levels/execution/block::ordered-owners": {"candidate": f"owners-{rows}"}},
            "optimizations": {"levels/execution/block::order-strip-products": enable}}}
        with cc.derive(cfg) as c:
            return json.loads(c.compile_runtime(ir, exit=target)[0])

    plain, scheduled = (variant(mamba_chunk_scan, flag) for flag in (False, True))
    assert plain["grid"] == scheduled["grid"] and plain["rows"] == scheduled["rows"]
    op = ".mma(" if target == "cutile" else ".dot("
    for image, reordered in [(plain, False), (scheduled, True)]:
        src = image["source"]
        assert src.count(op) == 2 + (target == "triton" and rows == 64)
        assert (src.index(".exp(") < src.index(op)) == reordered
    # A product consumed through a multiply in a later initial value must
    # retain its position, even when the later loop has the higher peak.
    assert variant(seeded_chunk_scan, True)["source"] == variant(seeded_chunk_scan, False)["source"]


def test_strip_live_demand_is_a_soft_target_cost_and_not_a_shape_constraint():
    x, dt = (1, 2048, 32, 64), (1, 32, 8, 256)
    shapes = [(1, 8, 8, 256, 256), x, dt, dt, (1, 2048, 8, 128),
              (1, 8, 32, 64, 128), (32,), x]

    def price(registers, author=mamba_chunk_scan, order=True, sm=90, staging=232448):
        cc, ir = specialize("triton", author, shapes)
        cfg = profile("triton", sm)
        cfg["exits"]["triton"]["options"].update(registers=registers, dynamic_shared_per_block=staging)
        cfg["nodes"] = {"block": {"optimizations": {
            "levels/execution/block::order-strip-products": order}}}
        with cc.derive(cfg) as c:
            image, report = c.compile(ir, exit="triton", explain=True)
        return json.loads(image), {
            e["details"]["candidate"]: {
                k: v["value"] for k, v in e["details"].get("terms", {}).items()}
            for e in report["events"] if e["action"] == "candidate"}

    launch, costs = price(65536)
    assert launch["rows"][0]["rows"] == 64
    assert launch["source"].count("tl.dot(") == 3
    def launches(image):
        return [(r["native"]["num_warps"], r["native"]["num_stages"]) for r in image["rows"]]

    assert launches(launch) == [(4, 1), (4, 4), (8, 1)]
    assert launches(price(65536, staging=65536)[0]) == [(4, 1), (8, 1)]
    small, big = costs["owners-64"], costs["owners-128"]
    assert small["strip_live_words"] <= small["strip_group_budget"] < big["strip_live_words"]
    assert small["strip_group_pressure"] == 1 < big["strip_group_pressure"] <= 2
    _, old = price(65536, order=False)
    assert old["owners-128"]["strip_live_words"] > big["strip_live_words"]
    wide, relief = price(131072)
    assert relief["owners-128"]["strip_group_pressure"] == 1
    assert wide["rows"][0]["rows"] == 128
    assert wide["source"].count("tl.dot(") == 2
    for _, control in [price(65536, seeded_chunk_scan), price(65536, sm=120)]:
        assert "strip_group_pressure" not in control["owners-128"]


def intervals(suffix, rows=64):
    return {"nodes": {"block": {
        "decisions": {"levels/execution/block::ordered-owners": {"candidate": f"owners-{rows}"}},
        "optimizations": {
            "levels/execution/block::guard-zero-panels": False,
            "levels/execution/block::split-zero-panels": suffix,
        },
    }}}


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("rows", [16, 64])
def test_strip_intervals_retain_the_unconditional_product(target, rows):
    x, dt = (1, 512, 8, 64), (1, 8, 2, 256)
    shapes = [(1, 2, 2, 256, 256), x, dt, dt, (1, 512, 2, 128),
              (1, 2, 8, 64, 128), (8,), x]
    cc, ir = specialize(target, mamba_chunk_scan, shapes)
    for suffix in (False, True):
        cfg = profile(target)
        cfg.update(intervals(suffix, rows))
        with cc.derive(cfg) as c:
            norm = c.compile(ir, exit=target, through="block@normalized", text=True)
        assert norm.count(b'"block.tile_dot"') == 2 + (suffix if rows == 64 else 0)
        assert norm.count(b"arith.cmpi sge") == 1 and b"scf.if" not in norm
        if rows == 64 and suffix:
            # The suffix must still read the right-hand operand even if
            # its companion is zero, and consume the diagonal's carry.
            parts = norm.split(b"scf.for ")[1:]
            suffix_body = next(p for p in parts if b"math.exp" not in p.split(b"scf.yield")[0]
                               and b'"block.tile_broadcast"' in p.split(b"scf.yield")[0]
                               and b"%arg1," in p.split(b"scf.yield")[0])
            assert b'"block.tile_dot"' in suffix_body


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("seed", [True, False])
@pytest.mark.parametrize("split", [None, True])
def test_zero_panel_preserves_exceptional_right_inputs(target, seed, split):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    dtype = torch.bfloat16
    x = torch.ones(1, 256, 4, 32, device="cuda", dtype=dtype)
    x[:, -1, :, 0] = torch.nan
    scores = torch.ones(1, 1, 2, 256, 256, device="cuda", dtype=dtype)
    dt = torch.ones(1, 4, 1, 256, device="cuda")
    decay = torch.zeros_like(dt)
    basis = torch.zeros(1, 256, 2, 64, device="cuda", dtype=dtype)
    history = torch.zeros(1, 1, 4, 32, 64, device="cuda")
    residual = torch.zeros(4, device="cuda")
    out = torch.empty_like(x)
    scan = seeded_chunk_scan if seed else mamba_chunk_scan
    options = {} if split is None else {"configuration": intervals(split)}
    I.jit(scan, backend=target, **options)(scores, x, dt, decay, basis, history, residual, out)

    # In the early rows even the last panel of weights is entirely zero.
    # Its product with a non-finite value must still reach the output.
    expected = torch.arange(1, 257, device="cuda").to(dtype)[None, :, None, None]
    assert out[..., 0].isnan().all()
    torch.testing.assert_close(out[..., 1:], expected.expand_as(out[..., 1:]), atol=0, rtol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("seed", [True, False])
def test_split_zero_suffix_matches_multiple_batches_windows_and_groups(target, seed):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    gen = torch.Generator().manual_seed(625)

    def sample(*dims):
        return (torch.randint(-2, 3, dims, generator=gen) / 4).bfloat16()

    scores = sample(2, 2, 2, 256, 256)
    x = sample(2, 512, 4, 32)
    dt = sample(2, 4, 2, 256).float()
    basis = sample(2, 512, 2, 64)
    history = sample(2, 2, 4, 32, 64).float()
    residual = sample(4).float()
    args = [v.cuda() for v in (scores, x, dt, torch.zeros_like(dt), basis, history, residual)]
    author = seeded_chunk_scan if seed else mamba_chunk_scan
    matrix = basis.float().repeat_interleave(2, dim=2).view(2, 2, 256, 4, 64).transpose(2, 3)
    values = x.float().view(2, 2, 256, 4, 32).transpose(2, 3)
    coeff = scores.float().repeat_interleave(2, dim=2).tril() * dt.transpose(1, 2).unsqueeze(-2)
    expected = (matrix @ history.mT + coeff @ values + residual[:, None, None] * values)
    expected = expected.transpose(2, 3).reshape_as(x).bfloat16()
    for split in (True, False):
        cfg = intervals(split, 64 if target == "triton" else 128)
        output = torch.full_like(args[1], float("nan"))
        I.jit(author, backend=target, configuration=cfg)(*args, output)
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


def test_composed_strip_coordinates_do_not_require_element_gathers():
    _, full = lower("cutile", mamba_chunk_scan)
    src = full["source"]
    assert "static_shape_dims=" in src and "static_stride_dims=" in src
    assert src.count("ct.mma(") == 2 and src.count("ct.store(") == 1
    assert src.count("ct.gather(") == 1  # scalar residual
    assert src.count("ct.load(") == 8
    assert "ct.scatter(" not in src
    _, non_unit = lower("cutile", mamba_chunk_scan, transposed=True)
    assert non_unit["source"].count("ct.gather(") > 1
    _, tail = lower("cutile", mamba_chunk_scan, shortened=True)
    assert "ct.mma(" not in tail["source"]


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("seed", [False, True])
def test_grouped_panels_and_transposed_windows_match_an_independent_product(target, transposed, seed):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    rng = torch.Generator().manual_seed(37)
    dtype = torch.bfloat16

    def sample(*shape):
        return (torch.randint(-2, 3, shape, generator=rng) / 8).to("cuda", dtype)

    x = sample(1, 128, 4, 32)
    basis = (sample(1, 128, 64, 2).transpose(2, 3) if transposed else sample(1, 128, 2, 64))
    dt = sample(1, 4, 2, 64).float()
    decay = torch.zeros_like(dt)
    scores = sample(1, 2, 2, 64, 64)
    history = sample(1, 2, 4, 32, 64).float()
    residual = sample(4).float()
    state = torch.empty_like(history)
    out = torch.empty_like(x)
    I.jit(mamba_chunk_state, backend=target)(basis, x, dt, decay, state)
    scan = seeded_chunk_scan if seed else mamba_chunk_scan
    I.jit(scan, backend=target)(scores, x, dt, decay, basis, history, residual, out)

    # All inputs are small binary fractions so sums and products are
    # exact in FP32. Short row tails and special scalar coefficients are
    # covered separately in the corpus tests.
    member = basis.double().repeat_interleave(2, dim=2)
    member = member.reshape(1, 2, 64, 4, 64).transpose(2, 3)
    values = x.double().reshape(1, 2, 64, 4, 32).transpose(2, 3)
    coeff = dt.double().transpose(1, 2)
    expected = values.mT @ (member * coeff[..., None])
    torch.testing.assert_close(state.double(), expected, atol=0, rtol=0)
    weights = scores.double().repeat_interleave(2, dim=2).tril() * coeff[..., None, :]
    output = (member @ history.double().mT + weights @ values +
              residual.double()[None, None, :, None, None] * values)
    expected = output.transpose(2, 3).reshape_as(x).to(dtype)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_register_fragment_replication_affects_only_independent_streams(target):
    x, dt = (1, 2048, 32, 64), (1, 32, 8, 256)
    views = [(1, 8, 8, 256, 256), x, dt, dt, (1, 2048, 8, 128),
             (1, 8, 32, 64, 128), (32,), x]

    def lower(author, registers=65536, staging=101376, schedule=None):
        cc, ir = specialize(target, author, views)
        cfg = profile(target, 120)
        cfg["exits"][target]["options"].update(
            registers=registers, dynamic_shared_per_block=staging)
        if schedule is not None:
            cfg["nodes"] = {"block": {"optimizations": {
                "levels/execution/block::order-strip-products": schedule}}}
        with cc.derive(cfg) as c:
            package, report = c.compile(ir, exit=target, explain=True)
        return json.loads(package), {
            d["candidate"]: {k: t["value"] for k, t in d["terms"].items()}
            for event in report["events"] if event["action"] == "candidate"
            for d in (event["details"],)}

    artifact, costs = lower(mamba_chunk_scan)
    small, big = costs["owners-64"], costs["owners-128"]
    assert artifact["rows"][0]["rows"] == 64
    assert small["strip_resident_ctas"] == 2 and big["strip_resident_ctas"] == 1
    # Only the direct stream can double its reduction depth in a two-stage
    # register pipeline. Its packed fragments double, its step count halves.
    assert small["strip_duplicate_words"] == (8192 if target == "triton" else 2048)
    assert small["contraction_steps"] == (10 if target == "triton" else 12)
    assert big["contraction_steps"] == 12
    assert big["strip_duplicate_words"] == (5120 if target == "triton" else 3072)
    assert "strip_group_pressure" not in big
    assert "strip_fragment_pressure" not in lower(seeded_chunk_scan)[1]["owners-128"]
    # Isolate the ordering comparison at fixed K, including both layouts.
    _, ordered = lower(mamba_chunk_scan, staging=49152)
    _, original = lower(mamba_chunk_scan, staging=49152, schedule=False)
    fixed = ordered["owners-64"]
    assert fixed["contraction_steps"] == original["owners-64"]["contraction_steps"] == 12
    assert fixed["strip_duplicate_words"] == (4096 if target == "triton" else 2048)
    assert original["owners-64"]["strip_live_words"] > fixed["strip_live_words"]
    large, relaxed = lower(mamba_chunk_scan, registers=131072)
    assert relaxed["owners-128"]["strip_resident_ctas"] == 2
    assert large["rows"][0]["rows"] == 128
    if target == "triton":
        assert artifact["source"].count("tl.dot(") == 3
        assert {(r["native"]["num_warps"], r["native"]["num_stages"])
                for r in artifact["rows"]} == {(4, 1), (4, 2), (8, 1), (8, 2)}
        assert "range(0,128,64)" in artifact["source"]
        assert "range(0,128,32)" not in artifact["source"]
        limited, _ = lower(mamba_chunk_scan, staging=49152)
        assert "range(0,128,32)" in limited["source"]
        assert all(r["native"]["num_stages"] == 1 for r in limited["rows"])
        constrained, narrow = lower(mamba_chunk_scan, registers=49152)
        assert "range(0,128,32)" in constrained["source"]
        assert narrow["owners-64"]["contraction_steps"] == 12
        assert narrow["owners-64"]["panel_bytes"] == small["panel_bytes"]
    else:
        assert artifact["source"].count("ct.mma(") == 2
        assert "else:" in artifact["source"]


@pytest.mark.parametrize("features,step", [(64, 32), (96, 32), (128, 64), (192, 64)])
def test_each_stream_prices_and_issues_its_own_whole_panels(features, step):
    x, dt = (1, 2048, 32, 64), (1, 32, 8, 256)
    views = [(1, 8, 8, 256, 256), x, dt, dt, (1, 2048, 8, features),
             (1, 8, 32, 64, features), (32,), x]
    cc, ir = specialize("triton", mamba_chunk_scan, views)
    cfg = profile("triton", 120)
    cfg["nodes"] = {"block": {"decisions": {
        "levels/execution/block::ordered-owners": {"candidate": "owners-64"}}}}
    with cc.derive(cfg) as c:
        image, report = c.compile(ir, exit="triton", explain=True)
    src = json.loads(image)["source"]
    assert f"range(0,{features},{step})" in src
    # Both the active loop and the IEEE zero-left suffix retain 32.
    assert re.search(r"range\(0,v\d+,32\)", src)
    assert re.search(r"range\(v\d+,256,32\)", src)
    costs = next(event["details"]["terms"] for event in report["events"]
                 if event["action"] == "candidate" and event["details"]["candidate"] == "owners-64")
    assert costs["contraction_steps"]["value"] == 8 + features // step


def window_geometry(encoded=False):
    return {"nodes": {"block": {
        "decisions": {"levels/execution/block::contraction": {"candidate": "64x128x64"}},
        "optimizations": {"levels/execution/block::encoded-panels": encoded}}}}


def staged_window(*, extent=256, columns=128, abi=True, enabled=None,
                  shared=102400, sm=120, pad=False, allow=True):
    dt = (1, 32, 8, extent)
    shapes = [(1, 8*extent, 8, columns), (1, 8*extent, 32, 64),
              dt, dt, (1, 8, 32, 64, columns)]
    cc, ir = specialize("triton", mamba_chunk_state, shapes)
    cfg = profile("triton", sm)
    opts = cfg["exits"]["triton"]["options"]
    opts.pop("host_descriptors")
    opts.update(host_descriptor_abi=abi, shared_per_sm=shared, allow_tma=allow)
    if pad:
        args = cc.configuration["exits"]["triton"]["options"]["arguments"]
        args[0]["strides"][:2] = [(8*columns+8)*8*extent, 8*columns+8]
        opts["arguments"] = args
    if enabled is not None:
        cfg["nodes"] = {"block": {"optimizations": {
            "levels/execution/block::encoded-panels": enabled}}}
    with cc.derive(cfg) as c:
        code, report = c.compile(ir, exit="triton", explain=True)
    terms = {d["candidate"]: {name: term["value"] for name, term in d["terms"].items()}
             for e in report["events"] if e["action"] == "candidate"
             and "window_resident_ctas" in (d := e["details"]).get("terms", {})}
    return json.loads(code), terms


def test_window_host_descriptors_charge_live_stages_and_rebind_original_views():
    artifact, terms = staged_window()
    slots = {d["slot"]: d for d in artifact["host_descriptors"]}
    assert set(slots) == {0, 1, 4}
    assert slots[0]["block_shape"] == [1, 32, 1, 128]
    assert slots[1]["block_shape"] == [1, 32, 1, 64]
    assert slots[4]["block_shape"] == [1, 1, 1, 64, 128]
    assert artifact["native_views"] == {} and artifact["source"].count(".load([") == 2
    assert "tl.make_tensor_descriptor" not in artifact["source"]
    stage = terms["64x128x32"]
    assert stage["window_staged_bytes"] == 2 * (32 * (192 * 2 + 8) + 16) + 32 * 128 * 2
    assert stage["window_resident_ctas"] == 2
    assert terms["64x128x64"]["window_resident_ctas"] == 1
    _, limited = staged_window(shared=65536)
    assert limited["64x128x32"]["window_resident_ctas"] == 1


@pytest.mark.parametrize("options", [
    dict(enabled=False), dict(abi=False), dict(allow=False), dict(sm=90),
    dict(pad=True), dict(columns=107), dict(extent=127),
])
def test_window_host_pipeline_requires_complete_encodable_input_views(options):
    artifact, terms = staged_window(**options)
    assert ".load([" not in artifact["source"]
    assert not {d["slot"] for d in artifact.get("host_descriptors", [])} & {0, 1}
    assert all("window_staged_bytes" not in row for row in terms.values())
    if options.get("extent"):
        assert "mask=" in artifact["source"]
    if options.get("sm") == 90:
        assert [d["slot"] for d in artifact["host_descriptors"]] == [4]
        assert "tl.make_tensor_descriptor" not in artifact["source"]


def test_repeated_grouped_products_bind_each_windows_own_data():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires the SM120 register-fed pipeline")
    kernel = I.jit(mamba_chunk_state, backend="triton")
    for seed, m, n, k in [(55, 64, 128, 256), (92, 64, 128, 256), (8, 48, 104, 128)]:
        gen = torch.Generator().manual_seed(seed)
        def sample(*shape):
            return torch.randint(-2, 3, shape, generator=gen).float()
        x, a, dt = sample(2, 3*k, 4, m), sample(2, 3*k, 2, n), sample(2, 4, 3, k)
        expected = torch.einsum("bcthm,bcthn,bhct->bchmn", x.view(2, 3, k, 4, m),
                                a.repeat_interleave(2, dim=2).view(2, 3, k, 4, n), dt)
        y = kernel(a.bfloat16().cuda(), x.bfloat16().cuda(), dt.cuda(), torch.zeros_like(dt).cuda())
        torch.testing.assert_close(y.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("m,n,k,masked", [(64, 128, 256, 0), (47, 128, 256, 1),
                                         (64, 107, 256, 1), (47, 107, 256, 2),
                                         (64, 128, 130, 4)])
def test_window_proves_panel_axes_independently(target, m, n, k, masked):
    dt = (1, 8, 2, k)
    shapes = [(1, 2*k, 2, n), (1, 2*k, 8, m), dt, dt, (1, 2, 8, m, n)]
    cc, ir = specialize(target, mamba_chunk_state, shapes)
    cfg = profile(target, 120)
    cfg.update(window_geometry())
    with cc.derive(cfg) as c:
        src = json.loads(c.compile(ir, exit=target))["source"]
    reads = [l for l in src.splitlines() if ".load(" in l or ".gather(" in l]
    assert sum("mask=" in line for line in reads) == masked


def test_rectangular_window_capacity_is_bound_to_element_and_register_budget():
    dt = (1, 8, 2, 256)
    shapes = [(1, 512, 2, 128), (1, 512, 8, 64), dt, dt, (1, 2, 8, 64, 128)]
    cc, ir = specialize("cutile", mamba_chunk_state, shapes)
    cfg = profile("cutile", 120)
    cfg.update(window_geometry(True))
    with cc.derive(cfg) as c:
        src = json.loads(c.compile(ir, exit="cutile"))["source"]
        assert src.count("ct.load(") == 4
    cfg["exits"]["cutile"]["options"]["registers"] = 32768
    with cc.derive(cfg) as c, pytest.raises(I.CompilationError):
        c.compile(ir, exit="cutile")


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("encoded", [False, True])
def test_grouped_window_exact_boundary_and_both_tails(target, encoded):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    kernel = I.jit(mamba_chunk_state, backend=target, configuration=window_geometry(encoded))
    gen = torch.Generator().manual_seed(991)
    for m, n, k in ((64, 128, 128), (47, 107, 128), (64, 128, 97)):
        def sample(*shape):
            return torch.randint(-2, 3, shape, generator=gen).float()
        a = sample(1, 2*k, 2, n)
        x = sample(1, 2*k, 4, m)
        dt = sample(1, 4, 2, k)
        decay = torch.zeros_like(dt)
        expected = torch.einsum("bcthm,bcthn,bhct->bchmn", x.view(1, 2, k, 4, m),
                                a.repeat_interleave(2, dim=2).view(1, 2, k, 4, n), dt)
        out = kernel(a.bfloat16().cuda(), x.bfloat16().cuda(), dt.cuda(), decay.cuda())
        torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


def test_mapped_panel_residency_is_limited_by_the_target_register_file():
    dt = (2, 8, 32, 64)
    shapes = [(2, 2048, 2, 32), (2, 2048, 8, 64), dt, dt, (2, 32, 8, 64, 32)]
    cc, ir = specialize("cutile", mamba_chunk_state, shapes)
    for regs, tma, expected in ((65536, True, 4), (49152, True, 2), (65536, False, 2)):
        cfg = profile("cutile")
        cfg["exits"]["cutile"]["options"].update(registers=regs, allow_tma=tma)
        with cc.derive(cfg) as kernel:
            pkg, report = kernel.compile(ir, exit="cutile", explain=True)
        native = json.loads(pkg)["rows"][0]["native"]
        chosen, = [e["details"] for e in report["events"] if e["action"] == "candidate"
                   and e["details"].get("selected") and "window_resident_ctas" in e["details"]["terms"]]
        assert chosen["candidate"] == "64x32x64"
        assert chosen["terms"]["pipeline_residency_hint"]["value"] == native["occupancy"] == expected
        if expected == 4:
            assert native["num_worker_warps"] == 4


@pytest.mark.parametrize("regs,tma,occupancy", [(65536, True, 2), (49152, True, 1),
                                                (65536, False, 1)])
def test_two_mapped_panels_require_headroom_for_addresses_and_staging(regs, tma, occupancy):
    dt = (1, 32, 8, 256)
    shapes = [(1, 2048, 8, 128), (1, 2048, 32, 64), dt, dt, (1, 8, 32, 64, 128)]
    cc, ir = specialize("cutile", mamba_chunk_state, shapes)
    cfg = profile("cutile", 90)
    cfg["exits"]["cutile"]["options"].update(registers=regs, allow_tma=tma)
    with cc.derive(cfg) as kernel:
        pkg, report = kernel.compile(ir, exit="cutile", explain=True)
    rows = {e["details"]["candidate"]: e["details"] for e in report["events"]
            if e["action"] == "candidate" and "window_resident_ctas" in e["details"]["terms"]}
    rectangular = rows["64x128x32"]
    assert rectangular["terms"]["pipeline_residency_hint"]["value"] == occupancy
    if occupancy == 2:
        assert rectangular["selected"]
        native = json.loads(pkg)["rows"][0]["native"]
        assert native["occupancy"] == 2 and native["num_worker_warps"] == 4
        assert rectangular["terms"]["member_read_bytes"]["value"] * 4 == (
            rows["64x32x64"]["terms"]["member_read_bytes"]["value"])


def test_register_fed_window_prices_duplicate_operands_before_discounting_waves():
    dt = (1, 32, 8, 256)
    shapes = [(1, 2048, 8, 128), (1, 2048, 32, 64), dt, dt, (1, 8, 32, 64, 128)]
    cc, ir = specialize("cutile", mamba_chunk_state, shapes)

    def pricing(regs):
        cfg = profile("cutile", 120)
        cfg["exits"]["cutile"]["options"]["registers"] = regs
        with cc.derive(cfg) as c:
            _, explain = c.compile(ir, exit="cutile", through="block@decided", explain=True)
        return {d["candidate"]: d for e in explain["events"]
                if e["action"] == "candidate" and "window_resident_ctas" in
                (d := e["details"]).get("terms", {})}

    data = pricing(65536)
    shallow, deep = data["64x128x32"], data["64x128x64"]
    assert shallow["selected"] and not deep["selected"]
    for t, k, resident in ((shallow, 32, 2), (deep, 64, 1)):
        terms = {key: term["value"] for key, term in t["terms"].items()}
        assert terms["pipeline_residency_hint"] == 2
        assert terms["window_resident_ctas"] == resident
        assert terms["window_duplicate_words"] == 96 * k
        assert terms["window_live_words"] == 64*128 + (96 + 128 + 2 + 96) * k
    assert pricing(131072)["64x128x64"]["terms"]["window_resident_ctas"]["value"] == 2
