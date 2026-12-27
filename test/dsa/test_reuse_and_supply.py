"""Minimal reproducers for DSA ReuseFragments conservative replay & invalidation."""

import intentdsl as I
import os
import pytest


@pytest.mark.parametrize("rows, width", [(512, 4096), (8192, 8192)])
@pytest.mark.parametrize("change, expected", [(None, 1), ("scale", 2), ("base", 2), ("mode", 2)])
def test_scaled_reduction_cache_has_exact_producer_identity(change, expected, rows, width):
    import re
    from examples import softmax_exp2

    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372, nram_bytes=786432,
                sram_bytes=4194304, wram_bytes=1048576,
                arguments=[dict(shape=[rows, width], strides=[width, 1], alias_group=j)
                           for j in range(2)])
    root = I.canonical_ir(softmax_exp2, dimensions={"Element": "f16", "*M": (rows,), "N": width})
    with I.Compiler(configuration={"exits": {"bangc": {"options": opts}}}) as c:
        text = c.compile(root, exit="bangc", through="block@decided", text=True).decode()
        assert text.count("math.exp2 ") == 2
        start = text.rindex("math.exp2 ")
        if change == "scale":
            mul = text.rindex("arith.mulf", 0, start)
            scale = re.search(r"arith.mulf %\w+, (%\w+)", text[mul:]).group(1)
            text = text[:mul] + text[mul:].replace(scale, "%different", 1)
            text = text[:text.rindex("scf.for")] + "%different = arith.constant 1.25 : f32\n" + text[text.rindex("scf.for"):]
        elif change == "base":
            text = text[:start] + text[start:].replace("math.exp2 ", "math.exp ", 1)
        elif change == "mode":
            text = text[:start] + text[start:].replace("preserve-sign", "ieee", 1)
        ir = c.compile(text, exit="bangc", after="block@decided", through="dsa@supplied", text=True)
    assert ir.count(b"math.exp2 ") + ir.count(b"math.exp ") == expected
    assert f'vector<{width}xf32>'.encode() in ir and b'"denormal-fp-math" = "preserve-sign"' in ir
    assert f'owners = {rows} : i64'.encode() in ir
    if rows == 8192:
        assert (b"vector<32768xf32>" in ir) == (change is None)


@pytest.mark.parametrize("rows, width, extra_pitch, alias, grouped", [
    (4096, 6144, 0, False, True),
    (2048, 2048, 0, False, True),
    (8191, 8192, 0, False, False),
    (8192, 8192, 8, False, False),
    (8192, 8192, 0, True, False),
    (16384, 7680, 0, False, True),  # Four rows fit with in-place power.
])
def test_grouped_maps_need_complete_independent_rows(rows, width, extra_pitch, alias, grouped):
    from examples import softmax_exp2

    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372, nram_bytes=786432,
                sram_bytes=4194304, wram_bytes=1048576,
                arguments=[dict(shape=[rows, width], strides=[width + extra_pitch, 1],
                                alias_group=0 if alias else j) for j in range(2)])
    with I.Compiler(configuration={"exits": {"bangc": {"options": opts}}}) as c:
        root = I.canonical_ir(softmax_exp2)
        ir = c.compile(root, exit="bangc", through="dsa@supplied", text=True).decode()
        program = c.compile(root, exit="bangc")
    panels = [size for size in (2, 4, 8, 16) if f"vector<{width * size}xf32>" in ir]
    expected = 8 if width == 2048 else 4
    assert panels == ([expected] if grouped else [])
    if grouped:
        assert ir.count('"dsa.panel_reduce"') == 2
        assert ir.count("math.exp2 ") == 1
        assert b"group_max_num(" in program and b"group_sum(" in program


def test_grouped_row_special_values():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    from examples import softmax_exp2

    rng = torch.Generator().manual_seed(100)
    x = torch.randn((512, 1024), generator=rng).half()
    x[0, 1] = torch.nan
    x[1, :2] = torch.tensor([-0.0, 0.0])
    x[5, 0] = torch.inf
    x[6] = -torch.inf
    x[7, ::2] = -torch.inf
    x[8, 0] = 65504.0
    x[-1] = -0.0
    kernel = I.jit(softmax_exp2, backend="bangc")
    y = kernel.run(x.to("mlu")).cpu()
    expected = torch.softmax(x.float(), -1).half()
    torch.testing.assert_close(y, expected, rtol=0.002, atol=2**-23, equal_nan=True)
    assert not torch.signbit(y[y == 0]).any()


@I.kernel
def _leaky_state(delta: I.In[I.f32, ("N", "T", "D")],
                 scale: I.In[I.f32, ("N", "T")],
                 initial: I.In[I.f32, ("N", "D")],
                 out: I.Out[I.f32, ("N", "D")]):
    for r in I.parallel(initial.dim(0)):
        for d in I.parallel(initial.dim(1)):
            v = initial[r, d]
            for t in I.ordered(delta.dim(1)):
                v = v * scale[r, t] - delta[r, t, d]
            out[r, d] = v


@pytest.mark.parametrize("publish", [True, False])
@pytest.mark.parametrize("features", [65, 8192, 99001])
def test_independent_lanes_preserve_state_order(publish, features):
    import math
    from examples import state_passing

    shapes = ([(1, 8, 32, features), (1, 32, 8), (1, 32, features),
               (1, 8, 32, features), (1, 32, features)]
              if publish else [(32, 8, features), (32, 8), (32, features), (32, features)])
    args = [dict(alias_group=i, shape=list(s), strides=[math.prod(s[j+1:]) for j in range(len(s))])
            for i, s in enumerate(shapes)]
    options = dict(isa=372, cores=4, clusters=4, calibration="mlu370",
                   nram_bytes=786432, wram_bytes=1048576, sram_bytes=4194304, arguments=args)
    root = I.canonical_ir(state_passing if publish else _leaky_state)
    with I.Compiler(configuration={"exits": {"bangc": {"options": options}}}) as c:
        ir = c.compile(root, exit="bangc", through="dsa@supplied", text=True)
        assert ir.count(b'"dsa.local_map"') == 2
        # Read the seed and one strip per step. Store the final state
        # and optionally the trajectory. The backedge stays in its slot.
        assert ir.count(b'"dsa.transfer"') == 3 + int(publish)
        assert (b"arith.minui" in ir) == bool(features % 32)
        assert ir.count(b"scf.for ") == 2
        if features == 8192:
            assert b"tile = 8192 : i64" in ir
        generated = c.compile(root, exit="bangc")
        assert b"__bang_mul_scalar" in generated
        assert b"NRAM2NRAM" not in generated
        assert generated.count(b"GDRAM2NRAM") == 2
        assert generated.count(b"NRAM2GDRAM") == 1 + int(publish)


@I.kernel
def observed_reads(x: I.InOut[I.f32, ("M", "N")], gain: I.In[I.f32, ("N",)],
                   out: I.Out[I.f32, ("M", "N")], barrier: I.Constexpr[I.index]):
    first = x[:, :]
    if barrier == 1:
        x[:, :] = first + gain[:]
    elif barrier == 2:
        out[:, :] = first
    second = x[:, :]
    if barrier == 2:
        x[:, :] = first + second
    else:
        out[:, :] = first * first + second


@pytest.mark.parametrize("barrier,reads", [(0, 1), (1, 2), (2, 2)])
def test_fragment_reuse_respects_writes(barrier, reads):
    from conftest import resolve_compiler_library
    from intentdsl.native import Compiler
    import re

    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                nram_bytes=786432, wram_bytes=1048576,
                arguments=[dict(shape=s, strides=t) for s,t in
                           [([4,64],[64,1]),([64],[1]),([4,64],[64,1])]])
    with Compiler(resolve_compiler_library()) as base, base.derive(
        {"exits":{"bangc":{"options":opts}}}
    ) as cc:
        ir = cc.compile(I.canonical_ir(observed_reads, barrier=barrier), exit="bangc", through="dsa@formed", text=True).decode()
    assert len(re.findall(r"memref.load %arg0\[", ir)) == reads


def test_mlu370_supply_cost_prefers_single_step_batch_over_multi_step_double_buffer():
    """Minimal reproducer for MLU370 supply cost misranking on small resident norms:
    Before calibration/model fix, rank-1 scalar ops were counted as N-lane vector
    ops, persistent prologue loads and tail-synced writeback were added to the
    double-buffer overlap pool, and per-step DMA round-trip latency was omitted,
    causing layer_norm (64x1024) to pick double-buffer-shared-16 over the faster
    single-step direct-shared-16-b4. At large M the repeated transfers should
    overlap within the private-memory budget.
    """
    from conftest import resolve_compiler_library
    library = resolve_compiler_library()
    from intentdsl.native import Compiler
    import examples as E

    nram_bytes = 786432
    def _selected_supply(rows: int) -> tuple[dict, dict]:
        opts = dict(
            calibration="mlu370",
            clusters=4,
            cores=4,
            isa=372,
            nram_bytes=nram_bytes,
            sram_bytes=4194304,
            wram_bytes=1048576,
            arguments=[
                dict(alias_group=0, shape=[rows, 1024], strides=[1024, 1]),
                dict(alias_group=1, shape=[1024], strides=[1]),
                dict(alias_group=2, shape=[1024], strides=[1]),
                dict(alias_group=3, shape=[rows, 1024], strides=[1024, 1]),
                None,
                None,
            ],
        )
        with Compiler(library) as base, base.derive({"exits": {"bangc": {"options": opts}}}) as comp:
            _, report = comp.compile_measured(I.canonical_ir(E.layer_norm), exit="bangc")
        chosen = [
            ev["details"]
            for ev in report["events"]
            if ev.get("action") == "candidate"
            and ev.get("family") == "levels/storage/dsa::ordered-supply"
            and ev["details"].get("selected")
            and not ev["details"].get("eliminated")
        ]
        assert len(chosen) == 1
        row0 = next(iter(chosen[0]["rows"].values()))
        assert chosen[0].get("missing", []) == []
        return chosen[0], row0["terms"]

    small, small_terms = _selected_supply(64)
    assert small["candidate"] == "direct-shared-16-b4"
    assert small_terms["shared_prologue"]["value"] > 0.0

    large, large_terms = _selected_supply(4096)
    assert large["topology"] == "double-buffer-shared"
    assert large_terms["steps"]["value"] > 1
    assert large_terms["overlapped"]["value"] > 0
    assert 0 < large_terms["working_set"]["value"] <= nram_bytes


@pytest.mark.parametrize("reciprocal", [False, True])
def test_quotient_narrowing_keeps_negative_zero_and_subnormals(reciprocal):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    intentdsl = pytest.importorskip("intentdsl")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")

    @I.kernel
    def divide(x: I.In[I.f32, ("M","N")], y: I.In[I.f32, ("M","N")], out: I.Out[I.f16, ("M","N")],
               approximate: I.Constexpr[I.bool]):
        if approximate:
            out[:, :] = I.cast(I.fdiv(x[:, :],y[:, :],approximate=True),I.f16)
        else:
            out[:, :] = I.cast(x[:, :] / y[:, :],I.f16)
    x = torch.tensor([-0.0, -(2.0**-26), -(2.0**-24), 2.0**-24] * 17).reshape(1, -1)
    divisor = torch.full_like(x, 1.25)
    kernel = intentdsl.jit(divide, backend="bangc",
                           denormal_fp_math="ieee")
    result = kernel.run(x.to("mlu"), divisor.to("mlu"), reciprocal).cpu()
    assert torch.equal(result.view(torch.int16), (x / divisor).half().view(torch.int16))



@I.kernel
def transpose_with_spare(out: I.Out[I.f16, ("N", "M")], spare: I.i32,
                         x: I.In[I.f16, ("M", "N")],
                         second: I.InOut[I.f16, ("N", "M")], copy: I.Constexpr[I.bool]):
    for row in I.parallel(x.dim(0)):
        values = x[row, :]
        out[:, row] = values
        if copy:
            second[:, row] = values


@pytest.mark.parametrize("alias,duplicate,eligible", [
    (False, False, True), (True, False, False), (False, True, False),
])
def test_cnnl_matches_publication_operands(alias, duplicate, eligible):
    from intentdsl.native import Compiler
    from conftest import resolve_compiler_library
    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                nram_bytes=786432, wram_bytes=1048576,
                arguments=[dict(shape=[31, 17], strides=[17, 1], alias_group=0),
                           None, dict(shape=[17, 31], strides=[31, 1],
                                      alias_group=0 if alias else 2),
                           dict(shape=[31, 17], strides=[17, 1], alias_group=3)])
    with Compiler(resolve_compiler_library()) as base, base.derive(
        {"exits": {"bangc": {"reuse": "library", "options": opts}}}
    ) as cc:
        _, report = cc.compile_measured(
            I.canonical_ir(transpose_with_spare, copy=duplicate), exit="bangc"
        )
    candidates = [e["details"].get("candidate") for e in report["events"]
                  if e.get("action") == "candidate"]
    assert ("library-cnnl" in candidates) == eligible


@pytest.mark.parametrize("predicate_region", [False, True])
def test_panel_fallback_legalizes_scf_carries(predicate_region):
    import json
    import re
    from math import prod
    from intentdsl.native import Compiler
    from conftest import resolve_compiler_library
    from examples import alibi_attention

    shapes = [(2, 32, 2048, 128), (2, 8, 2048, 128), (2, 8, 2048, 128),
              (32,), (2, 32, 2048, 128)]
    arguments = [
        dict(shape=shape, strides=[prod(shape[i + 1:]) for i in range(len(shape))],
             alias_group=slot)
        for slot, shape in enumerate(shapes)
    ]
    options = dict(isa=372, cores=4, clusters=4, calibration="mlu370",
                   nram_bytes=786432, wram_bytes=1048576, sram_bytes=4194304,
                   arguments=[*arguments, None])
    optimizations = {"exits/bangc::panel-reduce-pool": False}
    canonical = I.canonical_ir(alibi_attention, dimensions={"*B": (2,), "Element": I.f16})
    with Compiler(resolve_compiler_library()) as base, base.derive({
        "exits": {"bangc": {"options": options, "optimizations": optimizations}}
    }) as compiler:
        after = None
        if predicate_region:
            def region(match):
                indent, result, cond, yes, no = match.groups()
                return (f"{indent}{result} = scf.if {cond} -> (f32) {{\n"
                        f"{indent}  scf.yield {yes} : f32\n"
                        f"{indent}}} else {{\n{indent}  scf.yield {no} : f32\n"
                        f"{indent}}}")

            after = "block@decided"
            block = compiler.compile(canonical, exit="bangc", through=after, text=True)
            block, changed = re.subn(
                r"(?m)^( +)(%\w+) = arith.select (%\w+), (%\w+), (%\w+) : f32(?= loc)",
                region, block.decode(),
            )
            assert changed
            canonical = block.replace("arith.cmpi sle", "arith.cmpi slt").encode()
        source = json.loads(compiler.compile(canonical, exit="bangc", after=after))["source"]
    assert "__bang_conv(" in source
    assert "group_sum(" not in source


@pytest.mark.parametrize("depth", [128, 192])
@pytest.mark.parametrize("lookahead", [False, True])
def test_cooperative_panels_keep_the_same_partial_product(depth, lookahead):
    import json
    from examples import gemm

    shapes = [(4096, 4096), (4096, 14336), (4096, 14336)]
    options = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                   nram_bytes=786432, wram_bytes=1048576, sram_bytes=4194304,
                   arguments=[dict(shape=shape, strides=[shape[-1], 1], alias_group=i)
                              for i, shape in enumerate(shapes)],
                   matrix_lookahead=lookahead)
    tile = f"256x256x{depth}"
    nodes = {"block": {"decisions": {"levels/execution/block::contraction": {"candidate": tile}}},
             "dsa": {"decisions": {"levels/storage/dsa::panel-supply": {"candidate": "shared-tile-16"}}}}
    root = I.canonical_ir(gemm)
    with I.Compiler(configuration={"nodes": nodes, "exits": {"bangc": {"options": options}}}) as cc:
        staged = cc.compile(root, exit="bangc", through="dsa@supplied", text=True)
        assert staged.count(b'"dsa.select_panel"') == (4 if lookahead else 0)
        generated = json.loads(cc.compile(root, exit="bangc"))["source"]
    assert "cnrtFuncTypeUnion4" in generated
    assert generated.count("__bang_conv_partial(") == (8 if depth == 192 else 4)
    if depth == 192:
        assert "21LL" in generated and "4032LL" in generated
