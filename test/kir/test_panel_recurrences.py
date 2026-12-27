"""Owner grouping must respect dependency, layout and alias constraints."""

import json
import pytest
from examples import chunk_gated_delta, gated_delta, mamba_chunk_scan
import intentdsl as I
from examples.recurrences.delta import delta_prepare, delta_recurrence, unit_lower_inverse, unit_lower_solve
from examples.recurrences.headed import linear_attention_backward, linear_attention_forward
from examples.recurrences.segments import linear_attention_scan, linear_scan
from test_segmented_programs import specialize


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
@pytest.mark.parametrize("kernel", [linear_attention_forward, linear_attention_scan, linear_scan])
def test_scan_retains_private_matrix_panels(backend, kernel):
    headed = kernel is linear_attention_forward
    groups = (16,) if headed else ()
    d = 128 if headed else 32
    length = 2048 if headed else 128
    x = (1, length, *groups, d)
    state = (1, *groups, d, d)
    shapes = [x] * 3 + ([state] if kernel is linear_scan else []) + [x, state] + ([None] if headed else [])
    cc, src = specialize(backend, kernel, shapes)
    formed = cc.compile(src, exit=backend, through="cpu@formed", text=True)
    assert b"cpu.resident_columns" in formed
    assert formed.count(b'"cpu.panel_matmul"') == 4
    assert b"tensor.extract_slice" not in formed
    bounded = cc.compile(src, exit=backend, through="cpu@buffers", text=True)
    assert bounded.count(b'"cpu.panel_matmul"') == 4
    cc.compile(src, exit=backend)


@pytest.mark.parametrize("backend", ["mojo", "rvv"])
@pytest.mark.parametrize("length,depth,width", [(7, 4, 3), (2048, 128, 128)])
def test_reverse_scan_sequences_reuse_owner_storage(backend, length, depth, width):
    a = (2, length, 2, depth)
    c = (2, length, 2, width)
    cc, src = specialize(backend, linear_attention_backward, [a, a, c, c, a, a, c, None])
    if length > 7:
        src = I.canonical_ir(linear_attention_backward, dimensions=dict(
            B=2, H=2, T=length, D=depth, V=width,
        ))
    formed = cc.compile(src, exit=backend, through="cpu@formed", text=True)
    assert formed.count(b"cpu.resident_columns") == 1
    assert b"tensor.insert_slice" not in formed and b"kir.gather" not in formed
    # Three scans share storage, each with four outer products per full
    # segment and (where needed) a separate partial segment.
    assert formed.count(b'"cpu.panel_matmul"') == 12
    assert 0 < formed.count(b"memref.alloca(") <= 16
    cc.compile(src, exit=backend)


def test_reversed_linear_gradient_partial_segment():
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(171)
    q, k, v, dy = [
        torch.randint(-2, 3, (2, 25, 3, d), generator=rng).half() / 8
        for d in (8, 8, 12, 12)
    ]
    a, b, c = [x.transpose(1, 2).double().requires_grad_() for x in (q, k, v)]
    y = (((a @ b.mT) * .5).tril() @ c).transpose(1, 2)
    expected = torch.autograd.grad(y, (a, b, c), dy.double())
    result = I.jit(linear_attention_backward, backend="mojo")(q, k, v, dy, .5)
    for x, ref in zip(result, expected, strict=True):
        torch.testing.assert_close(x, ref.transpose(1, 2).float(), rtol=0., atol=0.)


@pytest.mark.parametrize("bits,limit,group", [(128, 32, 4), (128, 16, 2), (256, 32, 4), (256, 8, 1)])
def test_private_outer_products_respect_lmul_and_disable(bits, limit, group):
    shapes = [(8, 128, 32)] * 4 + [(8, 32, 32)]
    base, src = specialize("rvv", linear_attention_scan, shapes)
    opts = {"vector_bits": bits, "max_lmul_eighths": limit}
    with base.derive({"exits": {"rvv": {"options": opts}}}) as cc:
        ir = cc.compile(src, exit="rvv", through="rvv@realized", text=True)
        assert ir.count(b'"rvv_host.task_panel_matmul"') == 4
        code = json.loads(cc.compile(src, exit="rvv"))["source"]
        assert f"__riscv_vfmacc_vf_f32m{group}(" in code
        # A scan carries the matrix in private storage, never one loop
        # argument per state element. Each contraction owns a full K loop.
        assert code.count("for (size_t z = 0; z < ") == 4
        formed = cc.compile(src, exit="rvv", through="cpu@formed", text=True)
        assert not any(line.count(b" = ") > 16 for line in formed.splitlines()
                       if b"scf.for " in line and b"iter_args" in line)
        if group < 4:
            vec = cc.compile(src, exit="rvv", through="cpu@vectorized", text=True)
            bad = vec.replace(f"cpu.register_panel = array<i64: 4, {group}>".encode(),
                              b"cpu.register_panel = array<i64: 4, 4>")
            assert bad != vec
            with pytest.raises(I.CompilationError, match="LMUL"):
                cc.compile(bad, exit="rvv", after="cpu@vectorized")
    with base.derive({"exits": {"rvv": {"options": dict(opts, panel_products=False)}}}) as off:
        plain = off.compile(src, exit="rvv", through="cpu@vectorized", text=True)
        assert b"cpu.register_panel" not in plain and b"cpu.panel_matmul" not in plain
        assert b"cpu.resident_columns" in plain


def test_private_panel_simd_and_contraction_permission():
    cc, src = specialize("mojo", linear_attention_scan, [(8, 128, 32)] * 4 + [(8, 32, 32)])
    ir = cc.compile(src, exit="mojo", through="cpu@vectorized", text=True)
    assert b"cpu.register_panel = array<i64: 4, 2, 8>" in ir
    assert b"vector.fma" in ir and b"cpu.panel_matmul" not in ir
    body = cc.compile(src, exit="mojo", through="cpu@buffers", text=True)
    strict = body.replace(b'kir.fp_contract = "on"', b'kir.fp_contract = "off"')
    assert strict != body
    plain = cc.compile(strict, exit="mojo", after="cpu@buffers", through="cpu@vectorized", text=True)
    assert plain.count(b"cpu.ordered_panel") == 4
    assert b"cpu.register_panel" not in plain and b"vector.fma" not in plain
    assert b"arith.mulf" in plain and b"arith.addf" in plain
    native = json.loads(cc.compile(strict, exit="mojo", after="cpu@buffers"))
    assert native["fp_contract"] == "off" and "fma(" not in native["source"]
    with cc.derive({"exits": {"mojo": {"options": {"panel_products": False}}}}) as off:
        baseline = off.compile(strict, exit="mojo", after="cpu@buffers",
                               through="cpu@vectorized", text=True)
        assert b"cpu.ordered_panel" not in baseline and b"vector.fma" not in baseline


def test_nonzero_scan_tail_and_state():
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(710)
    q, k, v, initial = [
        torch.randn(shape, generator=rng) * .1
        for shape in ((2, 129, 32), (2, 129, 32), (2, 129, 64), (2, 32, 64))
    ]
    out, final = I.jit(linear_scan, backend="mojo")(q, k, v, initial)
    expected = initial.double()
    sequence = []
    for a, b, c in zip(*(x.double().unbind(1) for x in (q, k, v)), strict=True):
        expected = expected + b[:, :, None] * c[:, None, :]
        sequence.append((a[:, None, :] @ expected).squeeze(1))
    torch.testing.assert_close(out.double(), torch.stack(sequence, 1), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(final.double(), expected, atol=2e-6, rtol=2e-6)


@I.kernel(fast_math=True, denormal_fp_math="preserve-sign")
def inverse_planes(
    a: I.In[I.f32, ("G", "N", "N")],
    out: I.Out[I.f32, ("G", "N", "N")],
):
    for g in I.parallel(a.dim(0)):
        i = I.indices(I.domain(0, a.dim(1)))
        out[g, :, :] = unit_lower_inverse(a[g, :, :], i, a.dim(1))


@pytest.mark.parametrize("backend", ["mojo", "triton", "cutile", "bangc"])
def test_private_inverse_without_projection_or_name(backend):
    cc, ir = specialize(backend, inverse_planes, [(3, 64, 64)] * 2)
    stage = "cpu@vectorized" if backend == "mojo" else "block@formed"
    ir = ir.replace(b"inverse_planes", b"unnamed_dense_map")
    lowered = cc.compile(ir, exit=backend, through=stage, text=True)
    if backend == "mojo":
        assert b"cpu.block_inverse" in lowered and b"cpu.panel_product" in lowered
    elif backend == "bangc":
        assert b"block.unit_lower_inverse" in lowered
        placed = cc.compile(ir, exit=backend, through="dsa@supplied", text=True)
        assert placed.count(b'"dsa.panel_contract"') == 2
    else:
        assert lowered.count(b'"block.tile_dot"') == 30
        assert lowered.count(b"block.panel_solve") == 1
    cc.compile(ir, exit=backend)


def test_inverse_norm_greater_than_one_and_strict():
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(619)
    matrix = torch.randn((3, 64, 64), generator=generator) * .09
    matrix[:, 1, 0] = 1.25
    lower = torch.tril(matrix, diagonal=-1)
    identity = torch.eye(64).expand_as(lower).double()
    ref = torch.linalg.solve_triangular(identity + lower.double(), identity, upper=False)
    assert (lower.abs().sum(-1).amax(-1) > 1).all()
    for kwargs in ({}, {"fpmath_mode": "strict"}):
        output = torch.empty_like(matrix)
        call = I.jit(inverse_planes, backend="mojo", **kwargs).prepare(matrix, outputs=(output,))
        call.execute()
        torch.testing.assert_close(output.double(), ref, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("length", [128, 129, 512, 2048])
@pytest.mark.parametrize("backend", ["triton", "cutile", "mojo", "bangc"])
def test_fused_panel_preparation_and_direct_tail(backend, length):
    count = (length + 63) // 64
    x = (2, length, 8, 128)
    w = (count, 2, 8, 64, 128)
    tmp = [w, w, w, (*w[:-1], 64), w, w[:3]]
    for fn, shapes in (
        (delta_prepare, [x, x, x, x[:-1], x[:-1], *tmp, None]),
        (delta_recurrence, [*tmp, x, (2, 8, 128, 128)]),
    ):
        cc, _ = specialize(backend, fn, shapes)
        src = I.canonical_ir(fn, dimensions=dict(B=2, H=8, T=length, K=128, V=128, C=count, S=64))
        stage = "cpu@vectorized" if backend == "mojo" else "block@formed"
        ir = cc.compile(src, exit=backend, through=stage, text=True)
        if fn is delta_prepare:
            if backend == "mojo":
                assert b"cpu.block_inverse" in ir and ir.count(b"cpu.panel_product") == 10
                # The same key transpose feeds the Gram and score products.
                # Nonoverlapping maps share private buffers.
                assert ir.count(b"memref.alloca()") <= 16
                assert b"vector.shuffle" in ir
                assert any(b"math.exp " in line and b"vector<" in line
                           for line in ir.splitlines())
            elif backend == "bangc":
                placed = cc.compile(src, exit=backend, through="dsa@supplied", text=True)
                assert placed.count(b'"dsa.panel_contract"') == 8
                assert b'"dsa.inclusive_scan"' in placed
            else:
                assert b"block.panel_solve" in ir and ir.count(b'"block.tile_dot"') == 34
                assert ir.count(b"block.runtime_range") == 2
                # Score and weighted source windows do not consume the
                # inverse. Their publications precede its first subdivision.
                early = ir.split(b'"block.tile_half"', 1)[0]
                assert early.count(b'"block.tile_write"') + early.count(b'"block.rect_write"') >= 3
        else:
            assert (b"cpu.resident_columns" if backend == "mojo" else b"block.panel_carry") in ir
            if backend == "mojo":
                assert ir.count(b"memref.alloca()") <= 7
                assert ir.count(b"cpu.panel_product") == 4
                assert ir.count(b"arith.truncf ") == 3
                for narrow in ir.split(b"arith.truncf ")[1:3]:
                    assert b"arith.extf" in narrow.split(b"vector.transfer_write", 1)[0]
        package = cc.compile(src, exit=backend)
        if backend == "cutile":
            artifact = json.loads(package)
            source = artifact["source"]
            arrays = sum(shape is not None for shape in shapes)
            assert source.count("static_shape_dims=") == arrays
            assert source.count("static_stride_dims=") == arrays
            choices = [row["native"] for row in artifact["rows"]]
            assert [(c["occupancy"], c.get("num_worker_warps")) for c in choices] == [
                (1, None), (2, None), (4, None), (1, 8),
            ]


@pytest.mark.parametrize("registers,offers", [
    (65536, (True, True)), (98304, (True, False)), (131072, (False, False)),
])
def test_cutile_worker_offer_tracks_packed_inputs_and_live_state(registers, offers):
    from intentdsl.native import CompilationError

    x = (2, 128, 8, 128)
    w = (2, 2, 8, 64, 128)
    tmp = [w, w, w, (*w[:-1], 64), w, w[:3]]
    for fn, shapes, expected in (
        (delta_prepare, [x, x, x, x[:-1], x[:-1], *tmp, None], offers[0]),
        (delta_recurrence, [*tmp, x, (2, 8, 128, 128)], offers[1]),
    ):
        base, _ = specialize("cutile", fn, shapes)
        src = I.canonical_ir(fn, dimensions=dict(B=2, H=8, T=128, K=128, V=128, C=2, S=64))
        cfg = {"exits": {"cutile": {"options": {"registers": registers}}}}
        with base, base.derive(cfg) as cc:
            ir = cc.compile(src, exit="cutile", through="cutile@callable", text=True).decode()
            assert ("ct_src.offer_wide_panel" in ir) == expected
            package = json.loads(cc.compile(ir, exit="cutile", after="cutile@callable"))
            assert len(package["rows"]) == 3 + expected
            if expected:
                missing = ir.replace(", ct_src.offer_wide_panel", "")
                with pytest.raises(CompilationError, match="register budget"):
                    cc.compile(missing, exit="cutile", after="cutile@callable")


@I.kernel
def transposed_left(
    x: I.In[I.bf16, ("B", "K", "M")],
    y: I.In[I.bf16, ("B", "K", "N")],
    out: I.Out[I.f32, ("B", "M", "N")],
):
    out[:, :, :] = I.matmul(x[:, :, :], y[:, :, :], transpose_lhs=True, acc=I.f32)


def test_column_carry_can_use_fewer_synchronizing_warps():
    cc, root = specialize("triton", unit_lower_solve, [(2, 8, 32, 64, 64), (2, 8, 32, 64, 256)])
    code, _ = cc.compile_runtime(root, exit="triton")
    rows = json.loads(code)["rows"]
    assert [r["native"]["num_warps"] for r in rows] == [2, 4, 8]
    assert {r["native"]["num_stages"] for r in rows} == {1}


def test_disjoint_rhs_carry_has_two_reads_and_one_publication():
    cc, root = specialize("bangc", unit_lower_solve, [(2, 3, 4, 64, 64), (2, 3, 4, 64, 256)])
    stage = dict(exit="bangc", through="dsa@supplied", text=True)
    panel = cc.compile(root, **stage)
    assert b"prefix_rows" in panel
    assert panel.count(b'"dsa.transfer"') == 3
    assert panel.count(b'"dsa.local_map"') == 3
    assert b"__bang_mul_scalar" in cc.compile(panel, exit="bangc", after="dsa@supplied")
    opts = cc.configuration["exits"]["bangc"]["options"]
    opts["arguments"][1]["alias_group"] = 0
    aliased = cc.derive({"exits": {"bangc": {"options": opts}}})
    assert b"prefix_rows" not in aliased.compile(root, **stage)


@pytest.mark.parametrize("length", [128, 129, 512, 2048])
def test_grouped_lane_state_and_two_row_reductions(length):
    head = (2, length, 8)
    x = (*head, 128)
    cc, root = specialize("bangc", gated_delta, [x, x, x, head, head, x, (2, 8, 128, 128), None])
    ir = cc.compile(root, exit="bangc", through="dsa@supplied", text=True)
    assert ir.count(b'"dsa.periodic_scale"') == 2
    assert ir.count(b'"dsa.panel_reduce"') == 2
    assert b'"dsa.transpose_panel"' in ir
    assert b"__bang_cycle_mul" in cc.compile(ir, exit="bangc", after="dsa@supplied")


@pytest.mark.parametrize("length,expected", [(2048, 2), (2047, 1)])
def test_native_products_require_complete_rhs_windows(length, expected):
    shapes = [
        (1, 8, 8, 256, 256),
        (1, length, 32, 64),
        (1, 32, 8, 256),
        (1, 32, 8, 256),
        (1, length, 8, 128),
        (1, 8, 32, 64, 128),
        (32,),
        (1, length, 32, 64),
    ]
    cc, root = specialize("bangc", mamba_chunk_scan, shapes)
    ir = cc.compile(root, exit="bangc", through="dsa@supplied", text=True)
    assert ir.count(b'"dsa.panel_contract"') == expected
    assert (b"dsa.shared_filter_rows" in ir) == (length == 2048)
    code = cc.compile(ir, exit="bangc", after="dsa@supplied")
    if length == 2048:
        # Inspect the kernel, excluding prelude definitions and their slow paths.
        _, entry, body = code.partition(b"__mlu_global__")
        assert entry and b"row_exp(" in body and b"__bang_conv(" in body
        assert body.count(b"expf(") <= 1


def test_transposed_activation_uses_padded_dma_not_scalar_reads():
    cc, root = specialize("bangc", transposed_left, [(16, 64, 128)] * 2 + [(16, 128, 128)])
    ir = cc.compile(root, exit="bangc", through="dsa@supplied", text=True)
    assert ir.count(b'"dsa.transpose_panel"') == 2
    assert b'"dsa.load_element"' not in ir
    assert ir.count(b'"dsa.panel_contract"') == 1
    cc.compile(ir, exit="bangc", after="dsa@supplied")
    opts = cc.configuration["exits"]["bangc"]["options"]
    opts["arguments"][0]["strides"] = [16384, 256, 2]
    strided = cc.derive({"exits": {"bangc": {"options": opts}}})
    other = strided.compile(root, exit="bangc", through="dsa@supplied", text=True)
    assert b'"dsa.load_element"' in other and other.count(b'"dsa.transpose_panel"') == 1


@pytest.mark.parametrize("depth,rows", [(64, 128), (159, 273)])
def test_cooperative_activation_transposes_only_the_live_stripe(depth, rows):
    cc, root = specialize("bangc", transposed_left, [(16, depth, rows), (16, depth, 128), (16, rows, 128)])
    opts = cc.configuration["exits"]["bangc"]["options"]
    opts.update(
        calibration="mlu370",
        clusters=4,
        cores=4,
        isa=372,
        nram_bytes=786432,
        wram_bytes=1048576,
        sram_bytes=4194304,
    )
    nodes = {
        "block": {"decisions": {"levels/execution/block::contraction": {"candidate": "256x256x128"}}},
        "dsa": {"decisions": {"levels/storage/dsa::panel-supply": {"candidate": "shared-tile-16"}}},
    }
    with cc.derive({"nodes": nodes, "exits": {"bangc": {"options": opts}}}) as selected:
        stage = selected.compile(root, exit="bangc", through="dsa@supplied", text=True)
        assert b'"dsa.cluster_range"' in stage
        assert b'"dsa.load_element"' not in stage
        assert stage.count(b'"dsa.transpose_panel"') >= 2
        assert b"cnrtFuncTypeUnion4" in selected.compile(stage, exit="bangc", after="dsa@supplied")


@pytest.mark.parametrize("target", ["triton", "cutile", "mojo"])
def test_bound_wy_program_reuses_steps_and_resets_panels(target):
    torch = pytest.importorskip("torch")
    from rvv_support import require_backend

    if target != "mojo":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        require_backend(target)

    device = "cpu" if target == "mojo" else "cuda"
    rng = torch.Generator().manual_seed(88)

    def sample(shape):
        return (torch.randn(shape, generator=rng) * 0.1).to(torch.bfloat16).to(device)

    shape = (1, 129, 2, 128)
    q, k, v = [sample(shape) for _ in range(3)]
    gate, beta = -sample(shape[:-1]).abs(), sample(shape[:-1]).sigmoid()
    scale = 128**-0.5
    call = I.jit(chunk_gated_delta, backend=target).prepare(q, k, v, gate, beta, scale)
    assert tuple(call.labels) == ("delta_prepare", "delta_recurrence")
    for i in range(2):
        if i:
            v.mul_(-1)
        call.execute()
        y, state = call.result()
        # Independent time-step recurrence on the host.
        qs, ks, vs, gates, betas = [t[0].cpu().double() for t in (q, k, v, gate, beta)]
        s = torch.zeros((2, 128, 128), dtype=torch.float64)
        reference = []
        for a, b, values, g, strength in zip(qs, ks, vs, gates, betas, strict=True):
            s.mul_(g.exp()[:, None, None])
            correction = (values - torch.einsum("hd,hdv->hv", b, s)) * strength[:, None]
            s.add_(b[:, :, None] * correction[:, None, :])
            reference.append(torch.einsum("hd,hdv->hv", a, s) * scale)
        torch.testing.assert_close(y[0].cpu().double(), torch.stack(reference), atol=0.002, rtol=0.02)
        torch.testing.assert_close(state[0].cpu().double(), s, atol=0.002, rtol=0.02)


@pytest.mark.parametrize("target", ["triton", "cutile", "bangc", "mojo", "rvv"])
def test_matrix_carry_keeps_a_single_ordered_time_loop(target):
    w = (32, 2, 8, 64, 128)
    shapes = [w, w, w, (*w[:-1], 64), w, w[:3], (2, 2048, 8, 128), (2, 8, 128, 128)]
    cc, root = specialize(target, delta_recurrence, shapes)
    if target in ("mojo", "rvv"):
        ir = cc.compile(root, exit=target, through="cpu@vectorized", text=True)
        assert b"cpu.carry_vector" in ir and b"memref.alloca" in ir
        assert ir.count(b"cpu.panel_product") == 4
        assert b"cpu.owner_batch = 1 " in ir
    else:
        ir = cc.compile(root, exit=target, through="block@formed", text=True)
        assert ir.count(b"scf.for ") == ir.count(b"block.panel_carry") == 1
        assert ir.count(b'"block.tile_dot"') == 4
        if target == "bangc":
            dsa = cc.compile(root, exit=target, through="dsa@supplied", text=True)
            assert dsa.count(b'"dsa.panel_contract"') == 4
        else:
            assert b"-> (tensor<128x16xf32>)" in ir
            with cc.derive({"exits": {target: {"options": {"sm_count": 48}}}}) as smaller:
                full = smaller.compile(root, exit=target, through="block@formed", text=True)
                assert b"-> (tensor<128x32xf32>)" in full
            text = cc.compile(root, exit=target)
            assert text.count(b"tl.dot(" if target == "triton" else b"ct.mma(") == 4
    cc.compile(root, exit=target)


def test_dynamic_host_launch_loops_are_rejected():
    with pytest.raises(ValueError, match="I.ordered"):

        @I.program
        def invalid(x):
            for _ in I.static_range(x.dim(0)):
                I.fill(x, 0.0)
            return x


@pytest.mark.parametrize("target", ["triton", "cutile", "bangc"])
def test_preparation_exposes_every_parallel_row(target):
    from examples.recurrences.delta import delta_panels, delta_weights

    q = (512, 64, 128)
    pre = (2, 8, 32, 64)
    solved = (*pre, 256)
    w = (32, 2, 8, 64, 128)
    for kernel, shapes in (
        (delta_panels, [q, q, pre, pre, solved] + [w] * 4),
        (delta_weights, [(512, 64, 64), pre, (*w[:-1], 64)]),
    ):
        cc, ir = specialize(target, kernel, shapes)
        package, report = cc.compile_runtime(ir, exit=target)
        grid = json.loads(package)["grid"]
        assert grid[0] >= 256
        assert "owners-1" not in [entry["structure"] for entry in report["decisions"]]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("heads,pointer,array", [(2, 4, 4), (4, 4, 8), (8, 4, 16), (16, 8, 16)])
def test_recurrent_state_groups_independent_columns(target, heads, pointer, array):
    columns = pointer if target == "triton" else array
    shape = (2, 2048, heads, 128)
    cc, ir = specialize(
        target, gated_delta, [shape] * 3 + [shape[:-1]] * 2 + [shape, (2, heads, 128, 128), None]
    )
    package, _ = cc.compile_runtime(ir, exit=target)
    artifact = json.loads(package)
    owners = 2 * heads * 128
    blocks = artifact["grid"][0]
    assert blocks * columns == owners
    assert f"({owners // blocks},128)" in artifact["source"]
    source = cc.compile(ir, exit=target, through=target + "@fragments", text=True)
    dims, axis = ((128, columns), 0) if target == "cutile" else ((columns, 128), 1)
    assert any(f"tensor<{dims[0]}x{dims[1]}xf32>".encode() in line and b"scf.for" in line
               for line in source.splitlines())
    assert any(b"tile_reduce" in line and f"axis = {axis}".encode() in line for line in source.splitlines())
    if target == "triton":
        assert b"block.pipeline_stages" in source and "tl.range(" in artifact["source"]
    else:
        assert artifact["source"].count("static_shape_dims=") == 7
        assert artifact["source"].count("static_stride_dims=") == 7


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_carry_overlap_is_limited_by_grid_and_pipelined_columns(target):
    shape = (2, 512, 8, 128)
    cc, ir = specialize(target, gated_delta,
                        [shape] * 3 + [shape[:-1]] * 2 + [shape, (2, 8, 128, 128), None])
    _, report = cc.compile(ir, exit=target, explain=True)
    terms = {d["candidate"]: d["terms"] for e in report["events"]
             if e["action"] == "candidate" and (d := e["details"]).get("estimated")
             and "carry_reduction_overlap" in d.get("terms", {})}
    assert "prefetch16-4" in terms and "prefetch16-8" in terms
    for candidate, estimate in terms.items():
        overlap = estimate["carry_reduction_overlap"]["value"]
        concurrent = estimate["carry_blocks_per_active_sm"]["value"]
        columns = estimate["carry_columns"]["value"]
        assert 1 <= overlap <= min(4, columns, concurrent)
        fill = estimate["carry_exchange_fill"]["value"]
        assert fill == (min(1, columns / 16) if target == "cutile" else 1)
        if target == "cutile" or columns == 1:
            assert overlap == 1
    if target == "triton":
        assert (terms["prefetch16-4"]["carry_reduction_overlap"]["value"] >
                terms["prefetch16-8"]["carry_reduction_overlap"]["value"] > 1)
