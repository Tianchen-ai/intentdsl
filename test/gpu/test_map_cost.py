"""Check single-loop row publication costs against the emitted member strips."""

import ast
import json
import math

import intentdsl as I
import pytest

from examples.elementwise.ops import dropout
from examples.linalg.mixing import mix_residual


@I.kernel
def pointwise(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        for col in I.ordered(x.dim(1)):
            y[row, col] = x[row, col] + I.f32(0.5)


@I.kernel
def ordered_carry(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        value = I.f32(0.0)
        for col in I.ordered(x.dim(1)):
            value = value * I.f32(0.25) + x[row, col]
            y[row, col] = value


@I.kernel
def updated_origin(x: I.InOut[I.f32, ("M", "N")]):
    for row in I.parallel(x.dim(0)):
        for col in I.ordered(x.dim(1)):
            x[row, col] = x[row, 0] + x[row, col]


@I.kernel
def short_product(left: I.In[I.f32, ("B", "O", "K")],
                  right: I.In[I.f32, ("B", "K", "N")],
                  residual: I.In[I.f32, ("B", "N")],
                  out: I.Out[I.f32, ("B", "O", "N")]):
    for b in I.parallel(left.dim(0)):
        product = I.matmul(left[b, :, :], right[b, :, :], acc=I.f32)
        out[b, :, :] = product - residual[b, :][None, :]


def lower(kernel, backend, width, sm=90, *, stride=1, registers=65536, workers=1024,
          fixed=None, allow_tma=False):
    options = dict(sm=sm, calibration=f"sm{sm}", sm_count=132 if sm == 90 else 170,
                   warp_size=32, index_bits=32 if backend == "cutile" else 64,
                   max_threads=workers, registers=registers, allow_tma=allow_tma,
                   shared_per_block=49152, dynamic_shared_per_block=232448 if sm == 90 else 101376)
    shapes = [[8192, width]] * (1 if kernel is updated_origin else 2)
    if kernel is dropout:
        shapes.extend([[], [], []])
    options["arguments"] = [
        dict(shape=shape, strides=[width * stride, stride] if shape else [], alias_group=i)
        for i, shape in enumerate(shapes)
    ]
    config = {"exits": {backend: {"options": options}}}
    if fixed:
        config["nodes"] = {"block": {"decisions": {
            "levels/execution/block::ordered-owners": {"candidate": fixed}
        }}}
    with I.Compiler(configuration=config) as compiler:
        emitted, report = compiler.compile(I.canonical_ir(kernel), exit=backend, explain=True)
    events = [e["details"] for e in report["events"] if e["action"] == "candidate"]
    terms = {e["candidate"]: {k: v["value"] for k, v in e["terms"].items()} for e in events}
    winner, = (d["structure"] for d in report["decisions"] if d["family"].endswith("::ordered-owners"))
    artifact = json.loads(emitted)
    if winner.startswith("tiled-"):
        assert artifact["grid"] == [width // terms[winner]["map_strip_width"], 8192, 1]
    return winner, terms, artifact["source"]


@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("kernel,expected", [(pointwise, 1024), (dropout, 2048)])
def test_dense_map_respects_transfer_register_and_stride_budgets(sm, kernel, expected):
    for width, options, limit in ((4096, {}, expected), (4097, {}, 512),
                                  (4096, {"stride": 2}, 512),
                                  (4096, {"workers": 128}, 512),
                                  (4096, {"registers": 4096}, 512)):
        winner, terms, src = lower(kernel, "triton", width, sm, **options)
        assert terms["owners-1"]["map_strip_width"] == limit
        if winner.startswith("tiled-"):
            assert winner == f"tiled-1x{limit}" and width % limit == 0
            assert not any(isinstance(n, ast.For) for n in ast.walk(ast.parse(src)))
            winner, terms, src = lower(kernel, "triton", width, sm, fixed="owners-1", **options)
            assert winner == "owners-1"
        # An unaligned width can favor a multi-row tile. Its member
        # stride is charged for the realized row count.
        stride = terms[winner]["map_strip_width"]
        assert stride == (limit if winner == "owners-1" else max(16, 512 // int(winner[7:])))
        loop, = [loop.iter for loop in ast.walk(ast.parse(src)) if isinstance(loop, ast.For)]
        assert tuple(map(ast.literal_eval, loop.args)) == (0, width, stride)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("width", [1025, 4096, 4097, 8192])
def test_row_map_prices_the_emitted_loop(backend, sm, width):
    winner, terms, source = lower(dropout, backend, width, sm)
    chosen = terms[winner]
    assert chosen["map_resident_waves"] <= chosen["issue_waves"]
    if width % 512 == 0:
        packet = terms["owners-1"]["map_strip_width"]
        assert winner == f"tiled-1x{packet}"
        assert chosen["map_strip_steps"] == 1
        assert chosen["independent_blocks"] == 8192 * width // packet
        assert chosen["map_transfer_bytes"] == terms["owners-1"]["map_transfer_bytes"]
        assert not any(isinstance(n, ast.For) for n in ast.walk(ast.parse(source)))
        winner, terms, source = lower(dropout, backend, width, sm, fixed="owners-1")
        chosen = terms[winner]
    else:
        assert all(not name.startswith("tiled-") for name in terms)
    assert chosen["map_strip_steps"] == math.ceil(width / chosen["map_strip_width"])
    assert chosen["map_strip_steps"] < terms["owners-64"]["map_strip_steps"]
    assert terms["owners-64"]["map_resident_waves"] == 1
    # Recover the actual loop stride through both downstream emitters.
    ranges = [loop.iter for loop in ast.walk(ast.parse(source)) if isinstance(loop, ast.For)]
    loop, = ranges
    assert tuple(map(ast.literal_eval, loop.args)) == (0, width, chosen["map_strip_width"])


@pytest.mark.parametrize("sm,tma,expected", [(90, True, 2048), (90, False, 512), (120, True, 512)])
def test_packet_respects_native_transfer_capacity(sm, tma, expected):
    winner, terms, _ = lower(dropout, "cutile", 4096, sm, allow_tma=tma)
    assert terms["owners-1"]["map_strip_width"] == expected
    assert winner == f"tiled-1x{expected}"


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_independent_columns_preserve_random_coordinates(backend):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    if backend == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.arange(4096, device="cuda").repeat(37, 1).half() + 1
    args = (x, 7001, .23, 1. / .77)

    def run(tag):
        config = {"nodes": {"block": {"decisions": {
            "levels/execution/block::ordered-owners": {"candidate": tag}
        }}}}
        call = I.jit(dropout, backend=backend, configuration=config, tuning="launch")
        y = torch.full_like(x, torch.nan)
        call.prepare(*args, outputs=y).execute()
        return y

    serial = run("owners-1")
    props = torch.cuda.get_device_properties(x.device)
    packet, _, _ = lower(dropout, backend, 4096, props.major * 10 + props.minor, allow_tma=True,
                         registers=props.regs_per_multiprocessor, workers=props.max_threads_per_block)
    assert packet.startswith("tiled-1x")
    parallel = run(packet)
    assert torch.isfinite(serial).all() and (serial[0] != serial[-1]).any()
    torch.testing.assert_close(serial, parallel, rtol=0., atol=0.)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("width", [7, 17, 64])
def test_narrow_map_groups_rows_and_charges_masked_members(backend, width):
    winner, terms, _ = lower(pointwise, backend, width)
    assert terms[winner]["independent_blocks"] < terms["owners-1"]["independent_blocks"]
    assert terms[winner]["map_strip_steps"] == math.ceil(width / terms[winner]["map_strip_width"])
    assert terms["owners-1"]["map_member_issue_groups"] > 1


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("kernel", [ordered_carry, updated_origin])
def test_carried_and_overlapping_rows_are_not_priced_as_independent(backend, kernel):
    _, terms, _ = lower(kernel, backend, 64)
    assert "owners-1" in terms
    assert all("map_strip_steps" not in row for row in terms.values())


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("width, depth", [(4096, 4), (1031, 3), (1024, 32)])
def test_short_product_preserves_the_reduction_and_splits_full_strips(backend, width, depth):
    from compiler_profiles import specialize
    shapes = [(2048, 4, depth), (2048, depth, width), (2048, width), (2048, 4, width)]
    cc, source = specialize(backend, short_product, shapes)
    formed = cc.compile(source, exit=backend, through="block@formed", text=True)
    if depth == 32:
        assert b"block.native_product" in formed
        return
    assert b"block.native_product" not in formed
    assert formed.count(b"arith.addf") == formed.count(b"arith.mulf") == depth
    assert formed.count(b"scf.for ") == 1
    native = json.loads(cc.compile(source, exit=backend))
    code = native["source"]
    ranges = [loop.iter for loop in ast.walk(ast.parse(code)) if isinstance(loop, ast.For)]
    if width == 1031:
        assert len(ranges) == 1 and ast.literal_eval(ranges[0].args[-1]) >= 16
    else:
        assert not ranges and native["grid"][1] == 2048 and native["grid"][0] > 1
        if backend == "cutile":
            assert "ct.gather(" not in code and "ct.scatter(" not in code
            assert code.count("ct.load(") == depth + 2
            assert code.count("ct.extract(") == depth
    if backend == "triton":
        assert ("mask=" in code) == (width == 1031)
    with cc.derive({"nodes": {"block": {"optimizations": {
            "levels/execution/block::expose-short-products": False}}}}) as plain:
        ir = plain.compile(source, exit=backend, through="block@formed", text=True)
        assert b"block.native_product" in ir and ir.count(b"scf.for ") == 2


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("depth", [2, 4])
def test_outer_product_counts_shared_columns_and_row_snapshots(backend, depth):
    from compiler_profiles import specialize
    b, n = 2048, 4096
    shapes = [(b, depth, n), (b, n), (b, depth), (b, depth, depth), (b, depth, n)]
    cc, ir = specialize(backend, mix_residual, shapes)
    native, report = cc.compile(ir, exit=backend, explain=True)
    data = json.loads(native)
    chosen, = [e["details"] for e in report["events"]
               if e["action"] == "candidate" and e["details"]["selected"]]
    terms = {k: v["value"] for k, v in chosen["terms"].items()}
    assert terms["map_shared_rows"] == depth
    assert data["grid"][1] == b and data["grid"][0] * terms["map_strip_width"] == n
    coefficients = b * depth * data["grid"][0] * (depth + 1) * 4
    pid = "ct.bid" if backend == "cutile" else "tl.program_id"
    assert data["source"].index(pid + "(1)") < data["source"].index(pid + "(0)")
    assert terms["map_coefficient_bytes"] == coefficients
    assert terms["map_transfer_bytes"] == b * n * (2 * depth + 1) * 2 + coefficients
    stage = cc.compile(ir, exit=backend, through=f"{backend}@callable", text=True)
    pid_line = next(line for line in stage.splitlines() if b'.tile_pid"' in line)
    broken = stage.replace(pid_line, pid_line.replace(b"block.columns_first", b"missing_axis"))
    assert broken != stage
    with pytest.raises(I.CompilationError, match="physical grid"):
        cc.compile(broken, exit=backend, after=f"{backend}@callable")
    if backend == "cutile":
        assert "ct.gather(" not in data["source"] and "ct.scatter(" not in data["source"]
        assert data["source"].count("ct.load(") == depth + 3
        assert data["source"].count("ct.extract(") == depth


@pytest.mark.parametrize("read", [0, 2, 3])
def test_outer_product_rejects_alias_with_snapshot_or_column(read):
    from compiler_profiles import specialize
    shapes = [(2048, 4, 4096), (2048, 4096), (2048, 4), (2048, 4, 4), (2048, 4, 4096)]
    cc, ir = specialize("cutile", mix_residual, shapes)
    args = cc.configuration["exits"]["cutile"]["options"]["arguments"]
    args[-1]["alias_group"] = args[read]["alias_group"]
    config = {"exits": {"cutile": {"options": {"arguments": args}}},
              "nodes": {"block": {"decisions": {
                  "levels/execution/block::ordered-owners": {"candidate": "tiled-4x128"}
              }}}}
    with cc.derive(config) as checked, pytest.raises(I.CompilationError, match="unavailable candidate"):
        checked.compile(ir, exit="cutile")


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("width", [1031, 4096])
def test_column_tail_and_narrow_publication_on_device(backend, width):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if backend == "cutile" else "triton")
    seed = torch.Generator().manual_seed(385)
    def exact(*shape):
        return (torch.randint(-4, 5, shape, generator=seed).float()/8).cuda()
    x = exact(27, 4, width).bfloat16()
    layer = exact(27, width).bfloat16()
    post = exact(27, 4)
    mix = exact(27, 4, 4)
    expected = (mix @ x.float() + post[..., None] * layer.float()[:, None, :]).bfloat16()
    actual = I.jit(mix_residual, backend=backend)(x, layer, post, mix)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_map_tail_and_ordered_updates_on_device(backend):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if backend == "cutile" else "triton")
    x = torch.arange(273 * 1031, dtype=torch.float32, device="cuda").reshape(273, 1031)
    y = torch.empty_like(x)
    I.jit(pointwise, backend=backend)(x, y)
    torch.testing.assert_close(y, x + 0.5, rtol=0, atol=0)

    row = x[:17, :19].contiguous()
    expected = row.clone()
    expected[:, 0] *= 2
    expected[:, 1:] += expected[:, :1]
    I.jit(updated_origin, backend=backend)(row)
    torch.testing.assert_close(row, expected, rtol=0, atol=0)
