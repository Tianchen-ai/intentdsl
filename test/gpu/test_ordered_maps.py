"""Independent owners of an ordered matrix map share a register tile."""

import json
import pytest
import intentdsl as I
from examples.linalg.mixing import balance_logits
from compiler_profiles import profile, specialize


@I.kernel
def center_columns(x: I.In[I.f32, ("B", "M", "N")], y: I.Out[I.f32, ("B", "M", "N")]):
    for b in I.parallel(x.dim(0)):
        state = x[b, :, :]
        for _ in I.ordered(3):
            state = I.sum(state, axis=0)[None, :] - state
        y[b, :, :] = state


def config(target, author, shape, reason=""):
    cc, ir = specialize(target, author, [shape] * (1 if author is balance_logits else 2))
    cfg = profile(target)
    options = cfg["exits"][target]["options"]
    args = cc.configuration["exits"][target]["options"]["arguments"]
    if reason == "alias":
        args[1]["alias_group"] = args[0]["alias_group"]
    if reason == "pitch":
        args[0]["strides"][0] += 1
    if reason == "overlap":
        args[-1]["strides"][0] -= 1
    if reason == "strict":
        options["fpmath_mode"] = "strict"
    if reason == "nonzero_seed":
        marker = b"value = 0.0 : f32"
        assert marker in ir
        ir = ir.replace(marker, b"value = 1.0 : f32", 1)
    options["arguments"] = args
    return cc.derive(cfg), ir


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_index_output_does_not_require_a_fixed_panel_element_width(target):
    from examples.indexing.insertion_top_k import insertion_top_k

    cc, ir = specialize(target, insertion_top_k, [(3, 7), (3, 4), (3, 4)])
    with cc:
        stage = cc.compile(ir, exit=target, through="block@segments", text=True)
        assert b"block.ordered_map" not in stage
        assert json.loads(cc.compile_runtime(ir, exit=target)[0])["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("author,shape,reductions", [
    (balance_logits, (8192, 4, 4), 2), (center_columns, (8195, 4, 8), 1),
])
def test_one_ordered_step_keeps_every_logical_matrix_axis(target, author, shape, reductions):
    cc, ir = config(target, author, shape)
    with cc:
        code = cc.compile(ir, exit=target, through="block@segments", text=True)
        package = json.loads(cc.compile_runtime(ir, exit=target)[0])
        disabled = {"nodes": {"block": {"optimizations": {
            "levels/execution/block::ordered-panel-maps": False,
        }}}}
        with cc.derive(disabled) as control:
            scalar = control.compile(ir, exit=target, through="block@segments", text=True)
    assert b"block.ordered_map" in code and b"block.ordered_map" not in scalar
    assert code.count(b"scf.for") == code.count(b"block.runtime_range") == 1
    assert code.count(b"block.tile_reduce") == reductions
    source = package["source"]
    assert source.count(".sum(") == reductions
    assert source.count(".load(") == source.count(".store(") == 1
    assert ".gather(" not in source and ".scatter(" not in source
    assert source.index(".load(") < source.index(" in range(") < source.index(".store(")
    if author is balance_logits:
        assert source.count("tl.div_rn(" if target == "triton" else "ct.truediv(") == 2
    if target == "triton" and shape[0] % 2:
        assert source.count("mask=") == 2
    if target == "cutile":
        assert all(row["native"].get("num_worker_warps") in (None, 4, 8) for row in package["rows"])


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", ["alias", "pitch", "overlap", "strict", "nonzero_seed", "odd"])
def test_no_ordered_map_without_exact_reduction_and_address_proof(target, reason):
    shape = (1024, 3 if reason == "odd" else 4, 8)
    cc, ir = config(target, center_columns, shape, reason)
    with cc:
        stage = cc.compile(ir, exit=target, through="block@segments", text=True)
    assert b"block.ordered_map" not in stage


@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("author,shape", [
    (balance_logits, (8192, 4, 4)), (center_columns, (8195, 4, 8)),
])
def test_ordered_planes_keep_axis_arithmetic_when_packing_columns(sm, author, shape):
    cc, ir = specialize("cutile", author, [shape] * (1 if author is balance_logits else 2))

    def lower(enabled):
        cfg = profile("cutile", sm)
        cfg["exits"]["cutile"]["options"]["contiguous_owner_rows"] = enabled
        with cc.derive(cfg) as kernel:
            return json.loads(kernel.compile_runtime(ir, exit="cutile")[0])

    packed, dynamic = lower(True), lower(False)
    for token in ("static_shape_dims=", "static_stride_dims="):
        assert token in packed["source"] and token not in dynamic["source"]
    planes = 128 * 4 // (shape[1] * shape[2])
    while shape[0] // planes < 2 * (132 if sm == 90 else 170):
        planes //= 2
    assert packed["grid"][0] == (shape[0] + planes - 1) // planes
    assert dynamic["grid"][0] > packed["grid"][0]
    for token in ("ct.sum(", "ct.truediv(", "ct.RoundingMode.RN", "ct.load(", "ct.store("):
        assert packed["source"].count(token) == dynamic["source"].count(token)
    assert "APPROX" not in packed["source"]


@pytest.mark.parametrize("author,width", [(balance_logits, 4), (center_columns, 8)])
@pytest.mark.parametrize("words", [128, 256, 512])
def test_direct_register_input_and_bulk_publication_are_independent(author, width, words):
    shape = (8192, 4, width)
    cc, ir = specialize("cutile", author, [shape] * (1 if author is balance_logits else 2))
    cfg = profile("cutile", 120)
    rows = words // (4 * width)
    cfg["nodes"] = {"block": {"decisions": {
        "levels/execution/block::ordered-plane-group": {"candidate": f"planes-{rows}"}}}}
    with cc.derive(cfg) as c:
        program = json.loads(c.compile(ir, exit="cutile"))
    src = program["source"]
    load, = (line for line in src.splitlines() if "ct.load(" in line)
    store, = (line for line in src.splitlines() if "ct.store(" in line)
    assert ("allow_tma=True" in load) == (words > 256)
    assert "allow_tma=True" in store
    assert program["grid"][0] == 8192 // rows


@pytest.mark.parametrize("n,enabled", [(8192, True), (8193, False)])
def test_complete_planes_can_transfer_state_both_ways(n, enabled):
    shape = (n, 4, 4)
    cc, ir = specialize("cutile", balance_logits, [shape])
    cfg = profile("cutile", 90)
    with cc.derive(cfg) as compiler:
        program = json.loads(compiler.compile(ir, exit="cutile"))
        assert program["source"].count("allow_tma=True") == (2 if enabled else 0)
        stage = compiler.compile(ir, exit="cutile", through="cutile@callable", text=True)
        assert (b"ct_src.bulk_store" in stage) == enabled
        if enabled:
            with cc.derive({"exits": {"cutile": {"options": {"allow_tma": False}}}}) as no_bulk:
                assert "allow_tma=True" not in json.loads(no_bulk.compile(ir, exit="cutile"))["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("author,shape,depth", [
    (balance_logits, (8195, 4, 4), 80), (center_columns, (8195, 4, 8), 6),
])
def test_ordered_group_replay_is_bounded_by_axis_and_resource_proofs(target, author, shape, depth):
    cc, ir = config(target, author, shape)
    key = "levels/execution/block::ordered-plane-group"
    with cc:
        _, report = cc.compile(ir, exit=target, through="block@segments", explain=True)
        options = [e["details"] for e in report["events"] if e["action"] == "candidate"]
        assert len(options) > 1 and sum(d["selected"] for d in options) == 1

        def replay(label):
            cfg = {"nodes": {"block": {"decisions": {key: {"candidate": label}}}}}
            with cc.derive(cfg) as forced:
                return json.loads(forced.compile_runtime(ir, exit=target)[0])

        for row in options:
            n = int(row["candidate"].removeprefix("planes-"))
            assert row["implementations"] == [f"exits/{target}::row-collective"]
            assert row["terms"]["axis_tree_depth"]["value"] == depth
            assert row["terms"]["plane_state_words"]["value"] == n * shape[1] * shape[2]
            assert row["terms"]["plane_padding"]["value"] == -shape[0] % n
            assert replay(row["candidate"])["grid"][0] == (shape[0] + n - 1) // n
        with pytest.raises(I.CompilationError):
            replay("planes-3")


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_ordered_matrix_maps_keep_tail_owners_independent(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    rng = torch.Generator().manual_seed(481)
    inp = torch.randn(2053, 4, 4, generator=rng).to("cuda")
    saved = inp.clone()
    ref = saved.double().exp()
    for _ in range(20):
        ref /= ref.sum(-1, keepdim=True)
        ref /= ref.sum(-2, keepdim=True)
    I.jit(balance_logits, backend=target).prepare(inp, 20).execute()
    torch.testing.assert_close(inp, ref.float(), atol=2.e-6, rtol=1.e-5)
    x = torch.randint(-5, 6, (2053, 4, 8), generator=rng).float().cuda()
    expected = x
    for _ in range(3):
        expected = expected.sum(-2, keepdim=True) - expected
    buf = torch.full((2055, 4, 8), -101., device="cuda")
    I.jit(center_columns, backend=target).prepare(x, outputs=(buf[1:-1],)).execute()
    torch.testing.assert_close(buf[1:-1], expected, rtol=0, atol=0)
    assert (buf[[0, -1]] == -101.).all()
