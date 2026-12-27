"""A checked product must retain both the normalized and literal paths."""
import json

import intentdsl as I
import pytest

from examples import attention
from test_segmented_programs import specialize


def lower(length, *, candidate=None, **options):
    shape = (2, 8, length, 64)
    kv = (2, 2, length, 64)
    cc, _ = specialize("cutile", attention, [shape, kv, kv, shape, None])
    ir = I.canonical_ir(attention, dimensions={
        "*B": (2,), "HQ": 8, "HK": 2, "Q": length, "K": length,
        "D": 64, "DV": 64, "Element": "bf16"})
    opts = {"allow_tma": True, "index_bits": 32, **options}
    cfg = {"exits": {"cutile": {"options": opts}}}
    if candidate:
        cfg["nodes"] = {"block": {"decisions": {
            "levels/execution/block::ordered-owners": {"candidate": candidate}}}}
    with cc.derive(cfg) as target:
        return json.loads(target.compile_runtime(ir, exit="cutile")[0])


def test_cutile_guarded_reductions_use_regular_loads():
    guarded = lower(2048, checked_ranges=False)
    assert guarded["pre_stage"]["entry"] == "value_bounds"
    src = guarded["source"].partition("def kernel(")[2]
    assert "ct.mma(" in src and "ct.load(" in src and "else:" in src
    assert "allow_tma=True" not in src
    assert {r["native"]["occupancy"] for r in guarded["rows"]} == {1, 2}
    direct = lower(512)
    assert "pre_stage" not in direct and "allow_tma=True" in direct["source"]


@pytest.mark.parametrize("length", [512, 2048, 2049])
def test_static_checked_views_keep_the_dynamic_value_guard_and_both_paths(length):
    hints = {"l2_cache_bytes": 50 << 20, "checked_ranges": False}
    # Compare fixed and dynamic views on the same checked geometry. A
    # wider member tile may instead retain the entire score plane.
    if length == 512:
        hints["candidate"] = "pair-64x32"
    checked = lower(length, **hints)
    plain = lower(length, fixed_segment_views=False, **hints)
    assert checked["pre_stage"] == plain["pre_stage"]
    assert checked["grid"] == plain["grid"] and checked["rows"] == plain["rows"]
    assert {row["native"].get("num_worker_warps", 4) for row in checked["rows"]} == {4, 8}
    assert "static_shape_dims" not in plain["source"]
    pre, body = checked["source"].split("def kernel(")
    for src in (pre, body):
        assert "static_shape_dims" in src and "static_stride_dims" in src
    assert "allow_tma=True" not in body and "else:" in body
    assert body.count("ct.mma(") == plain["source"].count("ct.mma(")


@pytest.mark.parametrize("length", [128, 512])
def test_inline_value_check_keeps_both_arms_on_ordinary_rectangles(length):
    shape = (2, 8, length, 64)
    kv = (2, 2, length, 64)
    cc, _ = specialize("cutile", attention, [shape, kv, kv, shape, None])
    ir = I.canonical_ir(attention, dimensions={
        "*B": (2,), "HQ": 8, "HK": 2, "Q": length, "K": length,
        "D": 64, "DV": 64, "Element": "bf16"})
    cfg = {"nodes": {"block": {"decisions": {
        "levels/execution/block::ordered-owners": {"candidate": "pair-128x64"}}}},
        "exits": {"cutile": {"options": {"allow_tma": True, "index_bits": 32,
                                           "l2_cache_bytes": 50 << 20}}}}
    with cc.derive(cfg) as target:
        stage = target.compile(ir, exit="cutile", through="cutile@callable", text=True)
        data = json.loads(target.compile(stage, exit="cutile", after="cutile@callable"))
        assert "pre_stage" not in data
        src = data["source"]
        assert "allow_tma=True" not in src
        checked, literal = src.split("\n    else:", 1)
        assert all("ct.load(" in part and "ct.mma(" in part for part in (checked, literal))
        bad = stage.replace(b"allow_tma = false", b"allow_tma = true", 1)
        assert bad != stage
        with pytest.raises(I.CompilationError, match="conditional matrix transfer"):
            target.compile(bad, exit="cutile", after="cutile@callable")


def test_scoring_replays_retention_without_inserting_a_phantom_bounds_launch():
    q, kv = (2, 8, 512, 64), (2, 2, 512, 64)
    cc, _ = specialize("cutile", attention, [q, kv, kv, q, None])
    ir = I.canonical_ir(attention, dimensions={
        "*B": (2,), "HQ": 8, "HK": 2, "Q": 512, "K": 512,
        "D": 64, "DV": 64, "Element": "bf16"})
    opts = dict(allow_tma=True, index_bits=32, l2_cache_bytes=50 << 20)
    with cc.derive({"exits": {"cutile": {"options": opts}}}) as target:
        stage, report = target.compile(ir, exit="cutile", through="block@normalized",
                                       text=True, explain=True)
        rows = {e["details"]["candidate"]: e["details"] for e in report["events"]
                if e["action"] == "candidate"}
        retained = rows["pair-64x128"]
        assert retained["selected"] and b"block.retain_dense_scores" in stage
        terms = retained["terms"]
        assert "bounds_panel_fill_ns" not in terms
        assert "sync" not in retained["machine_versions"]
        assert terms["retained_product_ops"]["value"] == 4 * 8192 * 512 * 64
        assert terms["retained_score_words"]["value"] == 64 * 512
        assert terms["retained_read_bytes"]["value"] == 2 * (8192 * 64 + 128 * 512 * 64 * 2)
        assert terms["retained_write_bytes"]["value"] == 2 * 8192 * 64
        assert "bounds_panel_fill_ns" in rows["pair-64x32"]["terms"]
        package = json.loads(target.compile_runtime(ir, exit="cutile")[0])
        assert "pre_stage" not in package and "allow_tma=True" in package["source"]
        assert package["source"].count("ct.mma(") == 8
        cfg = {"nodes": {"block": {"optimizations": {
            "levels/execution/block::place-value-bounds": False}}}}
        with target.derive(cfg) as disabled:
            _, control = disabled.compile(ir, exit="cutile", through="block@decided",
                                          text=True, explain=True)
            assert not any("retained_score_words" in e["details"].get("terms", {})
                           for e in control["events"] if e["action"] == "candidate")


def test_checked_prefix_default_tracks_the_measured_device():
    sm120 = dict(sm=120, calibration="sm120", dynamic_shared_per_block=101376)
    data = lower(2048, **sm120)
    assert data["source"] == lower(2048, checked_prefix=True, ordered_product_loads=False, **sm120)["source"]
    assert data["source"] != lower(2048, checked_prefix=False, **sm120)["source"]
    assert lower(2048)["source"] == lower(2048, checked_prefix=True, ordered_product_loads=True)["source"]
    assert lower(2048, checked_prefix=False)["source"] == lower(
        2048, checked_prefix=False, ordered_product_loads=False)["source"]


@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
def test_checked_panel_phases_keep_the_literal_branch(prefix, ordered):
    data = lower(2048, checked_prefix=prefix, ordered_product_loads=ordered, checked_ranges=False)
    src = data["source"].partition("def kernel(")[2]
    checked, literal = src.split("\n    else:", 1)
    assert data["pre_stage"]["entry"] == "value_bounds" and "allow_tma=True" not in src
    assert literal.count("ct.mma(") == 3
    assert checked.count("ct.mma(") == (4 if prefix else 2)
    if prefix:
        first, last = checked.split(" in range(")[1:]
        assert "ct.mma(" in first and "ct.mma(" in last
        assert ">=" not in first and ">=" in last
    if ordered:
        assert "ct.transpose(" not in src and "order=(0,1,3,2)" in src
        assert "latency=2" in src and "latency=4" in src
    else:
        assert "ct.transpose(" in src and "order=" not in src


def test_checked_descriptor_loop_keeps_the_diagonal_and_the_literal_path():
    q, kv = (2, 8, 2048, 64), (2, 2, 2048, 64)
    cc, _ = specialize("triton", attention, [q, kv, kv, q, None])
    ir = I.canonical_ir(attention, dimensions={
        "*B": (2,), "HQ": 8, "HK": 2, "Q": 2048, "K": 2048,
        "D": 64, "DV": 64, "Element": "bf16"})
    def program(split, guard, reverse=False):
        opts = dict(allow_tma=True, host_descriptor_abi=True, index_bits=32,
                    checked_prefix=split, guard_empty_prefix=guard, l2_cache_bytes=50 << 20)
        with cc.derive({"exits": {"triton": {"options": opts}}}) as target:
            if reverse:
                fragments = target.compile(ir, exit="triton", through="triton@fragments", text=True)
                changed = fragments.replace(b"arith.cmpi sge,", b"arith.cmpi sle,")
                assert changed != fragments
                return json.loads(target.compile(changed, exit="triton", after="triton@fragments"))
            return json.loads(target.compile_runtime(ir, exit="triton")[0])
    split, basic, unguarded = program(True, True), program(False, True), program(True, False)
    assert split["pre_stage"] == basic["pre_stage"] == unguarded["pre_stage"]
    assert split["grid"] == basic["grid"] == unguarded["grid"]
    body = split["source"].split("def kernel(")[1]
    assert body.count("tl.dot(") == unguarded["source"].count("tl.dot(") == 7
    assert basic["source"].count("tl.dot(") == 5
    # The very same shapes with a reversed predicate do not imply a
    # complete prefix. In particular the first tile may be entirely invalid.
    assert program(True, True, reverse=True)["source"].count("tl.dot(") == 5
    before, prefix, tail, peak, literal = body.split(" in range(")
    assert before.count("if ") == 2
    assert unguarded["source"].split("def kernel(")[1].split(" in range(")[0].count("if ") == 1
    assert prefix.count("tl.dot(") == tail.count("tl.dot(") == literal.count("tl.dot(") == 2
    assert peak.count("tl.dot(") == 1
    assert ">=" not in prefix and ">=" in tail and ">=" in literal
    assert ".load(" in prefix and ".load(" in tail


@pytest.mark.parametrize("length", [512, 2048, 2049])
def test_checked_triton_prefix_on_device(length):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    gen = torch.Generator().manual_seed(903)
    q, k, v = [torch.randn((2, h, length, 64), generator=gen, dtype=torch.bfloat16).cuda()
               for h in (8, 2, 2)]
    def variant(split):
        cfg = {"exits": {"triton": {"options": {
            "checked_prefix": split, "guard_empty_prefix": True,
        }}}}
        return I.jit(attention, backend="triton", configuration=cfg)
    old, new = variant(False), variant(True)
    for invalid in (False, True):
        if invalid:
            v[..., -1, 0] = -torch.inf
        expected = old(q, k, v, .125)
        actual = new(q, k, v, .125)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("length", [2048, 2049])
@pytest.mark.parametrize("ordered", [False, True])
def test_checked_prefix_on_device(length, ordered):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    gen = torch.Generator().manual_seed(339)
    q, k, v = [torch.randn((2, h, length, 64), generator=gen, dtype=torch.bfloat16).cuda()
               for h in (8, 2, 2)]
    def variant(active):
        cfg = {"exits": {"cutile": {"options": {
            "checked_prefix": active, "ordered_product_loads": active and ordered,
        }}}}
        return I.jit(attention, backend="cutile", configuration=cfg)
    old, new = variant(False), variant(True)
    for invalid in (False, True):
        if invalid:
            v[..., -1, 0] = -torch.inf
        expected = old(q, k, v, .125)
        actual = new(q, k, v, .125)
        torch.testing.assert_close(actual, expected, rtol=0., atol=0., equal_nan=True)


@pytest.mark.parametrize("length,forced", [
    pytest.param(257, False, id="257"), pytest.param(2048, False, id="2048"),
    pytest.param(512, False, id="retained-512"), pytest.param(512, True, id="inline-512"),
])
def test_grouped_product_guard_on_device(length, forced):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    q = torch.zeros((2, 8, length, 64), dtype=torch.bfloat16, device="cuda")
    k = torch.zeros((2, 2, length, 64), dtype=q.dtype, device=q.device)
    v = torch.ones_like(k)
    if forced and torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    cfg = {"nodes": {"block": {"decisions": {
        "levels/execution/block::ordered-owners": {"candidate": "pair-128x64"}}}}} if forced else {}
    kernel = I.jit(attention, backend="cutile", configuration=cfg)
    out = kernel(q, k, v, .125)
    assert out.shape == q.shape and out.dtype == q.dtype
    torch.testing.assert_close(out, torch.ones_like(q), rtol=0, atol=0)
    # The literal path includes a zero weight times the masked nonfinite
    # payload. A traversal that simply prunes the suffix changes this result.
    v[..., -1, 0] = torch.inf
    out = kernel(q, k, v, .125)
    assert out[..., :-1, 0].isnan().all() and out[..., -1, 0].isposinf().all()
    torch.testing.assert_close(out[..., 1:], torch.ones_like(out[..., 1:]), rtol=0, atol=0)
