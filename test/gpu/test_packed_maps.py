"""One grid axis per independent member panel of an aligned packed map."""

import json

import intentdsl as I
import pytest

from compiler_profiles import profile, specialize
from examples import rotary_embedding
from examples.indexing.ops import embedding
from examples.indexing.relations import embedding_i32
from examples.elementwise.gates import silu_and_mul, geglu_tanh, addcmul
from examples.indexing.relations import roll_forward


@pytest.mark.parametrize("target,bits", [("cutile", 24), ("triton", 31)])
@pytest.mark.parametrize("delta", [-1, 0])
def test_owner_grid_limit_applies_to_all_search_entries(target, bits, delta):
    length = (1 << bits) + delta
    cc, ir = specialize(target, roll_forward, [(length,), (length,)])
    package, trace = cc.compile(ir, exit=target, explain=True)
    assert 0 < json.loads(package)["grid"][0] < (1 << bits)
    scalar, = [e["details"] for e in trace["events"]
               if e["action"] == "candidate" and e["details"]["candidate"] == "owners-1"]
    assert scalar["eliminated"] == (delta == 0)
    if delta == 0:
        assert not scalar["retained"]
        forced = {"levels/execution/block::ordered-owners": {"candidate": "owners-1"}}
        with cc.derive({"nodes": {"block": {"decisions": forced}}}) as c:
            with pytest.raises(I.CompilationError, match="owner grid exceeds target"):
                c.compile(ir, exit=target)


@pytest.mark.parametrize("target", ["cutile", "triton"])
def test_owner_count_is_not_a_limit_on_the_tensor_size(target):
    shape = (64, 128, 4096)
    cc, ir = specialize(target, addcmul, [shape, shape[:2], shape[:2], shape])
    for width in (1, 4):
        forced = {"levels/execution/block::ordered-owners": {"candidate": f"owners-{width}"}}
        with cc.derive({"nodes": {"block": {"decisions": forced}}}) as c:
            if target == "cutile" and width == 1:
                with pytest.raises(I.CompilationError, match="owner grid exceeds target"):
                    c.compile(ir, exit=target)
            else:
                assert json.loads(c.compile(ir, exit=target))["grid"] == [(1 << 25) // width, 1, 1]


@I.kernel
def combine_slices(x: I.In[I.f32, ("B", "K")], y: I.Out[I.f32, ("B", "N")]):
    I.require(x.dim(1) == 3 * y.dim(1))
    for i in I.parallel(x.dim(0)):
        n = y.dim(1)
        y[i, :] = (x[i, :n] - x[i, n:2*n]) * x[i, 2*n:]


def lower(target, kernel, *, sm=90, width=14336, rows=4096, stride=1, alias=False,
          forced=None, **options):
    views = [(rows, width * (3 if kernel is combine_slices else 2)), (rows, width)]
    if kernel is rotary_embedding:
        views = [(4, 4096, 32, 128), (4096, 64), (4096, 64), (4, 4096, 32, 128)]
    cc, ir = specialize(target, kernel, views)
    cfg = profile(target, sm)
    args = cc.configuration["exits"][target]["options"]["arguments"]
    if alias:
        args[-1]["alias_group"] = args[0]["alias_group"]
    if stride != 1:
        args[0]["strides"] = [v * stride for v in args[0]["strides"]]
    cfg["exits"][target]["options"].update(options, arguments=args)
    if forced:
        cfg["nodes"] = {"block": {"decisions": {
            "levels/execution/block::ordered-owners": {"candidate": forced}
        }}}
    with cc.derive(cfg) as c:
        source, report = c.compile(ir, exit=target, explain=True)
    chosen, = [e["details"] for e in report["events"]
               if e["action"] == "candidate" and e["details"]["selected"]]
    return json.loads(source), chosen


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("kernel", [silu_and_mul, geglu_tanh, combine_slices])
def test_translated_maps_issue_all_columns_once(target, kernel):
    native, choice = lower(target, kernel)
    terms = {k: v["value"] for k, v in choice["terms"].items()}
    assert choice["candidate"].startswith("tiled-")
    assert native["grid"][0] * terms["map_strip_width"] == 14336
    assert native["grid"][0] > 1 and terms["map_strip_steps"] == 1
    assert native["grid"][1] * native["rows"][0]["rows"] == 4096
    assert terms["independent_blocks"] == native["grid"][0] * native["grid"][1]
    source = native["source"]
    assert " in range(" not in source
    if target == "cutile":
        assert "ct.gather(" not in source and "ct.scatter(" not in source
        assert source.count("ct.load(") == (3 if kernel is combine_slices else 2)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("rows,width,grid", [
    (65535, 4096, [2, 65535, 1]),
    (65536, 4096, [65536, 2, 1]),
    (4096, 2048, [4096, 1, 1]),
])
def test_contiguous_streams_use_the_short_grid_axis_only_when_it_fits(target, rows, width, grid):
    native, _ = lower(target, silu_and_mul, width=width, rows=rows, forced="tiled-1x2048")
    assert native["grid"] == grid


@pytest.mark.parametrize("sm,options,wide", [
    (90, {}, True),
    (90, {"wide_group_workers": False}, False),
    (90, {"max_threads": 256}, False),
    (90, {"forced": "tiled-1x256"}, False),
    (120, {}, False),
])
def test_wider_packed_groups_respect_explicit_limits_and_tile_shape(sm, options, wide):
    native, _ = lower("cutile", silu_and_mul, sm=sm, **options)
    workers = {r["native"].get("num_worker_warps") for r in native["rows"]}
    assert (8 in workers) == wide
    assert workers - {8}


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("sm", [90, 120])
def test_bank_shared_by_the_final_owner_axis_is_counted_once(target, sm):
    native, choice = lower(target, rotary_embedding, sm=sm)
    terms = {k: v["value"] for k, v in choice["terms"].items()}
    assert terms["map_shared_rows"] == 32
    assert terms["map_transfer_bytes"] == 4 * 4096 * 64 * (8 * 32 + 8)
    assert "ct.gather(" not in native["source"] and "ct.scatter(" not in native["source"]


@pytest.mark.parametrize("reason", [dict(alias=True), dict(stride=2), dict(width=14337)])
def test_incomplete_aliasing_or_nonunit_slices_reject_a_requested_full_tile(reason):
    with pytest.raises(I.CompilationError, match="unavailable candidate"):
        lower("cutile", combine_slices, forced="tiled-1x256", **reason)


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("keys", [32, 64])
def test_snapshot_selected_strips_charge_the_full_table_access(target, sm, keys):
    n, cols = 16384, 128
    table, ids, out = (1024, cols), (n,), (n, cols)
    cc, ir = specialize(target, embedding if keys == 64 else embedding_i32, [table, ids, out])
    with cc.derive(profile(target, sm)) as compiler:
        pkg, report = compiler.compile(ir, exit=target, explain=True)
    chosen, = [e["details"] for e in report["events"]
               if e["action"] == "candidate" and e["details"]["selected"]]
    terms = {k: v["value"] for k, v in chosen["terms"].items()}
    assert terms["map_indexed_rows"] == n and terms["map_shared_rows"] == 1
    native = json.loads(pkg)
    assert terms["map_coefficient_bytes"] == n * (keys // 8) * native["grid"][1]
    size = 2 if keys == 64 else 4
    assert terms["map_transfer_bytes"] == 2 * n * cols * size + terms["map_coefficient_bytes"]
    assert terms["map_strip_steps"] == 1 and " in range(" not in native["source"]
    if target == "cutile":
        assert "ct.gather(" in native["source"] and "ct.store(" in native["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_bounded_search_can_trade_index_latency_for_more_parallel_rows(target):
    from intentdsl.runtime.kir.binding.schedules import _structural_order

    cc, src = specialize(target, embedding, [(1024, 128), (16384,), (16384, 128)])
    with cc.derive(profile(target, 90)) as compiler:
        _, report = compiler.compile(src, exit=target, explain=True)
    ranked = report["alternatives"][0]["ranked"]
    by_name = {r["candidate"]: r for r in ranked}
    first, other = [by_name[name] for name in _structural_order(ranked)[:2]]
    assert first == ranked[0]
    assert other["independent_blocks"] > first["independent_blocks"]
    assert first["map_strip_width"] == other["map_strip_width"] == 128
    assert first["map_strip_steps"] == other["map_strip_steps"] == 1


def test_wide_index_guard_is_rechecked_before_narrowing():
    cc, ir = specialize("cutile", embedding, [(1024, 128), (16384,), (16384, 128)])
    cfg = profile("cutile", 90)
    with cc.derive(cfg) as compiler:
        stage = compiler.compile(ir, exit="cutile", through="cutile@callable", text=True)
        code = json.loads(compiler.compile(stage, after="cutile@callable", exit="cutile"))["source"]
        assert "padding_value=0,check_bounds=False" in code
        assert stage.count(b"ct_src.in_bounds") == 1
        assert b"index_bits = 32 : i32" in next(
            line for line in stage.splitlines() if b'"ct_src.tile_address"(%arg0' in line)
        # The first signed comparison handles negative indices. Only the
        # second proves that the selected normalized row is in range.
        for before, after in [(b"cmpi sge", b"cmpi sle"), (b"cmpi slt", b"cmpi sle")]:
            left, right = stage.rsplit(before, 1)
            with pytest.raises(I.CompilationError, match="indexed transfer bounds|narrow"):
                compiler.compile(left + after + right, after="cutile@callable", exit="cutile")
    for options in (dict(index_bits=64), dict(fixed_indexed_views=False)):
        other = profile("cutile", 90)
        other["exits"]["cutile"]["options"].update(options)
        with cc.derive(other) as compiler:
            code = json.loads(compiler.compile(ir, exit="cutile"))["source"]
            assert "check_bounds=False" not in code


def test_cropped_indices_never_alias_their_low_word():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    table = (torch.arange(17 * 128, device="cuda") % 223 + 1).reshape(17, 128).bfloat16()
    ids = torch.tensor([-17, -1, 0, 16, 17, -18, 2**32 + 4, -(2**32) + 1,
                        -(2**63), 2**63 - 1, -2, 2, 2, 0, 14, -11],
                       dtype=torch.int64, device="cuda").repeat(4)
    live = (ids >= -17) & (ids < 17)
    expected = table[torch.where(live, ids, 0)]
    expected[~live] = 0
    cfg = {"exits": {"cutile": {"options": {"fixed_indexed_views": True}}}}
    call = I.jit(embedding, backend="cutile", configuration=cfg,
                 tuning={"fixed": {"structure": "tiled-8x128"}})
    torch.testing.assert_close(call(table, ids), expected, atol=0, rtol=0)


@pytest.mark.parametrize("sm,options,group,wide", [
    (90, {}, 32, True),
    (90, {}, 8, False),
    (90, {"wide_group_workers": False}, 32, False),
    (90, {"max_threads": 256}, 32, False),
    (120, {}, 32, False),
])
def test_publication_can_be_wider_than_the_row_keys(sm, options, group, wide):
    cc, ir = specialize("cutile", embedding, [(1024, 128), (16384,), (16384, 128)])
    cfg = profile("cutile", sm)
    cfg["exits"]["cutile"]["options"].update(options)
    cfg["nodes"] = {"block": {"decisions": {
        "levels/execution/block::ordered-owners": {"candidate": f"tiled-{group}x128"}
    }}}
    with cc.derive(cfg) as compiler:
        native = json.loads(compiler.compile(ir, exit="cutile"))
    workers = {r["native"].get("num_worker_warps") for r in native["rows"]}
    assert (8 in workers) == wide and workers - {8}
    assert "ct.gather(" in native["source"] and "ct.store(" in native["source"]


@pytest.mark.parametrize("target", ["cutile", "triton"])
@pytest.mark.parametrize("invalid", ["table_alias", "keys_alias", "key_tail", "column_tail", "stride"])
def test_indexed_strip_requires_independence_and_complete_intervals(target, invalid):
    n = 4095 if invalid == "key_tail" else 4096
    width = 127 if invalid == "column_tail" else 128
    cc, ir = specialize(target, embedding, [(1024, width), (n,), (n, width)])
    cfg = profile(target)
    args = cc.configuration["exits"][target]["options"]["arguments"]
    if invalid.endswith("_alias"):
        args[-1]["alias_group"] = args[int(invalid == "keys_alias")]["alias_group"]
    if invalid == "stride":
        args[0]["strides"] = [2 * width, 2]
    cfg["exits"][target]["options"]["arguments"] = args
    cfg["nodes"] = {"block": {"decisions": {
        "levels/execution/block::ordered-owners": {"candidate": "tiled-8x128"}
    }}}
    with cc.derive(cfg) as compiler, pytest.raises(I.CompilationError, match="unavailable candidate"):
        compiler.compile(ir, exit=target)


@pytest.mark.parametrize("target", ["cutile", "triton"])
def test_row_select_preserves_repetition_and_negative_keys(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    table = torch.arange(17 * 256, device="cuda").reshape(17, 256).remainder(223).bfloat16()
    ids = torch.tensor([-17, 2, -1, 16, 2, -3, 0, 0], device="cuda").repeat(8)
    out = torch.empty((64, 256), dtype=table.dtype, device=table.device)
    for panel in (64, 256):
        cfg = {"nodes": {"block": {"decisions": {
            "levels/execution/block::ordered-owners": {"candidate": f"tiled-8x{panel}"}
        }}}}
        out.fill_(torch.nan)
        I.jit(embedding, backend=target, configuration=cfg)(table, ids, out)
        torch.testing.assert_close(out, table[ids], atol=0, rtol=0)


@pytest.mark.parametrize("target", ["cutile", "triton"])
def test_three_slices_use_their_own_physical_origin(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    width = 17 * 256
    x = torch.arange(72 * 3 * width, device="cuda").reshape(72, -1).remainder(199).float()
    y = torch.empty((72, width), dtype=torch.float32, device="cuda")
    for rows in (1, 4):
        cfg = {"nodes": {"block": {"decisions": {
            "levels/execution/block::ordered-owners": {"candidate": f"tiled-{rows}x256"}
        }}}}
        y.fill_(torch.nan)
        I.jit(combine_slices, backend=target, configuration=cfg)(x, y)
        a, b, c = x.chunk(3, dim=1)
        torch.testing.assert_close(y, (a - b) * c, rtol=0, atol=0)


@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("columns", [2, 4096])
def test_decoded_integer_packet_does_not_replicate_across_warps(sm, columns):
    from examples import record_product

    cc, ir = specialize("triton", record_product,
                        [(columns, 2, 144), (3, 2, 292), (3, columns)])
    with cc.derive(profile("triton", sm)) as device:
        for owners in (1, 4):
            forced = {"levels/execution/block::ordered-owners": {"candidate": f"owners-{owners}"}}
            with device.derive({"nodes": {"block": {"decisions": forced}}}) as c:
                rows = json.loads(c.compile(ir, exit="triton"))["rows"]
            warps = {row["native"]["num_warps"] for row in rows}
            if owners == 1:
                assert warps == {1}
            else:
                assert max(warps) > 1
