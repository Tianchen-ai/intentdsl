"""Page-table and dense panel widths follow the physical owner budget."""
import json
import math

import intentdsl as I
import pytest
from examples.attention.forward import paged_decode, paged_partials
from examples.attention.online import online_attention_f32
from intentdsl.native import CompilationError


def config(native):
    return {"exits": {"bangc": {"optimizations": {
        "exits/bangc::panel-matrix-unit": native}}}}


def compile_panel(fn, shapes, nram=786432, native=True):
    cfg = config(native)
    args = [dict(shape=dims, alias_group=j,
                 strides=[math.prod(dims[i + 1:]) for i in range(len(dims))])
            for j, dims in enumerate(shapes)]
    cfg["exits"]["bangc"]["options"] = dict(
        calibration="mlu370", clusters=4, cores=4, isa=372,
        wram_bytes=1048576, nram_bytes=nram, sram_bytes=4194304, arguments=[*args, None])
    with I.Compiler(configuration=cfg) as cc:
        ir = cc.compile(I.canonical_ir(fn), exit="bangc", through="dsa@supplied", text=True)
        source = json.loads(cc.compile(ir, exit="bangc", after="dsa@supplied"))["source"]
    return ir.decode(), source


def test_inclusive_mask_requires_the_original_predicate_and_packed_shape():
    shapes = [(8, 128, 32)] * 4
    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                wram_bytes=1048576, nram_bytes=786432, sram_bytes=4194304,
                arguments=[*(dict(shape=s, strides=[4096, 32, 1], alias_group=j)
                              for j, s in enumerate(shapes)), None])
    with I.Compiler(configuration={"exits": {"bangc": {"options": opts}}}) as cc:
        vi = cc.compile(I.canonical_ir(online_attention_f32), exit="bangc",
                        through="dsa@supplied", text=True).decode()
        bi = cc.compile(vi, exit="bangc", after="dsa@supplied",
                        through="bangc@callable", text=True).decode()
        assert '"bangc_src.prefix_select"' in bi
        with cc.derive({"exits": {"bangc": {"optimizations": {
                "exits/bangc::strip-mask": False}}}}) as scalar:
            assert b"select_panel_prefix" not in scalar.compile(
                vi, exit="bangc", after="dsa@supplied")
        strict = vi.replace("arith.cmpi sle,", "arith.cmpi slt,")
        assert strict != vi and b"select_panel_prefix" not in cc.compile(
            strict, exit="bangc", after="dsa@supplied")
        bad = bi.replace("columns = 128 : i64, rows = 64", "columns = 256 : i64, rows = 64")
        assert bad != bi
        with pytest.raises(CompilationError):
            cc.compile(bad, exit="bangc", after="bangc@callable")


@pytest.mark.parametrize("page,nram,heads,span", [
    (16, 786432, 8, 512), (16, 524288, 8, 256), (17, 786432, 8, 64),
    (16, 786432, 1, 128)])
def test_page_span_fits_lifetimes_and_live_page_bounds(page, nram, heads, span):
    table = (89, page, heads, 128)
    shapes = [(2, 32, 128), table, table, (3,), (128,), (2,), (5,), (2, 32, 2),
              (2, 32, 2, 128)]
    ir, _ = compile_panel(paged_partials, shapes, nram)
    assert f"depth = {span} : i64, rows = {32 // heads} : i64" in ir
    assert "dsa.paged_bounds" in ir


@pytest.mark.parametrize("pitch", [1, 2])
def test_stage_contiguous_page_table_slices_only(pitch):
    from compiler_profiles import specialize
    table = (80, 16, 8, 128)
    args = [(1, 32, 128), table, table, (2,), (80,), (1,), (3,),
            (1, 32, 2), (1, 32, 2, 128), None]
    base, source = specialize("bangc", paged_partials, args)
    opts = base.configuration["exits"]["bangc"]["options"]
    opts["arguments"][4]["strides"] = [pitch]
    with base.derive({"exits": {"bangc": {"options": opts}}}) as cc:
        ir = cc.compile(source, exit="bangc", through="dsa@supplied", text=True)
        code = json.loads(cc.compile(ir, exit="bangc", after="dsa@supplied"))["source"]
        loads = [s for s in code.splitlines() if "GDRAM2NRAM" in s]
        assert any("sizeof(int)" in s for s in loads) == (pitch == 1)
        assert any("__memcpy_async(" in s for s in loads) == (pitch == 1)
        assert any("__memcpy(" in s and "sizeof(half)" in s for s in loads)


@pytest.mark.parametrize("keys,depth", [(64, 64), (96, 64), (128, 128)])
def test_transposed_product_keeps_complete_reduction_axis(keys, depth):
    data = [(8, 128, 32), (8, keys, 32), (8, keys, 32), (8, 128, 32)]
    ir, _ = compile_panel(online_attention_f32, data)
    assert f"depth = {depth} : i64, rows = 32 : i64" in ir
    assert ir.count('"dsa.transpose_panel"') >= 2
    # A key strip that spans the whole range survives its peak reduction.
    assert ir.count("depth = 32 : i64, rows = 64") == (1 if keys == depth else 2)


def test_grouped_f32_updates_use_the_existing_transpose_workspace():
    ir, source = compile_panel(online_attention_f32, [(8, 128, 32)] * 4)
    body = source.split("__mlu_global__")[-1]
    # Center the complete score plane, rescale the product, and normalize
    # each row. Keep the column extent distinct from the reduction extent.
    # There is one complete physical strip. No masked-tail arm needs a
    # duplicate transpose or a scalar merge with the initial -Inf.
    assert ir.count('"dsa.transpose_panel"') == 5
    assert body.count("group_max_num(") == 1
    assert body.count("group_sum(") == 1
    assert "fmaxf(" not in body
    assert body.count("__bang_sub(") >= 2
    assert body.count("__bang_mul(") >= 3
    assert "select_panel_prefix<64, 128>" in body
    _, short = compile_panel(online_attention_f32, [(8, 131, 32)] * 4)
    assert "select_panel_prefix<64, 128>" not in short.split("__mlu_global__")[-1]


def test_partial_strip_preserves_peak_merge_and_masked_input():
    query = (8, 128, 32)
    key = (8, 96, 32)
    _, source = compile_panel(online_attention_f32, [query, key, key, query])
    body = source.split("__mlu_global__")[-1]
    assert body.count("group_max_num(") == 2
    assert "fmaxf(" in body


def test_complete_row_quotient_rechecks_reciprocal_and_flush_permissions():
    from compiler_profiles import specialize
    cc, source = specialize("bangc", online_attention_f32, [(8, 128, 32)] * 4 + [None])
    placed = cc.compile(source, exit="bangc", through="dsa@supplied", text=True)

    def lower(text):
        return cc.compile(text, exit="bangc", after="dsa@supplied",
                          through="bangc@callable", text=True)

    ir = lower(placed)
    vector = next(line for line in ir.splitlines() if b'"bangc_src.vec_div_approx"' in line)
    assert b"fastmath<arcp>" in vector and b'"preserve-sign,preserve-sign"' in vector
    bad = ir.replace(vector, vector.replace(b'"preserve-sign,preserve-sign"', b'"ieee"'))
    with pytest.raises(CompilationError, match="denormal"):
        cc.compile(bad, exit="bangc", after="bangc@callable")
    original = next(line for line in placed.splitlines() if b"arith.divf" in line)
    for change in (original.replace(b"fastmath<arcp>", b""),
                   original.replace(b"preserve-sign", b"ieee")):
        assert change != original
        assert b'"bangc_src.vec_div_approx"' not in lower(placed.replace(original, change))


@pytest.mark.parametrize("length,keys,width", [(128, 128, 32), (128, 96, 64), (131, 131, 32)])
def test_grouped_row_updates_preserve_each_scale_and_partial_strip(length, keys, width):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    rng = torch.Generator().manual_seed(170)
    q = torch.randn(8, length, 32, generator=rng)
    k = torch.randn(8, keys, 32, generator=rng)
    v = torch.randn(8, keys, width, generator=rng)
    q[:, ::5] = 0
    scale = 32 ** -.5
    mask = torch.arange(keys)[None, :] > torch.arange(length)[:, None]
    logits = q.double() @ k.double().transpose(1, 2) * scale
    expected = logits.masked_fill(mask, -torch.inf).softmax(-1) @ v.double()
    kernel = I.jit(online_attention_f32, backend="bangc")
    result = kernel.run(q.to("mlu"), k.to("mlu"), v.to("mlu"), scale)
    torch.testing.assert_close(result.cpu(), expected.float(), atol=2e-4, rtol=1e-5)


def test_repeated_projection_requires_identical_scalar_captures():
    args = [dict(shape=[8, 128, 32], strides=[4096, 32, 1], alias_group=j)
            for j in range(4)]
    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                wram_bytes=1048576, nram_bytes=786432, sram_bytes=4194304,
                arguments=[*args, None])
    with I.Compiler(configuration={"exits": {"bangc": {"options": opts}}}) as cc:
        vi = cc.compile(I.canonical_ir(online_attention_f32), exit="bangc",
                        through="dsa@formed", text=True).decode()
        scale = ", %arg4 : f32"
        left, right = vi.rsplit(scale, 1)
        assert scale in left
        changed = left + ", %cst : f32" + right
        for source, products in [(vi, 1), (changed, 2)]:
            ir = cc.compile(source, exit="bangc", after="dsa@formed",
                            through="dsa@supplied", text=True).decode()
            assert ir.count("depth = 32 : i64, rows = 64") == products


@pytest.mark.parametrize("rows,native", [(32, False), (32, True), (128, True)])
def test_narrow_output_does_not_overwrite_the_unconsumed_source(rows, native):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    rng = torch.Generator().manual_seed(23)
    q, k, v = [torch.randn((8, n, 32), generator=rng) for n in (rows, 128, 128)]
    kernel = I.jit(online_attention_f32, backend="bangc", configuration=config(native))
    out = kernel(q.to("mlu"), k.to("mlu"), v.to("mlu"), 0.125).cpu()
    visible = torch.arange(rows)[:, None] >= torch.arange(128)
    weights = (q.double() @ k.double().mT * 0.125).masked_fill(~visible, -torch.inf).softmax(-1)
    torch.testing.assert_close(out, (weights @ v.double()).float(), rtol=2e-4, atol=1e-5)
    k[0, -1, 0] = math.nan
    again = kernel(q.to("mlu"), k.to("mlu"), v.to("mlu"), 0.125).cpu()
    torch.testing.assert_close(again[:, :-1], out[:, :-1], atol=0, rtol=0)
    assert again[0, -1].isnan().all() == (rows == k.size(1))


def test_cache_bounds_apply_to_the_raw_projection_only():
    import re

    size = 1024
    table = (size, 16, 8, 128)
    shapes = [(1, 32, 128), table, table, (2,), (size,), (1,), (3,),
              (1, 32, 2), (1, 32, 2, 128)]
    views = [dict(shape=s, alias_group=i, strides=[math.prod(s[j+1:]) for j in range(len(s))])
             for i, s in enumerate(shapes)]
    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                wram_bytes=1048576, nram_bytes=786432, sram_bytes=4194304,
                arguments=[*views, None])
    with I.Compiler(configuration={"exits": {"bangc": {"options": opts}}}) as cc:
        base = cc.compile(I.canonical_ir(paged_partials), exit="bangc",
                          through="dsa@formed", text=True).decode()
        factors = list(re.finditer(r"arith.mulf %\w+, (%\w+) : f32", base))
        assert len(factors) == 3
        assert factors[1][1] == factors[2][1]
        # The two scores capture different scales, despite identical views.
        last = factors[-1]
        changed = base[:last.start(1)] + "%arg9" + base[last.end(1):]
        for source, retain in ((base, True), (changed, False)):
            ir = cc.compile(source, exit="bangc", after="dsa@formed",
                            through="dsa@supplied", text=True).decode()
            limits = re.findall(r"arith.cmpi sge, %\w+, %c(\d+)_i64 : i64", ir)
            assert bool(limits) == retain
            if retain:
                limit, = map(int, limits)
                assert 0 < limit < size * 16 and limit % 512 == 0
                assert ir.count(f", %c{limit}_i64 : i64") == 3
                assert "dsa.panel_contract" in ir


@pytest.mark.parametrize("count,split", [(80, 39), (400, 73)])
def test_split_gather_repeats_and_nonfinite_excluded_suffix(count, split):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a physical MLU")
    rng = torch.Generator().manual_seed(582)
    q = torch.randn((1, 32, 128), generator=rng).half()
    k, v = [torch.randn((count, 16, 8, 128), generator=rng).half() for _ in range(2)]
    k[-1, -3:] = v[-1, -3:] = math.nan
    kernel = I.jit(paged_decode, backend="bangc")
    length = 16 * count - 3
    for indices in (list(range(count)), [*range(split), 7, 5, 7, *range(split+3, count)]):
        records = [[0, count], indices, [length], [0, split, count]]
        args = [q, k, v, *(torch.tensor(x, dtype=torch.int32) for x in records)]
        out = kernel(*(x.to("mlu") for x in args), 0.125).cpu()
        keys, values = (a[indices].reshape(-1, 8, 128)[:length].repeat_interleave(4, dim=1)
                        .transpose(0, 1).double() for a in (k, v))
        weights = (q[0].double()[:, None, :] @ keys.mT * 0.125).softmax(-1)
        expected = (weights @ values).squeeze(1).unsqueeze(0).half()
        torch.testing.assert_close(out, expected, rtol=.002, atol=.002)
        if count == 80:
            # Gather the same repeated pages using the scalar-table path.
            data = [x.to("mlu") for x in args]
            data[4] = args[4].repeat_interleave(2).to("mlu")[::2]
            scalar = kernel(*data, 0.125).cpu()
            torch.testing.assert_close(out, scalar, rtol=0, atol=0)
