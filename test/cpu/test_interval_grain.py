"""Group variable intervals by destination rows when several teams of rows remain."""
import json
import os
import shutil

import pytest
import intentdsl as I
from compiler_profiles import specialize
from examples.recurrences.ops import packed_convolution


@I.kernel
def copy_interval(bounds: I.In[I.i64, ("P", 2)], x: I.In[I.f32, ("T", "C")],
                  y: I.Out[I.f32, ("T", "C")]):
    for p in I.parallel(bounds.dim(0)):
        start = I.cast(bounds[p, 0], I.index)
        end = I.cast(bounds[p, 1], I.index)
        for c in I.parallel(x.dim(1)):
            for r in I.parallel(start, end):
                I.scatter_unique(y, (r, c), x[r, c] + 1., valid=True)


@I.kernel
def copy_columns(bounds: I.In[I.i64, ("C", 2)], x: I.In[I.f32, ("T", "C")],
                 y: I.Out[I.f32, ("T", "C")]):
    for r in I.parallel(x.dim(0)):
        for c in I.parallel(x.dim(1)):
            end = I.minimum(r + 1, I.cast(bounds[c, 1], I.index))
            for j in I.parallel(r, end):
                I.scatter_unique(y, (j, c), x[r, c], valid=True)


def inspect(fn, *, parts=80, columns=4096, page=4096, workers=8, stride=1, force=None):
    x = (5120, columns)
    shapes = ([(columns if fn is copy_columns else parts, 2), x, x]
              if fn is not packed_convolution else [x, (5,), (parts, 2), (columns, 4), (columns,), x])
    cc, src = specialize("mojo", fn, shapes)
    args = cc.configuration["exits"]["mojo"]["options"]["arguments"]
    args[-1]["strides"] = [columns * stride, stride]
    opts = dict(arguments=args, workers=workers, calibration="x86", vector_bits=512,
                vector_registers=32, l1_cache_bytes=49152, page_bytes=page)
    config = {"exits": {"mojo": {"options": opts}}}
    if force:
        config["nodes"] = {"cpu": {"decisions": {
            "levels/execution/cpu::ordered-owners": {"candidate": f"grain-{force}"}}}}
    with cc.derive(config) as d:
        ir, report = d.compile(src, exit="mojo", through="cpu@vectorized", text=True, explain=True)
        host = json.loads(d.compile(src, exit="mojo"))["host"]
    records = {e["details"]["candidate"]: e["details"]["terms"] for e in report["events"]
               if e["action"] == "candidate"}
    return ir, host, records


@pytest.mark.parametrize("fn", [copy_interval, packed_convolution])
def test_complete_rows_keep_the_same_dynamic_interval_order(fn):
    ir, host, costs = inspect(fn)
    assert b"cpu.worker_grain = 4096 " in ir and b"cpu.cyclic_workers = true" in ir
    assert "schedule(dynamic, 1)" in host and "ch<80LL" in host
    assert costs["grain-4096"]["native_tasks"]["value"] == 80
    assert costs["grain-4096"]["worker_waves"]["value"] == 10
    assert costs["grain-4096"]["page_bytes"]["value"] == 4096
    assert costs["grain-4096"]["row_owner_groups"]["value"] == 1
    assert costs["grain-256"]["row_owner_groups"]["value"] == 16
    assert costs["shared-4096x16"]["native_tasks"]["value"] == 80
    assert costs["shared-4096x16"]["row_owner_groups"]["value"] == 1
    assert b"cpu.owner_batch = 16 " in ir
    ir, host, _ = inspect(fn, force=256)
    assert b"cpu.worker_grain = 256 " in ir and "ch<1280LL" in host


@pytest.mark.parametrize("options", [
    dict(workers=1), dict(parts=8), dict(page=65536), dict(page=0),
    dict(columns=512), dict(columns=4095), dict(stride=2),
])
def test_grouping_needs_dense_page_sized_output_and_independent_intervals(options):
    _, _, costs = inspect(packed_convolution, **options)
    assert f"grain-{options.get('columns', 4096)}" not in costs


def test_column_varying_interval_cannot_use_a_complete_row_candidate():
    _, _, costs = inspect(copy_columns)
    assert "grain-4096" not in costs


def test_page_extent_changes_with_the_destination_element_type():
    _, _, narrow = inspect(packed_convolution, columns=1024)
    ir, _, wide = inspect(copy_interval, columns=1024)
    assert "grain-1024" not in narrow
    assert wide["grain-1024"]["row_owner_groups"]["value"] == 1
    assert b"cpu.worker_grain = 1024 " in ir


def test_wider_grain_must_still_match_the_interval_on_replay():
    x = (5120, 4096)
    cc, src = specialize("mojo", packed_convolution,
                         [x, (5,), (80, 2), (4096, 4), (4096,), x])
    opts = dict(workers=8, calibration="x86", vector_bits=512, vector_registers=32,
                page_bytes=4096, l1_cache_bytes=49152)
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as d:
        ir = d.compile(src, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.grain = 4096 " in ir
        assert d.compile(ir, exit="mojo", after="cpu@formed")
        for width in (512, 2048, 8192):
            changed = ir.replace(b"cpu.grain = 4096 ", f"cpu.grain = {width} ".encode())
            with pytest.raises(I.CompilationError, match="task grain"):
                d.compile(changed, exit="mojo", after="cpu@formed")


def test_native_irregular_intervals_empty_and_short():
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    torch = pytest.importorskip("torch")
    lengths = torch.tensor([0, 1, 3, 0, 7, 2, 5, 1] * 8, dtype=torch.int64)
    ends = lengths.cumsum(0)
    bounds = torch.stack((ends - lengths, ends), 1).contiguous()
    x = torch.randn(int(ends[-1]), 2048)
    kernel = I.jit(copy_interval, backend="mojo")
    torch.testing.assert_close(kernel(bounds, x), x + 1., atol=0, rtol=0)
