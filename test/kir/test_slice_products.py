"""A pair of sliced free axes may share a packed RHS within a batch owner."""
import json
import os
import shutil

import pytest
import intentdsl as I
from examples.linalg.batches import head_projection
from test_segmented_programs import specialize
from test_prepared_panels import plan


@I.kernel
def grouped_distance_terms(x: I.In[I.f16, ("U", "B", "K")],
                           table: I.In[I.f16, ("B", "V", "K")],
                           out: I.Out[I.f32, ("U", "B", "V")]):
    for group in I.parallel(x.dim(1)):
        out[:, group, :] = I.matmul(x[:, group, :], table[group, :, :],
                                    transpose_rhs=True, acc=I.f32)


def bound(fn, m=128, n=128, k=64):
    shapes = ([(2, m, 3, k), (3, n, k), (2, m, 3, n)] if fn is head_projection
              else [(m, 3, k), (3, n, k), (m, 3, n)])
    return specialize("mojo", fn, shapes)


@pytest.mark.parametrize("fn", [head_projection, grouped_distance_terms])
@pytest.mark.parametrize("reuse", [False, True])
def test_recover_projection_with_both_private_bodies(fn, reuse, has_brgemm):
    cc, src = bound(fn)
    for prepared in (True, False):
        with plan(cc, panel_brgemm=prepared, l2_cache_bytes=2097152,
                  reuse_projection_rhs=reuse) as driver:
            ir = driver.compile(src, exit="mojo", through="cpu@vectorized", text=True)
            assert b"cpu.slice_panel = array<i64: 64, 128, 64>" in ir
            assert f"cpu.projection_reuse = {2 if reuse else 1} ".encode() in ir
            # Reuse changes packing frequency and leaves the product shape fixed.
            assert ir[:ir.index(b"vector.shuffle")].count(b"scf.for") == (3 if reuse else 4)
            assert b"cpu.lane_sum" not in ir and b"vector.shuffle" in ir
            prepared = prepared and has_brgemm
            assert (b"cpu.prepared_panel" in ir) == prepared
            assert (b"cpu.register_panel" in ir) != prepared
            package = json.loads(driver.compile(src, exit="mojo"))
            assert ("intent_brgemm_tile" in package["source"]) == prepared


@pytest.mark.parametrize("case", ["full", "prefix", "ordered", "seed", "missing_grant"])
def test_specialized_wide_member_rechecks_the_full_reduction(case, has_brgemm):
    cc, _ = bound(head_projection, m=512, n=128, k=512)
    src = I.canonical_ir(head_projection, dimensions={
        "Element": "f16", "B": 2, "Q": 512, "H": 3, "I": 512, "O": 128})
    with plan(cc, l2_cache_bytes=2097152) as driver:
        code = driver.compile(src, exit="mojo", through="cpu@buffers", text=True)
        assert b"iter_args" in code and b"cpu.lane_sum" not in code
        if case != "full":
            old, new = {
                "prefix": (b"to %c512 step %c1 iter_args", b"to %c128 step %c1 iter_args"),
                "ordered": (b"fastmath<reassoc,contract>", b"fastmath<contract>"),
                "seed": (b"0.000000e+00 : f32", b"1.000000e+00 : f32"),
                "missing_grant": (b"fastmath<reassoc,contract>", b"fastmath<reassoc>"),
            }[case]
            assert old in code
            code = code.replace(old, new)
        ir = driver.compile(code, after="cpu@buffers", exit="mojo",
                            through="cpu@vectorized", text=True)
        assert (b"cpu.slice_panel" in ir) == (case == "full")
        assert (b"cpu.prepared_panel" in ir) == (case == "full" and has_brgemm)
        if case == "full" and not has_brgemm:
            assert b"cpu.register_panel" in ir


@pytest.mark.parametrize("condition", ["rows", "cols", "depth", "budget", "disable",
                                       "rounding", "reassociation", "repeat"])
def test_slice_projection_needs_whole_packets_isolated_storage_and_arithmetic_grants(condition):
    cc, src = bound(head_projection, 127 if condition == "rows" else 128,
                    133 if condition == "cols" else 128, 61 if condition == "depth" else 64)
    opts = dict(l2_cache_bytes=2048 if condition == "budget" else 2097152,
                pack_projections=condition != "disable")
    with plan(cc, **opts) as driver:
        common = driver.compile(src, exit="mojo", through="cpu@buffers", text=True)
        if condition in ("rounding", "reassociation", "repeat"):
            old, new = {
                "rounding": (b'kir.fp_contract = "on"', b'kir.fp_contract = "off"'),
                "reassociation": (b'#arith.fastmath<reassoc>', b'#arith.fastmath<none>'),
                "repeat": (b'"cpu.slice_read"(%arg1, %arg4, %arg6)',
                           b'"cpu.slice_read"(%arg1, %arg4, %arg5)'),
            }[condition]
            assert common.count(old) == 1
            common = common.replace(old, new)
        result = driver.compile(common, after="cpu@buffers", exit="mojo",
                                through="cpu@vectorized", text=True)
        assert b"cpu.slice_panel" not in result and b"cpu.lane_sum" in result


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("fn,k", [(head_projection, 64), (head_projection, 512),
                                  (grouped_distance_terms, 64)])
@pytest.mark.parametrize("prepared", [False, True])
def test_packed_axes_preserve_batch_order_rounding_and_special_values(fn, k, prepared):
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(712)
    x = torch.randint(-3, 4, (2, 128, 3, k), generator=gen).half() / 8
    w = torch.randint(-3, 4, (3, 128, k), generator=gen).half() / 8
    x[0, 27, 2, 39] = torch.nan
    ref = torch.einsum("bqhi,hoi->bqho", x.float(), w.float())
    if fn is grouped_distance_terms:
        x, ref = x[0], ref[0]
    else:
        ref = ref.half()
    for reuse in (False, True):
        cfg = {"exits": {"mojo": {"options": {
            "panel_brgemm": prepared, "l2_cache_bytes": 2097152, "reuse_projection_rhs": reuse,
        }}}}
        y = I.jit(fn, backend="mojo", configuration=cfg)(x, w)
        torch.testing.assert_close(y, ref, equal_nan=True, rtol=0, atol=0)
