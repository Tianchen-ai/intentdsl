"""The author can state global uniqueness without licensing unrelated reads."""
import json

import pytest

import intentdsl as I
from examples.indexing.relations import scaled_index_add_unique
from examples.recurrences.ops import packed_convolution
from test_segmented_programs import specialize


@I.kernel
def indirect_scale(
    dst: I.InOut[I.f32, ("N", "D")],
    ids: I.In[I.i32, ("M",)],
    factors: I.In[I.f32, ("M",)],
):
    for i in I.parallel(ids.dim(0)):
        for c in I.parallel(dst.dim(1)):
            row = I.cast(ids[i], I.index)
            x = I.gather(dst, (row, c), True, I.f32(0))
            I.scatter_unique(dst, (row, c), x * factors[i], valid=True)


@I.kernel
def colliding_rows(
    dst: I.InOut[I.f32, ("N", "D")],
    ids: I.In[I.i32, ("M",)],
    values: I.In[I.f32, ("M",)],
):
    for i in I.ordered(ids.dim(0)):
        row = I.cast(ids[i], I.index)
        dst[row, :] = dst[row, :] + values[i]


@pytest.mark.parametrize("target", ["mojo", "rvv", "triton", "cutile", "bangc"])
@pytest.mark.parametrize("fn,shapes", [
    (indirect_scale, [(138, 47), (103,), (103,)]),
    (scaled_index_add_unique, [(65536, 1, 4096), (32768,), (32768, 1, 4096), (4096,), None]),
    (packed_convolution, [(5120, 4096), (5,), (80, 2), (4096, 4), (4096,), (5120, 4096)]),
])
def test_projection_has_independent_owners(target, fn, shapes):
    cc, ir = specialize(target, fn, shapes)
    assert b'"kir.scatter_unique"' in ir
    package = json.loads(cc.compile(ir, exit=target))
    if target in ("triton", "cutile"):
        assert package["grid"][0] > (2 if fn is packed_convolution else 1)
        if fn is scaled_index_add_unique:
            assert "range(0,32768" not in package["source"].replace(" ", "")


@pytest.mark.parametrize("target", ["mojo", "triton", "cutile"])
@pytest.mark.parametrize("problem", ["masked", "different", "lost_proof", "extra_read"])
def test_checkpoint_rechecks_inout_coordinates(target, problem):
    cc, ir = specialize(target, indirect_scale, [(137, 64), (90,), (90,)])
    model = "cpu" if target == "mojo" else "block"
    formed = cc.compile(ir, exit=target, through=model+"@formed", text=True).decode()
    line = next(x for x in formed.splitlines() if "memref.load %arg0[" in x)
    if problem == "masked":
        # CPU grouping may have inlined the true guard, leaving its constant
        # unused. Mutate the predicate that actually dominates publication.
        store = next(x for x in formed.splitlines() if "memref.store" in x and "%arg0[" in x)
        if "scf.if" in formed:
            guard = next(x for x in formed.splitlines() if "scf.if" in x)
            assert formed.index(line) < formed.index(guard) < formed.index(store)
            checked = formed.replace(guard, "      %publish = arith.constant true\n"
                                     "      scf.if %publish {")
        else:
            checked = formed.replace(store, "      %publish = arith.constant true\n"
                                     "      scf.if %publish {\n" + store + "\n      }")
        cc.compile(checked.encode(), exit=target, after=model+"@formed")
        invalid = checked.replace("%publish = arith.constant true", "%publish = arith.constant false")
    elif problem == "different":
        last = line.split("memref.load %arg0[")[1].split("]")[0].split(", ")[-1]
        invalid = formed.replace(line, line.replace(last + "]", "%arg3]"))
    elif problem == "lost_proof":
        invalid = formed.replace(" {kir.disjoint_write}", "")
    else:
        another = "      %extra = " + line.split(" = ", 1)[1]
        invalid = formed.replace(line, line + "\n" + another)
    assert invalid != formed
    with pytest.raises(I.CompilationError, match="InOut read crosses output owner|inconsistent output ownership"):
        cc.compile(invalid.encode(), exit=target, after=model+"@formed")


@pytest.mark.parametrize("target", ["mojo", "triton", "cutile"])
@pytest.mark.parametrize("problem", ["alias", "overlap"])
def test_identity_requires_exclusive_physical_elements(target, problem):
    cc, ir = specialize(target, indirect_scale, [(137, 64), (90,), (90,)])
    args = cc.configuration["exits"][target]["options"]["arguments"]
    if problem == "alias":
        args[2]["alias_group"] = args[0]["alias_group"]
    else:
        args[0]["strides"] = [2, 1]
    with cc.derive({"exits": {target: {"options": {"arguments": args}}}}) as c:
        with pytest.raises(I.CompilationError, match="unique update requires|overlap|alias"):
            c.compile(ir, exit=target)


@pytest.mark.parametrize("target", ["mojo", "triton", "cutile"])
def test_repeated_keys_retain_order(target):
    cc, ir = specialize(target, colliding_rows, [(137, 64), (90,), (90,)])
    model = "cpu" if target == "mojo" else "block"
    formed = cc.compile(ir, exit=target, through=model+"@formed", text=True)
    assert b"kir.disjoint_write" not in formed and b"scf.for" in formed
    cc.compile(ir, exit=target)


@pytest.mark.parametrize("target", ["mojo", "triton", "cutile"])
def test_updated_rows_and_untouched_neighbors(target):
    import os
    import shutil
    torch = pytest.importorskip("torch")
    if target == "mojo":
        if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
            pytest.skip("requires Mojo")
        device = "cpu"
    else:
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        from rvv_support import require_backend
        require_backend(target)
        device = "cuda"
    rows = torch.tensor([13, 9, 0, 5, 1], dtype=torch.int32, device=device)
    coeff = torch.tensor([.5, -1., 0., 2., -.5], device=device)
    dst = torch.arange(14*47, device=device, dtype=torch.float32).reshape(14, 47)
    expected = dst.clone()
    expected[rows] = expected[rows] * coeff[:, None]
    I.jit(indirect_scale, backend=target)(dst, rows, coeff)
    torch.testing.assert_close(dst, expected, atol=0, rtol=0)
    rows[2] = rows[0]
    for i in range(len(rows)):
        expected[rows[i]] += coeff[i]
    I.jit(colliding_rows, backend=target)(dst, rows, coeff)
    torch.testing.assert_close(dst, expected, atol=0, rtol=0)
