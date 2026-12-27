"""Owner-local packing keeps consecutive counters and the original carry order."""
import json
import os
import shutil

import pytest
import intentdsl as I
from compiler_profiles import specialize
from examples.indexing.search import kmeans_assign
from examples.reductions.ops import dropout_norm_forward


@I.kernel
def closest_total(x: I.In[I.f32, ("M", "D")], y: I.In[I.f32, ("N", "D")],
                  cost: I.Out[I.f32, ("M",)]):
    for i in I.parallel(x.dim(0)):
        best = I.f32(I.inf)
        for j in I.ordered(y.dim(0)):
            value = I.sum(I.abs(x[i, :] - y[j, :]), axis=0)
            if value < best:
                best = value
        cost[i] = best


@I.kernel
def alternating_sum(x: I.In[I.f32, ("M", "D")], y: I.In[I.f32, ("N", "D")],
                    out: I.Out[I.f32, ("M",)]):
    for i in I.parallel(x.dim(0)):
        carry = I.f32(0)
        for j in I.ordered(y.dim(0)):
            carry = I.sum(I.abs(x[i, :] + y[j, :]), axis=0) - carry
        out[i] = carry


def render(fn, shapes, *, dimensions=None, bits=512, workers=8):
    cc, ir = specialize("mojo", fn, shapes)
    if dimensions:
        ir = I.canonical_ir(fn, dimensions=dimensions)
    opts = dict(vector_bits=bits, vector_registers=32 if bits == 512 else 16, calibration="x86",
                workers=workers, l1_cache_bytes=49152, l2_cache_bytes=2097152)
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as compiler:
        return json.loads(compiler.compile_runtime(ir, exit="mojo")[0])["source"]


@pytest.mark.parametrize("width", [67, 1024, 4096])
@pytest.mark.parametrize("bits", [256, 512])
def test_zip_has_one_private_buffer_and_no_scalar_copy(width, bits):
    x = (256, width)
    src = render(dropout_norm_forward, [x, x, (width,), x, x] + [None] * 6,
                 dimensions={"Element": "bf16", "M": x[0], "N": width}, bits=bits)
    assert src.count(".interleave(") == 3
    assert src.count("= unsafe_stack_allocation[") == 1


@pytest.mark.parametrize("features,loops", [(32, 5), (64, 5), (128, 3)])
def test_packet_budget_does_not_unroll_the_search(features, loops):
    n = 65536
    src = render(kmeans_assign, [(n, features), (64, features), (n,), (n,)])
    assert src.count(" in range(") == loops
    assert src.count("unsafe_stack_allocation[") == (features <= 64)
    assert ".shuffle[" in src and ".select(" in src
    assert ".reduce_add()" not in src


def search_compiler(bits=512, registers=32, pack=True, l1=49152):
    cc, ir = specialize("mojo", kmeans_assign, [(65536, 64), (64, 64), (65536,), (65536,)])
    return cc.derive({"exits": {"mojo": {"options": dict(
        vector_bits=bits, vector_registers=registers, calibration="x86", workers=8,
        block_packed_columns=pack, l1_cache_bytes=l1, l2_cache_bytes=2097152)}}}), ir


def test_hoisted_inputs_use_the_physical_register_file():
    cc, ir = search_compiler(pack=False)
    with cc:
        _, report = cc.compile(ir, exit="mojo", through="cpu@tasked", explain=True)
    options = {event["details"]["candidate"]: event["details"] for event in report["events"]
               if event["action"] == "candidate" and event["family"].endswith("::ordered-owners")}
    assert options["shared-256x8"]["selected"]
    assert options["shared-256x8"]["terms"]["stationary_reload_bytes"]["value"] == 0
    wide = options["shared-256x16"]["terms"]
    assert wide["stationary_input_packets"]["value"] == 64
    assert wide["stationary_reload_bytes"]["value"] == 32 * 64 * 64 * 65536 // 16


@pytest.mark.parametrize("registers,l1,packed", [(32, 49152, True), (16, 49152, False),
                                                (32, 16384, False), (32, 0, False)])
def test_sweep_storage_is_bounded_by_live_packets_and_private_bytes(registers, l1, packed):
    cc, ir = search_compiler(registers=registers, l1=l1)
    with cc:
        artifact, report = cc.compile(ir, exit="mojo", explain=True)
    code = json.loads(artifact)["source"]
    selected, = [e["details"] for e in report["events"]
                 if e["action"] == "candidate" and e["family"].endswith("::ordered-owners")
                 and e["details"]["selected"]]
    terms = selected["terms"]
    assert ("stationary_panel_bytes" in terms) == packed
    assert ("unsafe_stack_allocation[" in code) == packed
    if packed:
        assert terms["stationary_groups"]["value"] == 4
        assert terms["stationary_panel_bytes"]["value"] == 4 * 16 * 64 * 4
        assert "unsafe_stack_allocation[4096," in code


@pytest.mark.parametrize("missing", [b"kir.permutable_reduction", b"kir.reassociate"])
def test_independent_horizontal_trees_require_both_permissions(missing):
    cc, ir = search_compiler()
    with cc:
        stage = cc.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
        assert stage.count(missing) == 1
        restricted = stage.replace(b", " + missing, b"")
        assert restricted != stage
        def source(body):
            return json.loads(cc.compile(body, after="cpu@vectorized", exit="mojo"))["source"]
        assert ".shuffle[" in source(stage)
        assert ".reduce_add()" in source(restricted)
        assert ".shuffle[" not in source(restricted)
        assert "unsafe_stack_allocation[" not in source(restricted)


@pytest.mark.parametrize("bits", [256, 512])
def test_other_pointwise_reduction_uses_owner_tree(bits):
    src = render(closest_total, [(512, 32), (32, 32), (512,)], bits=bits)
    assert ".shuffle[" in src and ".reduce_add()" not in src


def runtime():
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    return pytest.importorskip("torch")


def test_unaligned_first_counter_and_partial_last_packet():
    torch = runtime()
    from test_structured_ops_e2e import philox_reference

    m, n = 12, 67
    seed = (1 << 59) + 31
    x = torch.ones(m, n, dtype=torch.bfloat16)
    z = torch.zeros_like(x)
    _, kept = I.jit(dropout_norm_forward, backend="mojo").run(
        x, z, x[0], seed, .5, 1., 1. / n, 1.e-5, 0.)
    ref = torch.tensor([philox_reference(seed, i) < 2**31 for i in range(m * n)])
    torch.testing.assert_close(kept, ref.view(m, n).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("copies", [1, 8])
def test_equal_minima_keep_first_candidate_and_ignore_nan(copies):
    torch = runtime()
    points = (torch.arange(256).remainder(3).half()[:, None] * torch.ones(256, 64).half())
    centers = torch.tensor([float("nan"), 1., -1., 3., 1., -1., 1., 3.]).half()[:, None]
    centers = centers.repeat(copies, 1).expand(-1, 64).contiguous()
    ids, dist = I.jit(kmeans_assign, backend="mojo").run(points, centers)
    assert bool(torch.all(ids == 1))
    torch.testing.assert_close(dist, (points.float() - 1.).square().sum(1), rtol=0, atol=0)


@pytest.mark.parametrize("owners,features", [(257, 32), (257, 64), (257, 67), (257, 128),
                                              (512, 32), (512, 64)])
def test_grouped_reductions_do_not_mix_owner_lanes_or_change_ties(owners, features):
    torch = runtime()
    gen = torch.Generator().manual_seed(817)
    points = torch.randint(-3, 4, (owners, features), generator=gen).float()
    centers = torch.randint(-3, 4, (32, features), generator=gen).float()
    centers[0] = -2
    centers[5] = centers[0]
    points[::5] = centers[5]
    delta = points[:, None, :] - centers[None, :, :]
    ids, dist = I.jit(kmeans_assign, backend="mojo").run(points.half(), centers.half())
    minimum, first = delta.square().sum(2).min(1)
    torch.testing.assert_close(dist, minimum, atol=0, rtol=0)
    assert torch.equal(ids, first.int())
    cost = I.jit(closest_total, backend="mojo")(points, centers)
    torch.testing.assert_close(cost, delta.abs().sum(2).amin(1), atol=0, rtol=0)


def test_pointwise_fold_never_reorders_noncommutative_steps():
    torch = runtime()
    x = torch.arange(512 * 64).view(512, 64).remainder(7).float()
    y = torch.arange(63 * 64).view(63, 64).remainder(13).float()
    source = render(alternating_sum, [tuple(x.shape), tuple(y.shape), (512,)])
    assert "unsafe_stack_allocation[" in source
    ref = torch.zeros(len(x))
    for row in y:
        ref = (x + row).abs().sum(1) - ref
    assert not torch.equal(ref, (x[:, None] + y).abs().sum((1, 2)))
    got = I.jit(alternating_sum, backend="mojo")(x, y)
    torch.testing.assert_close(got, ref, atol=0, rtol=0)
