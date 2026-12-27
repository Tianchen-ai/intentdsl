"""Native BF16 reduction pairs require a proven complete, permutable dot."""
import json
import os
import shutil

import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples.linalg.ops import batched_gemm
from examples.linalg.storage import dequant_bf16_fp4_matmul


@I.kernel
def combined_projection(x: I.In[I.bf16, ("M", "K")],
                        a: I.In[I.bf16, ("N", "K")],
                        b: I.In[I.bf16, ("N", "G")],
                        output: I.Out[I.bf16, ("M", "N")]):
    I.require(4 * b.dim(1) == x.dim(1))
    row = I.indices(I.domain(0, a.dim(0)))[:, None]
    k = I.indices(I.domain(0, a.dim(1)))[None, :]
    bias = I.gather(b, (row, k // 4), True, I.cast(0., I.bf16))
    w = I.cast(I.cast(a[:, :], I.f32) + I.cast(bias, I.f32), I.bf16)
    output[:, :] = I.cast(I.matmul(x[:, :], w, transpose_rhs=True, acc=I.f32), I.bf16)


def plan(fn, depth=512, **overrides):
    m, n = 128, 64
    weights = [(n, depth), (n, depth // 4)] if fn is combined_projection else [(n, depth // 2)]
    cc, ir = specialize("mojo", fn, [(m, depth), *weights, (m, n)])
    opts = dict(workers=4, vector_bits=512, vector_registers=32, calibration="x86",
                l1_cache_bytes=49152, l2_cache_bytes=2097152, avx512_bf16=True,
                bf16_reduction_pairs=True)
    opts.update(overrides)
    return cc.derive({"exits": {"mojo": {"options": opts}}}), ir


@pytest.mark.parametrize("m,k,n", [(3, 5, 4), (16, 32, 16), (64, 128, 64)])
def test_pair_dot_ranking_precedes_register_materialization(m, k, n):
    cc, ir = specialize("mojo", batched_gemm, [(2, m, k), (2, k, n), (2, m, n)])
    opts = dict(workers=4, calibration="x86", vector_bits=512, vector_registers=32,
                l1_cache_bytes=49152, l2_cache_bytes=2097152, avx512_bf16=True,
                onednn_runtime=False)
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as c:
        tasked = c.compile(ir, exit="mojo", through="cpu@tasked", text=True)
        assert c.compile(tasked, after="cpu@tasked", exit="mojo")


@pytest.mark.parametrize("fn", [combined_projection, dequant_bf16_fp4_matmul])
def test_adjacent_pairs_share_the_same_load_and_replay(fn):
    cc, ir = plan(fn)
    with cc:
        formed = cc.compile(ir, exit="mojo", through="cpu@formed", text=True)
        assert b"cpu.packed_column" in formed
        tiled = cc.compile(formed, after="cpu@formed", through="cpu@vectorized",
                           exit="mojo", text=True)
        assert b"vector<16x2xbf16>" in tiled and b"avx512-bf16-dot" in tiled
        body = cc.compile(tiled, after="cpu@vectorized", through="mojo@realized",
                          exit="mojo", text=True)
        assert b"mojo_row.bf16_dot" in body
        src = json.loads(cc.compile(body, after="mojo@realized", exit="mojo"))["source"]
        assert "dpbf16ps.512" in src


@pytest.mark.parametrize("mode", [
    {"depth": 496}, {"avx512_bf16": False}, {"bf16_reduction_pairs": False},
    {"denormal_fp_math": "ieee"}, {"float32_matmul_precision": "highest"},
    {"fpmath_mode": "strict"},
])
def test_unproven_pairs_keep_widened_arithmetic(mode):
    cc, ir = plan(combined_projection, **mode)
    with cc:
        assert "dpbf16ps" not in json.loads(cc.compile(ir, exit="mojo"))["source"]


@pytest.mark.parametrize("before,after", [
    (b"kir.contract_fold", b"kir.sequential_state"),
    (b"fastmath<reassoc,contract>", b"fastmath<reassoc>"),
    (b"fastmath<reassoc,contract>", b"fastmath<contract>"),
    (b'kir.fp_contract = "on"', b'kir.fp_contract = "off"'),
    (b'kir.bf16_dot = "native"', b'kir.bf16_dot = "fp32-product"'),
])
def test_replay_rechecks_source_permissions(before, after):
    cc, ir = plan(combined_projection)
    with cc:
        formed = cc.compile(ir, exit="mojo", through="cpu@tasked", text=True)
        assert before in formed
        vector = cc.compile(formed.replace(before, after), after="cpu@tasked",
                            exit="mojo", through="cpu@vectorized", text=True)
        assert b"avx512-bf16-dot" not in vector


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("native", [True, False])
def test_matching_pairs_do_not_broadcast_or_swap_neighbors(native):
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(608)
    def sample(shape):
        return torch.randint(-4, 5, shape, generator=g).bfloat16()
    x, a, b = sample((35, 512)), sample((32, 512)), sample((32, 128))
    weights = a.float() + b.float().repeat_interleave(4, 1)
    want = (x.double() @ weights.double().T).bfloat16()
    cfg = {"exits": {"mojo": {"options": {"bf16_reduction_pairs": native}}}}
    fn = I.jit(combined_projection, backend="mojo", configuration=cfg)
    torch.testing.assert_close(fn(x, a, b), want, rtol=0, atol=0)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_dot_subnormals_obey_requested_product_semantics():
    torch = pytest.importorskip("torch")
    x = torch.zeros((32, 512), dtype=torch.bfloat16)
    x.view(torch.int16)[:, 0] = 0x0040
    a = torch.zeros_like(x)
    a[:, 0] = 2. ** 126
    b = torch.zeros((32, 128), dtype=x.dtype)
    config = {"exits": {"mojo": {"options": {"bf16_reduction_pairs": True}}}}
    fn = I.jit(combined_projection, backend="mojo", configuration=config)
    values, _, device = fn.binding.bind((x, a, b), None)
    caps = fn.target.options(fn.target.profile(device, values))
    if not caps.get("avx512_bf16"):
        pytest.skip("requires native AVX-512 BF16")
    torch.testing.assert_close(fn(x, a, b), torch.zeros((32, 32), dtype=x.dtype), rtol=0, atol=0)
    for opts in (dict(denormal_fp_math="ieee"), dict(float32_matmul_precision="highest")):
        got = I.jit(combined_projection, backend="mojo", configuration=config, **opts)(x, a, b)
        torch.testing.assert_close(got, torch.full_like(got, .5), rtol=0, atol=0)


def grouped_config(l2=65536, **opts):
    return {
        "nodes": {"cpu": {"decisions": {
            "levels/execution/cpu::ordered-owners": {"candidate": "shared-256x4"}}}},
        "exits": {"mojo": {"options": dict(l2_cache_bytes=l2, l1_cache_bytes=49152, **opts)}},
    }


@pytest.mark.parametrize("pairs", [True, False])
@pytest.mark.parametrize("columns,l2,block,slots", [
    (256, 65536, True, 4), (256, 65536, False, 1), (68, 65536, True, 1),
    (256, 4096, True, 1), (256, 2097152, True, 1),
])
def test_column_cache_respects_capacity_and_task_coverage(columns, l2, block, slots, pairs):
    cc, ir = specialize("mojo", dequant_bf16_fp4_matmul,
                        [(128, 512), (columns, 256), (128, columns)])
    cfg = grouped_config(l2=l2, workers=4, avx512_bf16=True, calibration="x86",
                         vector_bits=512, vector_registers=32,
                         block_packed_columns=block, bf16_reduction_pairs=pairs)
    with cc.derive(cfg) as c:
        src = json.loads(c.compile(ir, exit="mojo"))["source"]
    assert src.count(f"unsafe_stack_allocation[{512 * slots},") == 4
    assert src.count("dpbf16ps.512") == (4 if pairs else 0)
    assert src.count("fma(") == (0 if pairs else 4)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("pairs", [False, True])
def test_cached_columns_advance_inside_each_worker(pairs):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(108)
    def sample(shape):
        return torch.randint(-3, 4, shape, generator=rng).bfloat16()
    x = sample((128, 512))
    a, b = sample((512, 512)), sample((512, 128))
    golden = (x.double() @ (a.double() + b.double().repeat_interleave(4, 1)).T).bfloat16()
    cfg = grouped_config(bf16_reduction_pairs=pairs)
    result = I.jit(combined_projection, backend="mojo", configuration=cfg)(x, a, b)
    torch.testing.assert_close(result, golden, atol=0., rtol=0.)
