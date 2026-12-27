"""Complete decoded columns may use the same local product as a transposed fold."""

import json
import os
import shutil

import intentdsl as I
import pytest

from compiler_profiles import specialize
from examples.linalg.storage import dequant_bf16_fp4_matmul
from test_reduction_pairs import combined_projection


def config():
    return {"nodes": {"cpu": {"decisions": {
        "levels/execution/cpu::ordered-owners": {"candidate": "shared-256x4"}
    }}}, "exits": {"mojo": {"options": {}}}}


def plan(fn, *, rows=128, cols=1024, depth=512, **kwargs):
    right = [(cols, depth // 2)] if fn is dequant_bf16_fp4_matmul else [
        (cols, depth), (cols, depth // 4)]
    cc, ir = specialize("mojo", fn, [(rows, depth), *right, (rows, cols)])
    cfg = config()
    opts = cfg["exits"]["mojo"]["options"]
    opts.update(workers=4, vector_bits=512, vector_registers=32, calibration="x86",
                l1_cache_bytes=49152, l2_cache_bytes=2097152, avx512_bf16=True,
                amx_bf16=True, onednn_runtime=True)
    opts.update(kwargs)
    return cc.derive(cfg), ir


@pytest.mark.parametrize("kernel", [dequant_bf16_fp4_matmul, combined_projection])
def test_two_decoders_use_the_same_local_product(kernel, has_brgemm):
    cc, ir = plan(kernel)
    with cc:
        stage = cc.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
        assert (b"cpu.decoded_panel" in stage) == has_brgemm
        assert (b"exits/mojo::bf16-fold-gemm" in stage) == has_brgemm
        source = json.loads(cc.compile(stage, exit="mojo", after="cpu@vectorized"))["source"]
        assert source.count('external_call["intent_fold_brgemm"') == int(has_brgemm)


@pytest.mark.parametrize("options", [
    {"amx_bf16": False}, {"onednn_runtime": False}, {"rows": 127},
    {"depth": 508}, {"l2_cache_bytes": 8192}, {"decoded_panels": False},
    {"bf16_reduction_pairs": False}, {"bf16_reduction_pairs": True},
    {"block_packed_columns": False}, {"block_packed_columns": True},
])
def test_panel_requires_machine_capacity_and_complete_rows(options):
    cc, ir = plan(combined_projection, **options)
    with cc:
        stage = cc.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.decoded_panel" not in stage


@pytest.mark.parametrize("before,after", [
    (b'kir.bf16_dot = "native"', b'kir.bf16_dot = "source"'),
    (b'kir.fp_contract = "on"', b'kir.fp_contract = "off"'),
    (b"fastmath<reassoc,contract>", b"fastmath<contract>"),
    (b"kir.contract_fold", b"unproven_fold"),
    (b"0.000000e+00 : f32", b"1.000000e+00 : f32"),
])
def test_non_permutable_or_seeded_dot_stays_on_the_original_route(before, after):
    cc, ir = plan(combined_projection)
    with cc:
        base = cc.compile(ir, exit="mojo", through="cpu@buffers", text=True)
        changed = base.replace(before, after)
        assert changed != base
        try:
            result = cc.compile(changed, exit="mojo", after="cpu@buffers",
                                through="cpu@vectorized", text=True)
        except I.CompilationError as exc:
            assert "contract" in str(exc) or "numerical" in str(exc)
        else:
            assert b"cpu.decoded_panel" not in result


@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.usefixtures("require_brgemm")
def test_fixed_panel_crosses_local_product_with_decode_lifetime(matrix, reuse):
    cc, ir = plan(combined_projection, decoded_panels=True,
                  reuse_decoded_columns=reuse, decoded_brgemm=matrix)
    with cc:
        src = json.loads(cc.compile(ir, exit="mojo"))["source"]
    assert ('external_call["intent_fold_brgemm"' in src) == matrix
    assert ("fma(" in src) != matrix
    assert "unsafe_stack_allocation[32768," in src
    assert "unsafe_stack_allocation[8192," in src
    # Mojo's comptime loops aren't Python syntax. Track the nesting
    # by indentation, independent of generated SSA names.
    pack = next(line for line in src.splitlines() if "unsafe_store(" in line)
    assert len(pack) - len(pack.lstrip()) == (16 if reuse else 20)


def test_forced_panel_cannot_fall_back_to_the_original_loop(has_brgemm):
    cc, ir = plan(combined_projection, decoded_panels=True, depth=508)
    reason = "no eligible complete decoded panel" if has_brgemm else "bf16-fold-gemm: onednn"
    with cc, pytest.raises(I.CompilationError, match=reason):
        cc.compile(ir, exit="mojo")


@pytest.mark.parametrize("index", [0, 1, 2])
def test_activation_and_decoder_inputs_must_be_disjoint_from_publication(index, has_brgemm):
    cc, ir = plan(combined_projection)
    args = cc.configuration["exits"]["mojo"]["options"]["arguments"]
    args[-1]["alias_group"] = args[index]["alias_group"]
    opts = {"arguments": args}
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as alt:
        ordinary = alt.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
        assert b"cpu.decoded_panel" not in ordinary and b"cpu.packed_column" not in ordinary
    opts["decoded_panels"] = True
    with cc.derive({"exits": {"mojo": {"options": opts}}}) as alt:
        reason = "no eligible complete decoded panel" if has_brgemm else "bf16-fold-gemm: onednn"
        with pytest.raises(I.CompilationError, match=reason):
            alt.compile(ir, exit="mojo")


@pytest.mark.usefixtures("require_brgemm")
def test_panel_replay_rechecks_geometry_and_numerics():
    cc, ir = plan(combined_projection)
    with cc:
        stage = cc.compile(ir, exit="mojo", through="cpu@vectorized", text=True)
        for before, after in ((b"cpu.decoded_panel = array<i64: 128,", b"cpu.decoded_panel = array<i64: 64,"),
                              (b"#arith.fastmath<reassoc,contract>", b"#arith.fastmath<contract>")):
            changed = stage.replace(before, after)
            assert changed != stage
            with pytest.raises(I.CompilationError, match="decoded panel"):
                cc.compile(changed, exit="mojo", after="cpu@vectorized")
        for disable in ({"amx_bf16": False}, {"onednn_runtime": False}, {"pack_projections": False}):
            with cc.derive({"exits": {"mojo": {"options": disable}}}) as smaller:
                with pytest.raises(I.CompilationError, match="decoded panel|unavailable|requires"):
                    smaller.compile(stage, exit="mojo", after="cpu@vectorized")


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
@pytest.mark.parametrize("reuse,matrix", [(False, False), (False, True), (True, False), (True, True)])
def test_computed_panel_rounds_the_decoded_operand_before_the_product(reuse, matrix):
    torch = pytest.importorskip("torch")
    if not os.environ.get("ONEDNN_ROOT"):
        pytest.skip("requires oneDNN")
    rng = torch.Generator().manual_seed(54)

    def sample(shape):
        return torch.randint(-5, 6, shape, generator=rng).bfloat16()

    x, a, b = sample((256, 512)), sample((1024, 512)), sample((1024, 128))
    # An extra half ULP rounds away before multiplying in this row.
    a[7].fill_(256)
    b[7].fill_(1)
    w = (a.float() + b.float().repeat_interleave(4, 1)).bfloat16()
    expected = (x.double() @ w.double().T).bfloat16()
    cfg = config()
    cfg["exits"]["mojo"]["options"].update(reuse_decoded_columns=reuse, decoded_brgemm=matrix)
    kernel = I.jit(combined_projection, backend="mojo", configuration=cfg)
    values, _, device = kernel.binding.bind((x, a, b), None)
    options = kernel.target.options(kernel.target.profile(device, values))
    if not options.get("amx_bf16") or not options.get("onednn_runtime"):
        pytest.skip("requires AMX BF16 and oneDNN")
    result = kernel(x, a, b)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.skipif(not shutil.which(os.getenv("INTENT_MOJO", "mojo")), reason="requires Mojo")
def test_column_panels_do_not_override_ieee_operand_handling():
    torch = pytest.importorskip("torch")
    x = torch.zeros((128, 512), dtype=torch.bfloat16)
    x.view(torch.int16)[:, 0] = 0x0040
    a = torch.zeros((1024, 512), dtype=x.dtype)
    a[:, 0] = 2. ** 126
    b = torch.zeros((1024, 128), dtype=x.dtype)
    for kwargs in (dict(denormal_fp_math="ieee"), dict(float32_matmul_precision="highest")):
        call = I.jit(combined_projection, backend="mojo", configuration=config(), **kwargs)
        actual = call(x, a, b)
        torch.testing.assert_close(actual, torch.full_like(actual, .5), atol=0, rtol=0)
