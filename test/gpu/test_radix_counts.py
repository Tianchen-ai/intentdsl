"""Unit increments can form a binary outer product after the key conversion."""

import json

import pytest

import intentdsl as I
from compiler_profiles import specialize
from examples import count_index_parts, count_partitions


def lower(n, bins, span, fn=count_partitions, **options):
    shapes = [(n,), ((n + span - 1) // span, bins)]
    cc, _ = specialize("cutile", fn, shapes)
    ir = I.canonical_ir(fn, span=span)
    with cc.derive({"exits": {"cutile": {"options": options}}}) as target:
        checkpoint = target.compile(ir, exit="cutile", through="cutile@callable", text=True)
        data = json.loads(target.compile(checkpoint, exit="cutile", after="cutile@callable"))
        assert data["source"] == json.loads(target.compile(ir, exit="cutile"))["source"]
        return checkpoint, data["source"]


@pytest.mark.parametrize("fn", [count_partitions, count_index_parts])
@pytest.mark.parametrize("bins", [64, 128, 256])
def test_complete_owner_strips_preserve_the_bound_and_defer_the_group_sum(fn, bins):
    chk, text = lower(16384, bins, 8192, fn)
    assert b'"ct_src.radix_groups"' in chk
    assert b'"ct_src.tile_histogram"' not in chk
    assert b'"ct_src.rect_read"' in chk
    assert "ct.mma(" in text and "ct.atomic_add(" not in text
    loop = text.split("def kernel(")[1]
    assert "ct.gather(" not in loop and "range(0,16,1)" in loop
    assert loop.index("radix_groups(") < loop.index("ct.sum(") < loop.index("ct.store(")
    if fn is count_index_parts:
        # A wide key cannot be tested only after its truncation to i32.
        assert b"tensor<512xi64>" in chk and b"arith.trunci" in chk


@pytest.mark.parametrize("n,span", [(8193, 8192), (131072, 131072)])
def test_tail_and_overflow_keep_the_original_per_strip_reduction(n, span):
    chk, _ = lower(n, 256, span)
    assert b'"ct_src.radix_groups"' not in chk
    assert b'"ct_src.tile_histogram"' in chk


@pytest.mark.parametrize("bins,span,options", [
    (512, 8192, {}), (256, 256, {}), (256, 765, {}), (256, 8192, {"device_histogram": False}),
    (256, 8192, {"shared_per_block": 16384}),
])
def test_unavailable_geometry_uses_the_original_atomic_updates(bins, span, options):
    chk, text = lower(16384, bins, span, **options)
    assert b"radix" not in chk and "ct.atomic_add(" in text


def test_malformed_local_counts_and_incompatible_replay_are_rejected():
    chk, _ = lower(16384, 256, 8192)
    cc, _ = specialize("cutile", count_partitions, [(16384,), (2, 256)])
    for old, new in [
        (b"bins = 256 : i64", b"bins = 128 : i64"),
        (b"tensor<4x256xi32>", b"tensor<2x256xi32>"),
        (b' {intent.implementation = "exits/cutile::radix-groups"}', b""),
    ]:
        malformed = chk.replace(old, new)
        assert malformed != chk
        with pytest.raises(I.CompilationError):
            cc.compile(malformed, exit="cutile", after="cutile@callable")
    with cc.derive({"exits": {"cutile": {"options": {"device_histogram": False}}}}) as disabled:
        with pytest.raises(I.CompilationError):
            disabled.compile(chk, exit="cutile", after="cutile@callable")


@pytest.mark.parametrize("fn", [count_partitions, count_index_parts])
@pytest.mark.parametrize("n,bins", [(16384, 256), (8192, 128), (8192, 64), (8193, 128), (519, 64)])
def test_digit_products_on_device(fn, n, bins):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    span = 8192 if n >= 8192 else 512
    samples = torch.arange(n, dtype=torch.int64) % (bins + 6) - 3
    if n >= 16384:
        samples[span:] = bins - 1
    if fn is count_index_parts:
        samples[:4] = torch.tensor([1 << 32, -(1 << 32), (1 << 32) + 3, -(1 << 32) + 5])
    else:
        samples = samples.float() - 0.75
    samples[4:12] = torch.tensor([-65536, 256, 511, 65535, bins, bins - 1, 0, -1])
    keys = samples.to(torch.int64)
    rows = []
    for chunk in keys.split(span):
        rows.append(torch.bincount(chunk[(chunk >= 0) & (chunk < bins)], minlength=bins))
    expected = torch.stack(rows).to(torch.int32)
    out = torch.full_like(expected, -1, device="cuda")
    I.jit(fn, backend="cutile")(samples.cuda(), span=span, outputs=[out])
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
