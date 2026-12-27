"""Count the loads in the placed, checked branch for a complete paired domain."""
import json

from compiler_profiles import profile, specialize
from examples import attention
import intentdsl as I
import pytest


def traffic(*, length=2048, **options):
    q, kv = (2, 8, length, 64), (2, 2, length, 64)
    cc, _ = specialize("triton", attention, [q, kv, kv, q, None])
    ir = I.canonical_ir(attention, dimensions={
        "*B": (2,), "HQ": 8, "HK": 2, "Q": length, "K": length,
        "D": 64, "DV": 64, "Element": "bf16"})
    cfg = profile("triton")
    opts = cfg["exits"]["triton"]["options"]
    opts.pop("host_descriptors")
    opts.update(host_descriptor_abi=True, l2_cache_bytes=50 << 20)
    opts.update(options)
    with cc.derive(cfg) as target:
        data, report = target.compile(ir, exit="triton", explain=True)
    rows = {e["details"]["candidate"]: e["details"]["terms"] for e in report["events"]
            if e["action"] == "candidate"}
    return json.loads(data), rows


def test_descriptor_cost_distinguishes_repeated_reads_and_full_tiles():
    data, rows = traffic()
    assert data["pre_stage"]["entry"] == "value_bounds"
    assert ".load([" in data["source"]
    n, depth = 2048, 64
    for m, k in ((64, 64), (64, 128), (128, 64), (128, 128)):
        terms = rows[f"pair-{m}x{k}"]
        # Enumerate owner end points, including the masked diagonal.
        panels = sum((i + k - 1) // k for i in range(m, n+1, m))
        members = panels * k
        assert terms["prefix_panel_members"]["value"] == members / (n // m)
        assert terms["prefix_requested_bytes"]["value"] == 16 * members * 2 * depth * 2
        assert terms["prefix_input_footprint"]["value"] == 4 * n * 2 * depth * 2
        assert terms["prefix_owner_bytes"]["value"] == 16 * n * 2 * depth * 2
        assert terms["prefix_product_ops"]["value"] == 16 * m * members * 4 * depth
        assert terms["prefix_repeated_ns"]["value"] > 0
        assert terms["prefix_serial_ns"]["value"] == pytest.approx(
            terms["prefix_mma_ns"]["value"] + terms["prefix_repeated_ns"]["value"])
        assert terms["prefix_overlap_ns"]["value"] == max(
            terms["prefix_mma_ns"]["value"], terms["prefix_repeated_ns"]["value"])
    assert rows["pair-64x128"]["prefix_resident_ctas"]["value"] == 2
    assert rows["pair-128x64"]["prefix_resident_ctas"]["value"] == 1
    # The exit's descriptor contract does not cover the 32-column transfer.
    assert "prefix_requested_bytes" not in rows["pair-64x32"]


def test_short_retained_pair_has_no_shared_bounds_charge():
    _, rows = traffic(length=512)
    assert "prefix_panel_members" not in rows["pair-64x128"]
    assert rows["pair-64x64"]["prefix_panel_members"]["value"] == 288


def test_split_only_changes_predication_not_the_visited_tiles():
    split, enabled = traffic(checked_prefix=True)
    masked, disabled = traffic(checked_prefix=False)
    assert split["grid"] == masked["grid"]
    assert enabled == disabled
    assert split["source"] != masked["source"]


@pytest.mark.parametrize("kw", [
    {"host_descriptors": False}, {"l2_cache_bytes": 1 << 20},
    {"length": 128}, {"length": 2049}, {"allow_tma": False}, {"host_descriptor_abi": False},
])
def test_no_reuse_credit_without_guarded_regular_descriptor_domain(kw):
    _, rows = traffic(**kw)
    assert not any("prefix_requested_bytes" in row for row in rows.values())
