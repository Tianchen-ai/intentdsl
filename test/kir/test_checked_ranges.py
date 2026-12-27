"""Device predicates on loop trip counts leave the literal arm intact."""
import math
import re

import intentdsl as I
import pytest

from examples import attention
from test_guarded_transfers import lower


@pytest.mark.parametrize("prefix", [False, True])
def test_transfer_axis_preserves_the_complete_hoisted_program(prefix):
    opts = dict(checked_prefix=prefix, checked_ranges=True, ordered_product_loads=True,
                fixed_segment_views=True, l2_cache_bytes=50 << 20)
    fast = lower(2048, checked_loop_tma=True, **opts)
    plain = lower(2048, checked_loop_tma=False, **opts)
    assert fast["grid"] == plain["grid"] and fast["pre_stage"] == plain["pre_stage"]
    a, b = fast["source"], plain["source"]
    assert a.replace("allow_tma=True", "allow_tma=False") == b.replace(
        "allow_tma=True", "allow_tma=False")
    assert a.count("allow_tma=True") - b.count("allow_tma=True") == (4 if prefix else 2)
    # Both variants retain the same async query load outside either loop.
    assert b.count("allow_tma=True") == 1
    assert fast["rows"][0] == plain["rows"][0]
    with pytest.raises(I.CompilationError, match="checked_loop_tma must be a boolean"):
        lower(2048, checked_loop_tma=1)


@pytest.mark.parametrize("prefix", [False, True])
def test_only_checked_loops_may_load_before_dispatch(prefix):
    opts = dict(l2_cache_bytes=50 << 20, checked_prefix=prefix)
    ref = lower(2048, checked_ranges=False, **opts)
    moved = lower(2048, checked_ranges=True, **opts)
    assert moved["pre_stage"] == ref["pre_stage"]
    assert moved["grid"] == ref["grid"]
    main = moved["source"].split("def kernel(")[1]
    prologue, condition, rest = re.split(r"\n    if (\w+):", main)
    finish, literal = rest.split("\n    else:")
    assert finish.count("ct.store(") == literal.count("ct.store(") == 1
    assert "ct.store(" not in prologue and "allow_tma=True" not in rest
    assert literal.count("ct.mma(") == 3 and "ct.mma(" not in finish
    count = 2 if prefix else 1
    assert prologue.count("allow_tma=True") == 1 + 2 * count
    selects = dict(re.findall(r"(\w+) = ct.where\(" + condition + r", \w+, (\w+)\)", prologue))
    assert prologue.count(" in range(") == len(selects) == count
    for ub, fallback in selects.items():
        # Both trip counts must go to zero, including a nonzero diagonal start.
        start = "0" if fallback + " = 0\n" in prologue else f"ct.astype({fallback},ct.int32)"
        assert f"in range({start},ct.astype({ub},ct.int32),1):" in prologue


@pytest.mark.parametrize("options", [
    {"allow_tma": False},
    {"fixed_segment_views": False},
    {"arguments": [dict(shape=list(s), strides=[math.prod(s[i+1:]) for i in range(len(s))],
                        alias_group=0 if slot == 1 else slot)
                   for slot, s in enumerate([(2, 8, 2048, 64), (2, 2, 2048, 64),
                                             (2, 2, 2048, 64), (2, 8, 2048, 64)])] + [None]},
])
def test_unproved_header_is_not_speculated(options):
    basic = lower(2048, checked_ranges=False, **options)
    moved = lower(2048, checked_ranges=True, **options)
    assert moved["source"] == basic["source"]


def test_gathered_header_and_inline_predicate_stay_guarded():
    for n, opts in [(2049, {}), (512, {"candidate": "pair-128x64", "l2_cache_bytes": 50 << 20})]:
        assert lower(n, checked_ranges=True, **opts)["source"] == lower(
            n, checked_ranges=False, **opts)["source"]
    with pytest.raises(I.CompilationError, match="checked_ranges must be a boolean"):
        lower(2048, checked_ranges="true")


@pytest.mark.parametrize("split", [False, True])
def test_issue_choices_follow_the_legalized_transfers(split):
    def rows(tile="pair-128x64", **options):
        pkg = lower(2048, checked_prefix=split, candidate=tile, **options)
        return {(r["native"].get("num_worker_warps", 4), r["native"]["occupancy"])
                for r in pkg["rows"]}
    assert rows() == {(8, 1), (4, 1)}
    assert (8, 2) in rows(checked_ranges=False)
    assert (8, 2) in rows(fixed_segment_views=False)
    assert (4, 2) in rows("pair-64x128")


def test_default_is_device_specific_and_literal_reads_remain_protected():
    assert lower(2048)["source"] == lower(2048, checked_ranges=True)["source"]
    other = dict(sm=120, calibration="sm120", sm_count=170, dynamic_shared_per_block=101376)
    assert lower(2048, **other)["source"] == lower(2048, checked_ranges=False, **other)["source"]
    q, kv = (2, 8, 2048, 64), (2, 2, 2048, 64)
    from compiler_profiles import specialize
    cc, _ = specialize("cutile", attention, [q, kv, kv, q, None])
    ir = I.canonical_ir(attention, dimensions={
        "*B": (2,), "HQ": 8, "HK": 2, "Q": 2048, "K": 2048,
        "D": 64, "DV": 64, "Element": "bf16"})
    opts = dict(allow_tma=True, index_bits=32, l2_cache_bytes=50 << 20, checked_ranges=True)
    with cc.derive({"exits": {"cutile": {"options": opts}}}) as target:
        stage = target.compile(ir, exit="cutile", through="cutile@callable", text=True)
        early, dispatch, literal = stage.partition(b"scf.if ")
        assert dispatch and early.count(b"allow_tma = true") == 5
        assert b"allow_tma = true" not in literal
        bad = literal.replace(b"allow_tma = false", b"allow_tma = true", 1)
        assert bad != literal
        with pytest.raises(I.CompilationError, match="conditional matrix transfer"):
            target.compile(early + dispatch + bad, exit="cutile", after="cutile@callable")


@pytest.mark.parametrize("split", [True, False])
def test_checked_rectangles_device(split):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile")
    gen = torch.Generator().manual_seed(731)
    q, k, v = [torch.randn((2, h, 2048, 64), generator=gen, dtype=torch.bfloat16).cuda()
               for h in (8, 2, 2)]

    def variant(active):
        cfg = {"exits": {"cutile": {"options": {
            "checked_ranges": active, "checked_prefix": split, "fixed_segment_views": True,
        }}}}
        return I.jit(attention, backend="cutile", configuration=cfg)

    old, new = variant(False), variant(True)
    for last in (1., torch.inf, -torch.inf, torch.nan):
        # Mixed groups exercise both paths in one launch. The poisoned
        # value is outside the visible prefix for every row except the last.
        v[0, 0, -1, 0] = last
        expected = old(q, k, v, .125)
        actual = new(q, k, v, .125)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        if not math.isfinite(last):
            assert actual[0, :4, :-1, 0].isnan().all()
            assert actual[0, 4:].isfinite().all()


@pytest.mark.parametrize("split", [False, True])
def test_every_checked_launch_under_cold_cache_trials(split):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    pytest.importorskip("cuda.tile")
    from intentdsl.runtime.kir.binding.trials import TrialBindings, cuda_trials

    gen = torch.Generator().manual_seed(73)
    q, k, v = [torch.randn((2, h, 2048, 64), generator=gen, dtype=torch.bfloat16).cuda()
               for h in (8, 2, 2)]
    outputs = [torch.empty_like(q), torch.empty_like(q)]
    calls = []
    for active in (False, True):
        opts = {"checked_ranges": active, "checked_prefix": split}
        cfg = {"exits": {"cutile": {"options": opts}}}
        op = I.jit(attention, backend="cutile", configuration=cfg)
        calls.append(op.prepare(q, k, v, .125, outputs=(outputs[int(active)],)))
    old, new = calls
    stream = torch.cuda.current_stream()
    assert len(new.artifact.data["rows"]) == 2
    for row in new.artifact.data["rows"]:
        original, = [r for r in old.artifact.data["rows"] if r["native"] == row["native"]]
        before, after = old.bind_row(original["id"]), new.bind_row(row["id"])
        trials = TrialBindings(after.values, after.artifact.data["abi"])
        cuda_trials(trials, stream, lambda: after._launch_once(stream, *after.selected, trials.values))
        for last in (1., torch.inf):
            v[0, 0, -1, 0] = last
            before.execute()
            after.execute()
            torch.testing.assert_close(*outputs, rtol=0, atol=0, equal_nan=True)
