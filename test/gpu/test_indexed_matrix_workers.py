"""Indexed contractions budget the dynamic addresses in the native CTA."""

import json

import intentdsl as I
import pytest

from examples.linalg.ops import _expert_projection, gemm, ragged_gemm
from compiler_profiles import profile, specialize


def render(sm, dtype, *, kind="interval", m=8192, n=4096, k=4096, **options):
    kernel, shapes = {
        "interval": (ragged_gemm, [(m, k), (9,), (8, k, n), (m, n)]),
        "route": (_expert_projection, [(m, k), (9,), (2 * m,), (8, n, k), (m, 2, n)]),
        "dense": (gemm, [(m, k), (k, n), (m, n)]),
    }[kind]
    cc, _ = specialize("cutile", kernel, shapes)
    dims = {"Element": dtype}
    if kind == "route":
        dims.update(T=m, K=k, E=8, E1=9, R=2 * m, Choices=2, N=n)
    ir = I.canonical_ir(kernel, dimensions=dims)
    cfg = profile("cutile", sm)
    cfg["exits"]["cutile"]["options"].update(options)
    if kind == "route":
        cfg["nodes"] = {"block": {"decisions": {
            "levels/execution/block::contraction": {"candidate": "128x128x64"}
        }}}
    with cc.derive(cfg) as c:
        return json.loads(c.compile_runtime(ir, exit="cutile")[0])


@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("dtype", ["f16", "bf16"])
@pytest.mark.parametrize("kind", ["interval", "route"])
def test_workers_preserve_grid_and_clipping(sm, dtype, kind):
    wide = render(sm, dtype, kind=kind, wide_matrix_workers=True)
    control = render(sm, dtype, kind=kind, wide_matrix_workers=False)
    default = render(sm, dtype, kind=kind)
    assert default["rows"] == (wide if sm == 120 else control)["rows"]
    assert wide["grid"] == control["grid"]
    assert "ct.mma(" in wide["source"] and "ct.scatter(" in wide["source"]
    assert wide["source"] == control["source"]
    row = wide["rows"][0]
    assert row["rows"] == row["width"] == 128
    assert row["native"]["num_worker_warps"] == 8
    assert row["native"]["num_ctas"] == row["native"]["occupancy"] == 1
    assert "num_worker_warps" not in control["rows"][0]["native"]


@pytest.mark.parametrize("options", [dict(max_threads=256), dict(kind="dense"), dict(m=32, n=64, k=32)])
def test_workers_need_resources_and_an_indexed_tile(options):
    baseline = render(120, "f16", **options)
    assert "num_worker_warps" not in baseline["rows"][0]["native"]


def test_invalid_worker_policy_is_rejected():
    with pytest.raises((ValueError, RuntimeError), match="wide_matrix_workers"):
        render(120, "f16", wide_matrix_workers=8)


def routed_costs(*, sm=120, dtype="bf16", count=8192, columns=14336, route=True, **limits):
    groups, depth = 8, 4096
    if route:
        views = [(count // 2, depth), (groups + 1,), (count,),
                 (groups, columns, depth), (count // 2, 2, columns)]
        cc, _ = specialize("triton", _expert_projection, views)
        ir = I.canonical_ir(_expert_projection, dimensions=dict(
            Element=dtype, T=count // 2, K=depth, E=groups, E1=groups + 1,
            R=count, Choices=2, N=columns))
    else:
        cc, ir = specialize("triton", ragged_gemm, [
            (count, depth), (groups + 1,), (groups, depth, columns), (count, columns)])
    cfg = profile("triton", sm)
    opts = cfg["exits"]["triton"]["options"]
    opts.update(shared_per_sm=102400)
    opts.update(limits)
    with cc.derive(cfg) as c:
        code, report = c.compile(ir, exit="triton", explain=True)
    return json.loads(code), {d["candidate"]: d for e in report["events"]
                              if e["action"] == "candidate" and (d := e["details"])}


@pytest.mark.parametrize("count,columns,dtype", [(8192, 14336, "bf16"), (3072, 13088, "f16")])
def test_routed_panels_keep_the_output_tile_and_overlap_independent_lookups(count, columns, dtype):
    result, estimates = routed_costs(count=count, columns=columns, dtype=dtype)
    narrow, wide = (estimates[key] for key in ("128x128x32", "128x128x64"))
    assert narrow["selected"] and not wide["selected"]
    assert result["rows"][0]["native"] == {"num_warps": 4, "num_stages": 3}
    for name in ("operand_bytes", "route_bytes", "routed_matrix_ops", "launched_tiles"):
        assert narrow["terms"][name] == wide["terms"][name]
    assert narrow["terms"]["route_residency_hint"]["value"] == 2
    assert (narrow["terms"]["route_dependent_rounds"]["value"] <
            wide["terms"]["route_dependent_rounds"]["value"])


@pytest.mark.parametrize("options", [
    dict(route=False), dict(sm=90), dict(registers=32768), dict(max_threads=64),
    dict(shared_per_sm=65536), dict(dynamic_shared_per_block=32768),
])
def test_shallow_routed_panel_requires_a_second_resident_worker(options):
    _, candidates = routed_costs(**options)
    assert "128x128x32" not in candidates
