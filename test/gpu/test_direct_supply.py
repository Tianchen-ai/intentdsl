"""Check full-invocation prices against launch structure and physical operands."""
import math

import pytest

import intentdsl as I
from compiler_profiles import profile, specialize
from examples import gemm, relu


@I.kernel
def axpby(x: I.In[I.f32, ("M", "N")], y: I.In[I.f32, ("M", "N")],
          dst: I.Out[I.f32, ("M", "N")], alpha: I.f32):
    dst[:, :] = x[:, :] * alpha + y[:, :]


def priced(backend, sm, entry, shapes, *, cache=50 << 20, padded=None):
    cc, ir = specialize(backend, entry, shapes)
    args = cc.configuration["exits"][backend]["options"]["arguments"]
    if padded is not None:
        args[padded]["strides"][0] += 3
    cfg = profile(backend, sm)
    cfg["exits"][backend]["options"].update(arguments=args, l2_cache_bytes=cache)
    with cc.derive(cfg) as kernel:
        _, report = kernel.compile(ir, exit=backend, through="block@decided", explain=True)
    rows = [e["details"] for e in report["events"] if e["action"] == "candidate"
            and not e["details"]["eliminated"]]
    assert rows
    return {r["candidate"]: r for r in rows}


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("fn,loaded,stored", [(relu, 2, 2), (axpby, 8, 4)])
def test_direct_map_grid_and_read_write_traffic(backend, sm, fn, loaded, stored):
    m, n = 512, 4096
    args = [(m, n)] * 2 if fn is relu else [(m, n)] * 3 + [None]
    sms = 132 if sm == 90 else 170
    rows = priced(backend, sm, fn, args)
    for key, row in rows.items():
        if not key.startswith("owners-"):
            continue
        tile = int(key[7:])
        work = {k: x["value"] for k, x in row["terms"].items()}
        assert work["map_read_bytes"] == m*n*loaded
        assert work["map_write_bytes"] == m*n*stored
        waves = math.ceil(m*n / (tile*sms))
        assert work["issue_waves"] == waves
        assert work["map_grid_fill"] == pytest.approx(m*n / (tile*sms*waves))
        assert "sync" not in row["machine_versions"]
    # The shape alone does not imply dense addressing.
    padded = priced(backend, sm, fn, args, padded=0)
    assert all("map_grid_fill" not in r["terms"] for r in padded.values())


@pytest.mark.parametrize("backend", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
def test_small_dense_panel_cost_counts_a_single_launch(backend, sm):
    n = 512
    args = [(n, n)] * 3
    rows = priced(backend, sm, gemm, args)
    for key, row in rows.items():
        values = {k: x["value"] for k, x in row["terms"].items()}
        assert values["input_footprint"] == 4*n*n
        assert values["input_footprint"] <= values["wave_panel_bytes"] <= values["operand_bytes"]
        assert values["panel_address_bytes_per_sm"] == 16 * values["matrix_panel_waves"]
        assert "sync" not in row["machine_versions"]
    if backend == "cutile" and sm == 120:
        # The SM120 issue contract only exposes the deeper shape.
        assert "32x64x64" in rows and "32x64x32" not in rows
    else:
        shallow, deep = rows["32x64x32"], rows["32x64x64"]
        assert shallow["terms"]["operand_bytes"] == deep["terms"]["operand_bytes"]
        assert deep["predicted_ns"] < shallow["predicted_ns"]
    for reason in ({"cache": 4096}, {"padded": 1}):
        blocked = priced(backend, sm, gemm, args, **reason)
        assert all("wave_panel_bytes" not in r["terms"] for r in blocked.values())
