"""Multiple scores may reuse one member panel as a weighted payload."""

import json
import math

import intentdsl as I
import pytest

from examples.attention.online import online_latent_decode
from test_segmented_programs import specialize


def views(width=512, rotary=64, count=8192):
    return [(8, 64, width), (8, 64, rotary), (8, count, width), (8, count, rotary), (8, 64, width), None]


def config(target, sm, rotate):
    options = dict(sm=sm, calibration=f"sm{sm}", sm_count=132 if sm == 90 else 170,
                   dynamic_shared_per_block=232448 if sm == 90 else 101376,
                   allow_tma=True, host_descriptors=True)
    if target == "cutile":
        options["transpose_shared_products"] = rotate
    return {"exits": {target: {"options": options}}}


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("sm", [90, 120])
@pytest.mark.parametrize("bound", [False, True])
def test_different_inner_widths_and_one_payload_read(target, sm, bound):
    cc, ir = specialize(target, online_latent_decode, views())
    if bound:
        ir = I.canonical_ir(online_latent_decode, dimensions=dict(B=8, H=64, D=512, R=64, K=8192))
    with cc.derive(config(target, sm, True)) as c:
        plan = c.compile(ir, exit=target, through="block@decided", text=True)
        emitted, why = c.compile(ir, exit=target, explain=True)
    assert b"block.joint_moment" in plan
    chosen, = [e["details"] for e in why["events"] if e["action"] == "candidate"
              and e["details"]["selected"] and "peak_live" in e["details"]["terms"]]
    terms = chosen["terms"]
    m, k = map(int, chosen["candidate"].split("x"))
    assert terms["peak_live"]["value"] < 65536
    assert terms["operand_panels"]["value"] == 2 * (m + k) * (512 + 64)
    assert terms["arithmetic"]["value"] == 2 * 8 * 64 * 8192 * (512 + 64 + 512)
    source = json.loads(emitted)["source"]
    assert source.count(".mma(" if target == "cutile" else ".dot(") == 3
    assert source.count(".load(") == 4
    if target == "cutile":
        assert "ct.gather(" not in source and "ct.scatter(" not in source
        assert f"ct.full(({k},{m}),0,ct.float32)" in source


@pytest.mark.parametrize("width", [128, 512])
def test_transposed_mma_control_keeps_same_structural_plan(width):
    cc, ir = specialize("cutile", online_latent_decode, views(width))
    compiled = []
    plans = []
    for rotate in (False, True):
        with cc.derive(config("cutile", 90, rotate)) as c:
            plans.append(c.compile(ir, exit="cutile", through="block@decided", text=True))
            package = json.loads(c.compile_runtime(ir, exit="cutile")[0])
            compiled.append((package["grid"], package["source"]))
    assert plans[0] == plans[1]
    assert compiled[0][0] == compiled[1][0]
    assert (compiled[0][1] != compiled[1][1]) == (width > 256)
    for _, source in compiled:
        # Keep the same row sum tree in both physical orientations. Ordinary
        # narrow panels retain their native reduction.
        if width > 256:
            assert "ct.sum(" not in source
            assert "ct.extract(" in source and "(0,1),shape=" in source
        else:
            assert "ct.sum(" in source


@pytest.mark.parametrize("sm", [90, 120])
def test_shared_layout_keeps_member_geometry_across_worker_counts(sm):
    cc, ir = specialize("cutile", online_latent_decode, views())
    arms = []
    for wide in (False, True):
        cfg = config("cutile", sm, True)
        cfg["exits"]["cutile"]["options"]["wide_shared_workers"] = wide
        with cc.derive(cfg) as c:
            source, why = c.compile(ir, exit="cutile", explain=True)
        package = json.loads(source)
        launches = [r["native"] for r in package["rows"]]
        assert all(r["num_ctas"] == 1 for r in launches)
        assert any(r.get("num_worker_warps") == 8 for r in launches) == wide
        chosen, = [e["details"] for e in why["events"] if e["action"] == "candidate"
                   and e["details"]["selected"] and "peak_live" in e["details"]["terms"]]
        m, k = map(int, chosen["candidate"].split("x"))
        assert (m, k) == (16, 64)
        # The value operand is read once. Both register layouts count.
        assert chosen["terms"]["operand_panels"]["value"] == 2 * (m + k) * (512 + 64)
        assert chosen["terms"]["accumulate_live"]["value"] >= 2 * m * 512 + k * 512
        arms.append((package["source"], package["grid"], chosen["candidate"]))
    assert arms[0] == arms[1]


@pytest.mark.parametrize("reason", ["staging", "layout", "workers"])
def test_shared_layout_fits_both_resident_storage_and_issue_capacity(reason):
    cc, ir = specialize("cutile", online_latent_decode, views())
    cfg = config("cutile", 120, True)
    cfg["exits"]["cutile"]["options"].update({
        "staging": {"dynamic_shared_per_block": 96 * 1024},
        "layout": {"registers": 60 * 1024},
        "workers": {"max_threads": 256},
    }[reason])
    with cc.derive(cfg) as c:
        package = json.loads(c.compile_runtime(ir, exit="cutile")[0])
    assert not any(row["native"]["num_ctas"] > 1 for row in package["rows"])
    assert "shape=(1,64,512)" not in package["source"]


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("reason", ["false_mask", "alias", "strict", "nonpanel", "over_capacity"])
def test_dense_projection_requires_supported_axes_and_a_true_mask(target, reason):
    dims = views(width=1024 if reason == "over_capacity" else 512,
                 rotary=37 if reason == "nonpanel" else 64)
    cc, ir = specialize(target, online_latent_decode, dims)
    cfg = config(target, 90, True)
    if reason == "false_mask":
        before, marker, rest = ir.partition(b'"kir.region_fold"')
        lower = rest.replace(b"value = true", b"value = false", 1)
        assert lower != rest
        ir = before + marker + lower
    if reason == "alias":
        args = cc.configuration["exits"][target]["options"]["arguments"]
        args[4]["alias_group"] = args[1]["alias_group"]
        cfg["exits"][target]["options"]["arguments"] = args
    if reason == "strict":
        cfg["exits"][target]["options"]["fpmath_mode"] = "strict"
    with cc.derive(cfg) as c:
        stage = c.compile(ir, exit=target, through="block@segments", text=True)
    assert b"block.joint_moment" not in stage and b"kir.region_fold" in stage


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_wide_reused_member_axis_on_device(target):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cuda.tile" if target == "cutile" else "triton")
    gen = torch.Generator().manual_seed(49)
    def draw(dim):
        return (torch.randint(-4, 5, dim, generator=gen) / 8).to("cuda", torch.float16)

    # 137 members checks the final interval. Distinct left and right
    # projections prevent an accidental swap of the rotary and latent axes.
    q, qr, k, kr = [draw(shape) for shape in
                    ((2, 17, 512), (2, 17, 64), (2, 137, 512), (2, 137, 64))]
    scale = 1 / math.sqrt(576)
    score = (q.double() @ k.double().mT + qr.double() @ kr.double().mT) * scale
    ref = (score.softmax(-1) @ k.double()).half()
    ys = []
    for rotate in ([False, True] if target == "cutile" else [False]):
        cfg = ({"exits": {target: {"options": {"transpose_shared_products": rotate}}}}
               if target == "cutile" else {})
        y = torch.full_like(q, torch.nan)
        kernel = I.jit(online_latent_decode, backend=target, configuration=cfg)
        call = kernel.prepare(q, qr, k, kr, scale, outputs=(y,))
        call.execute()
        torch.testing.assert_close(y, ref, rtol=0.005, atol=0.00025)
        ys.append(y.clone())
        if target == "cutile" and rotate:
            # Exercise each permitted physical layout independently and
            # require that every tail coordinate is actually overwritten.
            for launch in call.artifact.data["rows"]:
                assert launch["native"]["num_ctas"] == 1
                y.fill_(torch.nan)
                call.bind_row(launch["id"]).execute()
                torch.testing.assert_close(y, ys[-1], rtol=0, atol=0)
    if len(ys) == 2:
        torch.testing.assert_close(ys[0], ys[1], rtol=0, atol=0)
