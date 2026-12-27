"""Private prefix schedules must preserve full and clipped guards."""
import re
import intentdsl as I
from examples.attention.online import online_attention


def lower_prefix(planes, length, bounded, joined):
    shape = (1, planes, length, 64)
    args = [dict(shape=shape, strides=[planes*length*64, length*64, 64, 1], alias_group=i)
            for i in range(4)]
    opts = dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                wram_bytes=1048576, nram_bytes=786432, sram_bytes=4194304,
                segment_width=64, arguments=[*args, None])
    block = "levels/execution/block::"
    config = {"nodes": {"block": {
        "decisions": {block+"ordered-owners": {"candidate": "owners-32"}},
        "optimizations": {block+"bound-projected-segments": bounded,
                          block+"join-projected-moments": joined}}},
        "exits": {"bangc": {"options": opts}}}
    with I.Compiler(configuration=config) as cc:
        return cc.compile(I.canonical_ir(online_attention), exit="bangc",
                          through="dsa@supplied", text=True).decode()


def test_prefix_plane_order_and_live_storage_are_independent():
    nram = {}
    for bounded in (False, True):
        for joined in (False, True):
            ir = lower_prefix(8, 1024, bounded, joined)
            assert "dsa.prefix_planes = array<i64: 8, 16, 16>" in ir
            assert ir.count('"dsa.panel_contract"') == 2
            # The quotient needs its dividend intact for the certificate.
            # Aliasing these views sends an entire group to scalar replay.
            base = dict(re.findall(r'(%\w+) = "dsa.linear_address"\((%\w+),', ir))
            out, dividend = re.search(
                r'"dsa.local_map"\((%\w+), [^\n]*?, (%\w+), %\w+\) <\{full, input_divisors',
                ir).groups()
            assert base[out] != base[dividend]
            nram[bounded, joined] = int(re.search(
                r'"dsa.local_alloc"\(\) <\{elements = (\d+) : i64\}> : \(\) -> memref<\?xi8', ir)[1])
    # Unclipped joins still visit fully masked segments. An old payload
    # must survive their nonfinite values until the publication guard.
    assert nram[False, True] == nram[False, False] == nram[True, False]
    assert nram[False, True] - nram[True, True] == 64 * 64 * 4


def test_small_grid_and_single_plane_need_no_reordering():
    assert "dsa.prefix_planes" not in lower_prefix(2, 128, True, True)
    assert "dsa.prefix_planes" not in lower_prefix(1, 2048, True, True)
