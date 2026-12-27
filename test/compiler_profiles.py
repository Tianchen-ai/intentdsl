"""Shared specialization helpers for canonical IR and backend tests."""
import math

import intentdsl as I


def target_options(name):
    if name == "rvv":
        from rvv_support import vector_options
        return vector_options()
    if name in ("triton", "cutile"):
        return dict(sm=90, calibration="sm90", sm_count=132, warp_size=32,
                    index_bits=64, max_threads=1024, registers=65536,
                    shared_per_block=49152, dynamic_shared_per_block=232448)
    if name == "bangc":
        return dict(calibration="mlu370", clusters=4, cores=4, isa=372,
                    nram_bytes=786432, wram_bytes=1048576)
    return dict(vector_bits=256, vector_registers=16, workers=1, calibration="x86-1c")


def specialize(backend, kernel, shapes, **options):
    machine = target_options(backend)
    machine["arguments"] = [
        None if s is None else dict(
            shape=list(s), strides=[math.prod(s[i+1:]) for i in range(len(s))], alias_group=slot
        ) for slot, s in enumerate(shapes)
    ]
    return I.Compiler(configuration={"exits": {backend: {"options": machine, **options}}}), I.canonical_ir(kernel)


def profile(target, sm=90):
    return {"exits": {target: {"options": dict(
        sm=sm, calibration=f"sm{sm}", sm_count=132 if sm == 90 else 170,
        index_bits=32, allow_tma=True, host_descriptors=True,
        dynamic_shared_per_block=232448 if sm == 90 else 101376,
    )}}}


def segment_config(target, tile=None, **policies):
    family = "levels/execution/block::"
    block = {"optimizations": {family + key: value for key, value in policies.items()}}
    if tile:
        block["decisions"] = {family + "segment-partition": {"candidate": tile}}
    return {
        "nodes": {"block": block},
        "exits": {target: {"options": {"allow_tma": True}}},
    }
