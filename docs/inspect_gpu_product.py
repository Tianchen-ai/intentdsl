"""Keep a causal fold fixed and inspect two local product implementations on SM90."""

import argparse
import json
from pathlib import Path

import torch

import intentdsl as I
from examples import online_attention, online_grouped_causal


def configuration(size, paired):
    block = "levels/execution/block::"
    return {
        "nodes": {"block": {
            "decisions": {block + "segment-partition": {"candidate": f"{size}x{size}"}},
            "optimizations": {block + "segment-score-lookahead": True},
        }},
        "exits": {"triton": {"options": {
            "host_descriptors": True, "guard_empty_prefix": True, "paired_warpgroup": paired,
        }}},
    }


def run(program, arguments, ir, expected, paired, output):
    size = arguments[0].shape[-1]
    jit = I.jit(program, backend="triton", tuning="launch", configuration=configuration(size, paired))
    with jit.compilation_target(*arguments) as cc:
        outer = cc.compile(ir, exit="triton", through="block@segments", text=True)
        local = cc.compile(ir, exit="triton", through="triton@callable", text=True)

    call = jit.prepare(*arguments)
    data = call.artifact.data
    launch = {"num_warps": size // 16, "num_stages": 2}
    row, = [r for r in data["rows"] if r["native"] == launch]
    bound = call.bind_row(row["id"])
    bound.execute()
    actual = bound.result()
    torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=.02, atol=.003)
    if paired != (b'"triton_src.paired_mma"' in local) or paired != ("hg_pair(" in data["source"]):
        raise RuntimeError("the local product binding differs from the requested implementation")

    report = bound.tuning_report()
    resources, = [r for r in report["native_resources"] if r["row_id"] == row["id"]]
    label = "paired" if paired else "ordinary"
    print(program.name, label, launch, resources["observed"])
    if output:
        dest = output / program.name / label
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "block.mlir").write_bytes(outer)
        (dest / "callable.mlir").write_bytes(local)
        (dest / "kernel.py").write_text(data["source"])
        (dest / "resources.json").write_text(json.dumps(resources, indent=2) + "\n")
    return outer, data["grid"], data["abi"], data["host_descriptors"]


def compare(grouped, size, output):
    program = online_grouped_causal if grouped else online_attention
    dtype = torch.bfloat16 if grouped else torch.float16
    rng = torch.Generator().manual_seed(341)
    length = 5 * size

    def panel(heads):
        return (torch.randn(2, heads, length, size, generator=rng) * .25).to("cuda", dtype)

    kv_heads = 2 if grouped else 8
    q, k, v = panel(8), panel(kv_heads), panel(kv_heads)
    scale = size ** -.5
    # The dense FP64 calculation is an independent check of every result.
    keys, values = (x.double().repeat_interleave(8 // kv_heads, 1) for x in (k, v))
    scores = q.double() @ keys.mT * scale
    future = torch.ones((length, length), dtype=torch.bool, device=q.device).triu(1)
    expected = scores.masked_fill_(future, -torch.inf).softmax(-1) @ values
    ir = (I.canonical_ir(program, dimensions={"Element": "bf16"}) if grouped
          else I.canonical_ir(program))
    ordinary, paired = [run(program, (q, k, v, scale), ir, expected, use_pair, output)
                        for use_pair in (False, True)]
    if ordinary != paired:
        raise RuntimeError("the outer schedule, launch grid, ABI or transfer descriptors changed")
    print(program.name, "same outer schedule and descriptors, both outputs verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(64, 128), default=128)
    parser.add_argument("--emit", type=Path, help="save each implementation and its native resources")
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        parser.error("this example requires an SM90 device and Triton with Gluon")
    for grouped in (False, True):
        compare(grouped, args.size, args.emit)


if __name__ == "__main__":
    main()
