"""Compare two causal summaries and inspect the selected CPU loop."""
import argparse
import re

import numpy as np

import intentdsl as I
from examples.attention.statistics import attention_entropy, attention_statistics


def reference(q, k, v, scale, *, interval=None):
    # Dense CPU calculation, independent of the compiler and the fold.
    scores = (q.astype(np.float64) @ k.astype(np.float64).swapaxes(-2, -1)) * scale
    row = np.arange(q.shape[-2])[:, None]
    key = np.arange(k.shape[-2])[None, :]
    scores = np.where(key <= row, scores, -np.inf)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    prob = weights / weights.sum(-1, keepdims=True)
    logs = np.log(prob, where=prob > 0, out=np.zeros_like(prob))
    fields = (prob @ v.astype(np.float64), -(prob * logs).sum(-1),
              (prob ** 2).sum(-1), (prob ** 3).sum(-1))
    if interval is None:
        return fields
    lo, hi = interval
    return (*fields, prob[..., (key[0] >= lo) & (key[0] < hi)].sum(-1))


def check(rows=128, compare_panels=None):
    rng = np.random.default_rng(41)
    shape = (1, 2, rows, 64)
    q, k, v = (rng.normal(size=shape).astype(np.float16) for _ in range(3))
    # Later segments can increase the origin of the preceding summary.
    q[..., 0] = 8
    k[..., 0] = np.arange(shape[-2]) // 16
    args = (q, k, v, 0.125)
    expected = reference(*args)
    for program, outputs in ((attention_entropy, 2), (attention_statistics, 4)):
        # Keep the same member width and inline product on both sides.
        common = {"panel_brgemm": False, "segment_width": 64}
        config = {"exits": {"mojo": {"options": common}}} if compare_panels else {}
        # The inspection and the launch must use the same model decision.
        kernel = I.jit(program, backend="mojo", configuration=config, tuning=False)
        with kernel.compilation_target(*args) as cc:
            module = I.canonical_ir(program)
            ir = cc.compile(module, exit="mojo", through="cpu@vectorized", text=True)
            _, receipt = cc.compile_measured(module, exit="mojo")
            print(program.name, rows)
            if compare_panels:
                before = cc.compile(module, exit="mojo", through="cpu@buffers", text=True)
            for decision in receipt["decisions"]:
                print(" ", decision["family"], decision["structure"])
            for event in receipt["events"]:
                if event.get("changed") and event.get("action") == "pass":
                    print(" ", event["implementation"])
            print("  score panels", ir.count(b"cpu.score_panel"))
            tiles = re.findall(rb"cpu.register_panel = array<i64: ([0-9, ]+)>", ir)
            print("  register products (rows, packets, lanes)", [t.decode() for t in tiles])
            print("  prepared products", ir.count(b"cpu.prepared_panel"))
        actual = kernel(*args)
        assert len(actual) == outputs
        for i, result in enumerate(actual):
            error = float(np.max(np.abs(result - expected[i])))
            print(" ", ("values", "entropy", "pair", "triple")[i], "maximum absolute error", error)
            # Values include rounding the weights and publication to FP16.
            limit = 2e-3 if i == 0 else 2e-5
            np.testing.assert_allclose(result, expected[i], rtol=0, atol=limit)

        if compare_panels:
            # A global panel_register_shape would also constrain the value
            # product with an incoming row scale. Let that site keep its path.
            options = dict(common, wide_register_panels=True)
            if compare_panels == "extension":
                options["two_row_panel"] = True
            custom = I.jit(program, backend="mojo", tuning=False,
                           configuration={"exits": {"mojo": {"options": options}}})
            with custom.compilation_target(*args) as cc:
                assert before == cc.compile(module, exit="mojo", through="cpu@buffers", text=True)
                ir = cc.compile(module, exit="mojo", through="cpu@vectorized", text=True)
                _, other = cc.compile_measured(module, exit="mojo")
                def key(report):
                    return [(d["family"], d["structure"]) for d in report["decisions"]]

                assert key(receipt) == key(other)
                target = re.findall(rb"cpu.register_panel = array<i64: ([0-9, ]+)>", ir)
                print(" ", compare_panels, "register products", [t.decode() for t in target])
                shape = b"2, 1, 16" if compare_panels == "extension" else b"8, 3, 16"
                if shape not in target or tiles == target:
                    if compare_panels == "extension":
                        raise RuntimeError("Build the AVX-512 panel extension in docs/artifact.md first")
                    raise RuntimeError("This comparison needs AVX-512 and an eligible inline product")
            for x, y in zip(actual, custom(*args), strict=True):
                assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
            print("  identical buffer IR, decisions and output bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-panels", nargs="?", const="wide", choices=("wide", "extension"),
                        help="compare the wide inline policy or the optional AVX-512 extension in docs/artifact.md")
    options = parser.parse_args()
    for n in ((128, 135) if options.compare_panels else (128,)):
        check(n, options.compare_panels)
