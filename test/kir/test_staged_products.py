import json

import pytest

import intentdsl as I
from compiler_profiles import target_options
from producer_cases import centered_activation, residual_product, reduce_only


def plan(d, slots, limit=8192):
    with I.Compiler() as compiler:
        return compiler.plan_program([I.canonical_ir(d).decode()], [slots], limit,
                                     transform="reuse-product")


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_shared_producer_and_consumer_are_ordinary_kir(target):
    result = plan(centered_activation, ["x", "w", "bias", "scale", "dest"])
    assert result["depth"] == 96
    assert result["temporary"]["dims"] == [64, 256]
    assert [m["slots"] for m in result["members"]] == [[0, 1, 2, 5], [3, 4, 5]]
    producer, consumer = result["members"]
    assert '"kir.reduce"' not in producer["source"]
    assert '"kir.tensor_contract"' not in consumer["source"]
    assert '"kir.reduce"' in consumer["source"]
    from math import prod
    for i, member in enumerate(result["members"]):
        args = [dict(shape=a["dims"], alias_group=j, strides=[
            prod(a["dims"][k+1:]) for k in range(len(a["dims"]))])
            for j, a in enumerate(member["arguments"])]
        opts = dict(target_options(target), arguments=args)
        with I.Compiler(configuration={"exits": {target: {"options": opts}}}) as c:
            code = json.loads(c.compile(member["source"], exit=target))["source"]
        token = "tl.dot(" if target == "triton" else "ct.mma("
        assert (token in code) == (i == 0)


def test_no_cut_for_one_use_alias_or_resident_fragment():
    assert not plan(reduce_only, ["x", "w", "dest"])
    assert not plan(residual_product, ["x", "w", "x"])
    assert not plan(residual_product, ["x", "w", "dest"], 16384)
    assert plan(residual_product, ["x", "w", "dest"])["elements"] == 16384


def test_carry_and_in_place_effects_are_not_repartitioned():
    @I.kernel
    def update(x: I.InOut[I.f32, (128, 128)], w: I.In[I.f32, (128, 128)]):
        for iteration in I.ordered(2):
            u = I.matmul(x, w, acc=I.f32)
            x[:, :] = u + I.sum(u, axis=1, keepdims=True, acc=I.f32)

    assert not plan(update, ["state", "weights"])


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_private_whole_write_can_forward_but_history_must_survive(target):
    from compiler_profiles import specialize
    from producer_cases import private_scale, private_snapshot
    for case, n in ((private_scale, 64), (private_snapshot, 32)):
        compiler, root = specialize(target, case, [(n, n)] * 3)
        with compiler:
            ir = compiler.compile(root, exit=target, through="block@panels", text=True)
            assert ir.count(b'"kir.buffer"') == (2 if case is private_scale else 0)
            payload = json.loads(compiler.compile(root, exit=target))
        if case is private_scale:
            assert payload["owner_scratch"]["shape"] == [2 * n * n]
            assert ("tl.dot(" if target == "triton" else "ct.mma(") in payload["source"]
        else:
            assert not payload.get("owner_scratch")
            assert payload["grid"][0] > 1


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_sliced_producers_feed_a_resident_weighted_product(target):
    from compiler_profiles import specialize
    from producer_cases import weighted_gram
    compiler, root = specialize(target, weighted_gram, [(16, 32), (16, 16)])
    strict = root.replace(b"kir.structured", b"kir.strict_numerics, kir.structured")
    with compiler:
        normal = json.loads(compiler.compile(root, exit=target))
        assert normal["owner_scratch"]["shape"][0] >= 16 * 32 + 32
        op = "tl.dot(" if target == "triton" else "ct.mma("
        assert normal["source"].count(op) == 1
        if target == "triton":
            assert "input_precision='ieee'" in normal["source"]
        assert op not in json.loads(compiler.compile(strict, exit=target))["source"]


def test_product_input_cut_needs_full_definition_and_separate_output():
    from producer_cases import formed_table_product, formed_table_gram

    for kernel, names in ((formed_table_product, ["x", "w", "y"]), (formed_table_gram, ["x", "y"])):
        result = plan(kernel, names)
        assert result["transform"] == "materialize-parallel-input"
        assert result["elements"] == 128 * 96
        assert result["depth"] == 96
        producer, consumer = result["members"]
        assert producer["slots"] == [0, len(names)]
        assert consumer["slots"] == list(range(1, len(names)+1))
        assert '"kir.forall"' in producer["source"]
        assert '"kir.tensor_contract"' in consumer["source"]
        assert not any('"kir.buffer"' in m["source"] for m in result["members"])
        assert not plan(kernel, names, 128*96)
        assert not plan(kernel, names[:-1]+["x"])

    @I.kernel
    def incomplete(x: I.In[I.f32, (128, 96)], y: I.Out[I.f32, (128, 128)]):
        w = I.buffer((128, 96), I.f32, init=0.)
        for p in I.parallel(128*95):
            w[p // 95, p % 95] = x[p // 95, p % 95]
        y[:] = I.matmul(w, w, transpose_rhs=True, acc=I.f32)

    @I.kernel
    def observed(x: I.In[I.f32, (128, 96)], y: I.Out[I.f32, (128, 128)]):
        w = I.buffer((128, 96), I.f32, init=2.)
        for p in I.parallel(128*96):
            i = p // 96
            j = p % 96
            w[i, j] = w[i, j] + x[i, j]
        y[:] = I.matmul(w, w, transpose_rhs=True, acc=I.f32)

    for kernel in (incomplete, observed):
        assert not plan(kernel, ["x","y"])
