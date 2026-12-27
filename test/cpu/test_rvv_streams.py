"""Admit complete local streams only with the matching effects and math contract."""
import math

import pytest

import intentdsl as I
from examples import rms_norm, rms_norm_unweighted, shifted_exp_and_mass
from rvv_support import vector_options


@I.kernel
def exact_pair(x: I.In[I.f32, ("M", "N")], y: I.Out[I.f32, ("M", "N")],
               z: I.Out[I.f32, ("M",)], bias: I.f32):
    for r in I.parallel(x.dim(0)):
        u = I.exp(x[r, :] - bias)
        y[r, :] = u
        z[r] = I.sum(u, axis=0)


def lower(kernel, shapes, *, overlap=False, stride=1, **options):
    args = []
    for i, shape in enumerate(shapes):
        if shape is None:
            args.append(None)
            continue
        strides = [math.prod(shape[j+1:]) * stride for j in range(len(shape))]
        args.append(dict(shape=shape, strides=strides, alias_group=0 if overlap else i))
    bound = options.pop("bound", False)
    config = vector_options(arguments=args, **options)
    with I.Compiler(configuration={"exits": {"rvv": {"options": config}}}) as compiler:
        dims = dict(M=shapes[0][0], N=shapes[0][1]) if bound else {}
        if bound and kernel is rms_norm:
            dims["*M"] = (dims.pop("M"),)
        source = I.canonical_ir(kernel, dimensions=dims)
        return compiler.compile(source, exit="rvv", through="rvv@realized", text=True)


@pytest.mark.parametrize("width", (1024, 4096, 8192))
def test_exp_store_and_merge(width):
    shapes = [(17, width), (17, width), (17,), None]
    op = b"rvv_host.task_row_exp_sum"
    assert op in lower(shifted_exp_and_mass, shapes)
    assert op in lower(shifted_exp_and_mass, shapes, bound=True)
    assert op not in lower(shifted_exp_and_mass, shapes, row_streams=False)
    assert op not in lower(shifted_exp_and_mass, shapes, overlap=True)
    assert op not in lower(exact_pair, shapes)


@pytest.mark.parametrize("weighted", (False, True))
def test_vector_norm_and_weighted_store(weighted):
    source = (31, 4096)
    shape = [source] + ([(4096,)] if weighted else []) + [source, None, None]
    kernel = rms_norm if weighted else rms_norm_unweighted
    ir = lower(kernel, shape, bound=True)
    assert b"rvv_host.task_row_squares" in ir
    assert b"rvv_host.task_row_scale" in ir
    assert b"rvv_host.task_row_scale" not in lower(kernel, shape, overlap=True)
    assert b"rvv_host.task_row_scale" not in lower(kernel, shape, stride=2)
