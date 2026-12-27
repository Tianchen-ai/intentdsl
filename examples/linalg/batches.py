"""Projections with dense or compressed row storage."""
import intentdsl as I

from .._types import Element


@I.kernel(dtype_defaults={"Element": I.f16})
def head_projection(
    source: I.In[Element, ("B", "Q", "H", "I")],
    weight: I.In[Element, ("H", "O", "I")],
    output: I.Out[Element, ("B", "Q", "H", "O")],
):
    for b in I.parallel(source.dim(0)):
        for h in I.parallel(source.dim(2)):
            product = I.matmul(source[b, :, h, :], weight[h, :, :], transpose_rhs=True, acc=I.f32)
            output[b, :, h, :] = I.cast(product, Element)


@I.kernel
def _spmm(
    offsets: I.In[I.i32, ("R1",)], columns: I.In[I.i32, ("Z",)],
    values: I.In[I.f32, ("Z",)], dense: I.In[I.f32, ("K", "D")],
    output: I.Out[I.f32, ("R", "D")],
):
    for row in I.parallel(output.dim(0)):
        start = I.cast(offsets[row], I.index)
        end = I.cast(offsets[row + 1], I.index)
        total = I.zeros((dense.dim(1),), dtype=I.f32)
        for j in I.ordered(start, end):
            column = I.cast(columns[j], I.index)
            total = total + dense[column, :] * values[j]
        output[row, :] = total


@I.program
def csr_spmm(offsets, columns, values, dense):
    output = I.output(dense.dtype, (offsets.dim(0) - 1, dense.dim(1)))
    _spmm(offsets, columns, values, dense, output)
    return output
