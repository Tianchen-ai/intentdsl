"""Rank-one contractions and explicit transposed storage."""

import intentdsl as I


@I.kernel
def vector_dot(lhs: I.In[I.f32, ("K",)], rhs: I.In[I.f32, ("K",)], output: I.Out[I.f32, (1,)]):
    k = I.domain(0, lhs.shape[0])
    output[0] = I.contract(lhs[k], rhs[k], acc=I.f32, axes=((0,), (0,)))


@I.kernel
def vector_matrix(vector: I.In[I.f32, ("K",)], matrix: I.In[I.f32, ("K", "N")], output: I.Out[I.f32, ("N",)]):
    k = I.domain(0, matrix.shape[0])
    n = I.domain(0, matrix.shape[1])
    output[n] = I.contract(vector[k], matrix[k, n], acc=I.f32, axes=((0,), (0,)))


@I.kernel
def matrix_vector(matrix: I.In[I.f32, ("M", "K")], vector: I.In[I.f32, ("K",)], output: I.Out[I.f32, ("M",)]):
    m = I.domain(0, matrix.shape[0])
    k = I.domain(0, matrix.shape[1])
    output[m] = I.contract(matrix[m, k], vector[k], acc=I.f32, axes=((1,), (0,)))


@I.kernel
def vector_outer(lhs: I.In[I.f32, ("M",)], rhs: I.In[I.f32, ("N",)], output: I.Out[I.f32, ("M", "N")]):
    m = I.domain(0, lhs.shape[0])
    n = I.domain(0, rhs.shape[0])
    output[m, n] = I.contract(lhs[m], rhs[n], axes=((), ()))


@I.kernel
def gated_dual_gemm(
    x: I.In[I.f16, ("M", "K")],
    gate_weight: I.In[I.f16, ("K", "N")],
    value_weight: I.In[I.f16, ("K", "N")],
    output: I.Out[I.f16, ("M", "N")],
):
    gate = I.matmul(x[:, :], gate_weight[:, :], acc=I.f32)
    value = I.matmul(x[:, :], value_weight[:, :], acc=I.f32)
    output[:, :] = I.cast(I.maximum(gate, 0.0) * value, I.f16)


@I.kernel
def batched_gemm_nt(
    a: I.In[I.bf16, ("B", "M", "K")], b: I.In[I.bf16, ("B", "N", "K")], c: I.Out[I.bf16, ("B", "M", "N")]
):
    result = I.matmul(a[:, :, :], b[:, :, :], transpose_lhs=False, transpose_rhs=True, acc=I.f32)
    c[:, :, :] = I.cast(result, I.bf16)


@I.kernel
def batched_gemm_tn(
    a: I.In[I.bf16, ("B", "K", "M")], b: I.In[I.bf16, ("B", "K", "N")], c: I.Out[I.bf16, ("B", "M", "N")]
):
    result = I.matmul(a[:, :, :], b[:, :, :], transpose_lhs=True, transpose_rhs=False, acc=I.f32)
    c[:, :, :] = I.cast(result, I.bf16)


@I.kernel
def batched_gemm_tt(
    a: I.In[I.bf16, ("B", "K", "M")], b: I.In[I.bf16, ("B", "N", "K")], c: I.Out[I.bf16, ("B", "M", "N")]
):
    result = I.matmul(a[:, :, :], b[:, :, :], transpose_lhs=True, transpose_rhs=True, acc=I.f32)
    c[:, :, :] = I.cast(result, I.bf16)
