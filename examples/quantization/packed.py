"""Whole-record arithmetic. The projection workspace is shared by all output columns."""
import intentdsl as I


@I.kernel
def encode_blocks(values: I.In[I.f32, ("G", 256)], packed: I.Out[I.u8, ("G", 292)]):
    packed[:, :] = I.quantize(values[:, :], format=I.q8_k)


@I.kernel
def encode_extrema(values: I.In[I.f32, ("G", 256)], packed: I.Out[I.u8, ("G", 292)]):
    """Use the lower endpoint when both signed extrema have the same magnitude."""
    packed[:, :] = I.quantize(values[:, :], format=I.q8_k, tie_break="negative")


@I.kernel
def encode_rows(
    values: I.In[I.f32, ("M", "G", 256)],
    packed: I.Out[I.u8, ("M", "G", 292)],
):
    packed[:, :, :] = I.quantize(values[:, :, :], format=I.q8_k)


@I.kernel
def decode_rows(
    weights: I.In[I.u8, ("N", "G", 144)],
    values: I.Out[I.f32, ("N", "G", 256)],
):
    values[:, :, :] = I.dequantize(weights[:, :, :], format=I.q4_k)


@I.kernel
def record_product(
    weights: I.In[I.u8, ("N", "G", 144)],
    packed: I.In[I.u8, ("M", "G", 292)],
    out: I.Out[I.f32, ("M", "N")],
):
    out[:, :] = I.quantized_dot(weights[:, :, :], packed[:, :, :],
                                lhs_format=I.q4_k, rhs_format=I.q8_k, acc=I.f32)


@I.program
def project_rows(weights, values):
    I.require(weights.dim(1) == values.dim(1))
    packed = I.workspace(I.u8, (values.dim(0), values.dim(1), 292))
    result = I.output(I.f32, (values.dim(0), weights.dim(0)))
    encode_rows(values, packed)
    record_product(weights, packed, result)
    return result
