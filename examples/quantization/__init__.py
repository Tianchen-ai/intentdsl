"""Quantized contraction DSL operators."""

from .ops import *
from .low_precision import fp8_e5m2_matmul, nvfp4_quantize
from .projections import bitnet_int2_matmul, quantized_gemm, w4a8_packed_matmul, weight_only_int4_matmul
from .packed import decode_rows, encode_blocks, encode_extrema, encode_rows, project_rows, record_product
from .records import (
    linear, rms_norm_unweighted, shifted_exp_and_mass, q8_quantize,
    q4_dequantize, q4_projection_batched, q4_dot,
)
