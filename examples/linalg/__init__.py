"""Linear algebra and contraction DSL operators."""

from .ops import *
from .layouts import *
from .mixing import balance_logits, mix_residual, normalize_mixes, projection_moments, split_projection_rms
from .factorizations import cholesky_right_looking, householder_qr
from .batches import csr_spmm, head_projection
from .streams import residual_projection, fuse_streams, mhc_pre
from .storage import (block_sparse_matmul, sparse_2to4_gemm, conv2d_nhwc,
                      deepgemm_fp8_2xacc, dequant_bf16_fp4_matmul)
from .pooling import max_pool2d, max_pool2d_with_indices, pool_positions, pool_values
