"""Vector and scalar comparisons must handle every IEEE class in one strip."""
import ctypes as ct
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

import intentdsl as I


DRIVER = r"""
#include <bang.h>
#include <cnrt.h>
#include <math.h>
#include "predicates.mlu"

__mlu_global__ void compare(const float *x, const float *y, int *out, int n) {
  __nram__ float lanes[4096], bound[4096];
  __nram__ int scratch[4096], result[4096];
  __memcpy(lanes, x, 4096 * sizeof(float), GDRAM2NRAM);
  __sync_io();
  for (int r = taskId; r < n; r += taskDim) {
    __bang_write_value(bound, 4096, y[r]);
    for (int p = 1; p <= 7; ++p) {
      vec_cmpf_mask_vs(result, scratch, lanes, y[r], 4096, p);
      __sync_compute();
      __memcpy(out + ((r * 14 + p - 1) * 4096), result, 4096 * sizeof(int), NRAM2GDRAM);
      __sync_io();
      vec_cmpf_mask_vv(result, scratch, lanes, bound, 4096, p);
      __sync_compute();
      __memcpy(out + ((r * 14 + p + 6) * 4096), result, 4096 * sizeof(int), NRAM2GDRAM);
      __sync_io();
    }
  }
}
extern "C" int launch(const float *x, const float *y, int *out, int n, void *queue) {
  cnrtDim3_t dims = {16, 1, 1};
  compare<<<dims, cnrtFuncTypeBlock, (cnrtQueue_t)queue>>>(x, y, out, n);
  return (int)cnrtGetLastError();
}
"""


def test_mixed_sign_and_ordered_or_unordered_comparisons(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_mlu")
    sdk = Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware"))
    compiler = os.environ.get("INTENT_BANGC_CNCC", sdk / "bin/cncc")
    includes = Path(I.__file__).resolve().parent / "runtime/bangc/kernels"
    src = tmp_path / "compare.mlu"
    src.write_text(DRIVER)
    lib = tmp_path / "compare.so"
    subprocess.run([compiler, "--bang-mlu-arch=mtp_372", "-O2", "-shared", "-fPIC",
                    "-I", includes, src, "-o", lib, "-lcnrt"], check=True)
    launch = ct.CDLL(str(lib)).launch
    launch.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    launch.restype = ct.c_int
    rng = np.random.default_rng(22037)
    codes = np.array([0, 1, 2, 0x007fffff, 0x00800000, 0x00800001,
                      0x3f7fffff, 0x3f800000, 0x3f800001, 0x7f7fffff,
                      0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff], dtype="u4")
    x = rng.integers(0, 1 << 32, 4096, dtype="u4")
    x[:len(codes)] = codes
    x[len(codes):2*len(codes)] = codes ^ np.uint32(0x80000000)
    x[-3:] = 0  # padding of an incomplete wide strip
    x = x.view("f")
    y = x[:128].copy()
    # Preserve signaling NaNs and subnormals through the host/device copy.
    lhs, rhs = [torch.from_numpy(t.view("i4")).to("mlu") for t in (x, y)]
    dst = torch.empty((len(y), 2, 7, len(x)), dtype=torch.int32, device="mlu")
    queue = torch.mlu.current_stream().mlu_stream
    assert launch(lhs.data_ptr(), rhs.data_ptr(), dst.data_ptr(), len(y), queue) == 0
    b = y[:, None]
    with np.errstate(invalid="ignore"):
        expected = np.stack([x == b, x > b, x >= b, x < b, x <= b,
                             (x != b) & ~np.isnan(x) & ~np.isnan(b), x != b], axis=1)
    both = dst.cpu().numpy()
    for arm in range(2):
        np.testing.assert_array_equal(both[:, arm], -expected.astype("i4"))
