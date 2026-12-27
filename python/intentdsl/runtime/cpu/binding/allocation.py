"""PyTorch CPU output storage and page placement."""
import importlib.util
import math
import os
import shutil
import subprocess
import sys
import sysconfig
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _page_hint():
    import ctypes
    import mmap

    # Honor the host policy. In always/never mode there is no per-allocation
    # choice to make. No change to process, allocator or machine defaults.
    sysfs = Path("/sys/kernel/mm/transparent_hugepage")
    try:
        if "[madvise]" not in (sysfs / "enabled").read_text():
            return None
        size = int((sysfs / "hpage_pmd_size").read_text())
        if size < mmap.PAGESIZE or size % mmap.PAGESIZE:
            return None
        fn = ctypes.CDLL(None).madvise
        fn.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        fn.restype = ctypes.c_int
        return size, fn, mmap.MADV_HUGEPAGE
    except (AttributeError, OSError, ValueError):
        return None


@lru_cache(maxsize=1)
def _storage_module():
    """Optional PyTorch ABI bridge. Its cold build is part of first use."""
    import torch
    from intentdsl.runtime.cpu.cache.files import build_directory

    if sys.platform != "linux" or os.environ.get("INTENT_CPU_OUTPUT_CACHE") == "0":
        return None
    cxx = shutil.which("c++")
    if not cxx or not hasattr(torch._C, "_GLIBCXX_USE_CXX11_ABI"):
        return None
    root = Path(torch.__file__).parent
    source = Path(__file__).with_name("storage.cpp")
    py_include = sysconfig.get_path("include")
    if not py_include or not source.is_file() or not (root / "include/torch/csrc/Storage.h").is_file():
        return None
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    name = "_intent_cpu_storage"

    def build(stage):
        subprocess.run([
            cxx, "-std=c++20", "-shared", "-fPIC", "-fvisibility=hidden", "-O1",
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}", f"-I{py_include}", f"-I{root / 'include'}",
            str(source), f"-L{root / 'lib'}", "-ltorch_python", "-lc10",
            "-o", str(stage / (name + ".so")),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    try:
        path, _ = build_directory("cpu", [
            cxx, sysconfig.get_config_var("SOABI"), str(root), torch.__version__,
            torch.version.git_version, abi, source.read_text(),
        ], build)
        spec = importlib.util.spec_from_file_location(name, path / (name + ".so"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except (OSError, subprocess.CalledProcessError, ImportError):
        # A wheel without matching development headers can still run
        # all CPU kernels with the regular PyTorch allocation path.
        return None


def _allocate(shape, dtype, device):
    import torch

    n = math.prod(shape) * getattr(dtype, "itemsize", 0)
    if ((8 << 20) <= n <= (128 << 20) and device is not None and torch.device(device).type == "cpu"
            and not torch.are_deterministic_algorithms_enabled()):
        module = _storage_module()
        if module is not None:
            out = torch.empty(0, dtype=dtype, device=device)
            if type(out) is torch.Tensor and out.device.type == "cpu":
                storage = module.reserve(n)
                if storage is not None:
                    return out.set_(storage, 0, shape)
    return torch.empty(shape, dtype=dtype, device=device)


def empty_output(shape, *, dtype, device):
    import torch

    out = _allocate(shape, dtype, device)
    if type(out) is not torch.Tensor or out.device.type != "cpu" or out.nbytes < 1 << 20:
        return out
    hint = _page_hint()
    if hint is not None:
        size, advise, flag = hint
        # Restrict the advisory range to complete huge pages strictly
        # owned by this allocation. Never include a neighboring object,
        # the allocator's header or the padding of a storage view.
        ptr = out.data_ptr()
        start = (ptr + size - 1) // size * size
        end = (ptr + out.nbytes) // size * size
        if end > start:
            # An unsupported mapping remains an ordinary, valid tensor.
            advise(start, end - start, flag)
    return out
