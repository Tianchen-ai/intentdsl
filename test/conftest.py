"""Shared pytest configuration for Intent compiler tests."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# These existing integration tests check measured winners and their persistence.
_TUNING_TESTS = {
    "test_triton_tuner",
    "test_disk_cache_no_recompile_or_reautotune",
    "test_autotune_trials_flush_l2_outside_events",
}


@pytest.fixture(autouse=True)
def tuning_mode(request, monkeypatch):
    measured = (getattr(request.node, "originalname", None) in _TUNING_TESTS
                or request.node.get_closest_marker("autotune"))
    if measured:
        monkeypatch.setenv("INTENT_AUTOTUNE", "1")
    elif "INTENT_AUTOTUNE" not in os.environ:
        monkeypatch.setenv("INTENT_AUTOTUNE", "0")


def resolve_compiler_library() -> str:
    env_lib = os.environ.get("INTENTDSL_LIBRARY")
    if env_lib:
        return env_lib
    try:
        import intentdsl

        return str(intentdsl.library_path())
    except Exception:
        pytest.skip("requires an installed IntentDSL compiler or INTENTDSL_LIBRARY")


@pytest.fixture(scope="session")
def has_brgemm():
    """A requested target flag cannot supply a missing compiler extension."""
    from intentdsl.native import Compiler

    with Compiler(resolve_compiler_library()) as cc:
        return cc.doctor("mojo")["backends"]["mojo"]["dependencies"]["onednn"]["available"]


@pytest.fixture(scope="session")
def require_brgemm(has_brgemm):
    if not has_brgemm:
        pytest.skip("requires the optional oneDNN BRGeMM extension")


@pytest.fixture(params=["mojo", "rvv", "triton", "cutile", "bangc"])
def native_arrays(request):
    """Run the same array program on each available native exit."""
    import intentdsl as I
    from rvv_support import require_backend

    target = request.param
    if target in ("mojo", "rvv"):
        require_backend(target)
        return lambda op, *xs, outputs=None: I.jit(op, backend=target, tuning=False)(
            *xs, outputs=outputs)
    torch = pytest.importorskip("torch")
    if target == "bangc":
        pytest.importorskip("torch_mlu")
        device = "mlu"
    else:
        require_backend(target)
        device = "cuda"
    if not getattr(torch, device).is_available():
        pytest.skip(f"{device} device required")

    def run(op, *xs, outputs=None):
        args = tuple(torch.from_numpy(a).to(device) for a in xs)
        if outputs is not None:
            outputs = tuple(torch.from_numpy(a).to(device) for a in outputs)
        out = I.jit(op, backend=target, tuning=False)(*args, outputs=outputs)
        if isinstance(out, tuple):
            return tuple(v.cpu().numpy() for v in out)
        return out.cpu().numpy()
    return run
