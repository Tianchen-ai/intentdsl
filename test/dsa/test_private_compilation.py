"""CNCC intermediates must be private and safe for arbitrary parent names."""
import os
from pathlib import Path
import subprocess

import pytest


def test_cncc_in_dotted_tmpdir(tmp_path, monkeypatch):
    from intentdsl.runtime.bangc.cache import native

    parent = tmp_path / "experiment.s123"
    parent.mkdir()
    monkeypatch.chdir(parent)
    monkeypatch.setenv("TMPDIR", str(parent))
    monkeypatch.setenv("INTENT_CACHE_DIR", "local-cache")
    monkeypatch.setenv("NEUWARE_HOME", "test-sdk")
    cncc = Path("test-sdk/bin/cncc")
    cncc.parent.mkdir(parents=True)
    cncc.touch(mode=0o700)
    monkeypatch.setenv("INTENT_BANGC_CNCC", str(cncc))
    monkeypatch.setattr(native, "command_info", lambda path: {})

    def driver(args, *, cwd, env, **kwargs):
        assert Path(args[0]) == cncc.absolute()
        assert env["TMPDIR"] == "."
        assert cwd.parent == parent / "local-cache" / "bangc"
        assert (cwd / "kernel.mlu").read_text() == "// row"
        assert Path(args[args.index("-o") + 1]) == cwd / "kernel.so"
        return subprocess.CompletedProcess(args, 1, stderr="intentional driver stop")

    monkeypatch.setattr(native.subprocess, "run", driver)
    with pytest.raises(RuntimeError, match="intentional driver stop"):
        native.Native("// row", {"id": 0, "rows": 1, "width": 1, "pitch": 1, "bytes": 4}, [])
    assert Path.cwd() == parent and os.environ["TMPDIR"] == str(parent)
    assert not list((parent / "local-cache" / "bangc").glob("tmp.pid_*"))
