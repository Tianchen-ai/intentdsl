"""The walkthrough is a host-only example of compilation and composition."""
import json
from pathlib import Path

import pytest

from examples import check_summary, trace_fold


def test_summary_example():
    check_summary.main()


@pytest.mark.parametrize("target", list(trace_fold.PROFILES))
def test_inspect_interval_mass(target, tmp_path):
    trace_fold.lower(target, trace_fold.interval_mass, 5, 257, tmp_path)
    ir = (tmp_path / "kir@canonical.mlir").read_text()
    assert "kir.region_fold" in ir and "examples/attention/" in ir
    assert str(Path(trace_fold.__file__).resolve().parent) not in ir
    for stage in trace_fold.STAGES[target]:
        assert (tmp_path / (stage + ".mlir")).stat().st_size > 0
    assert (tmp_path / ("kernel." + trace_fold.EXT[target])).stat().st_size > 0
    report = json.loads((tmp_path / "plan.json").read_text())
    assert report["target"] == target and report["outputs"] == 5
    assert report["decisions"]
