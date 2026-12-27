import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools.review_runtime import HASHES, review
from rig_control.manager import fit

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("engine,phase", [("magnitude", "trial"), ("custom", "trial"), ("strata", "9C")])
def test_candidate_is_never_a_launch(engine, phase):
    data = dict(schema="runtime-evidence/1", model="m", run_id="r1", engine=engine,
                phase=phase, points=[[4000, 1, 2]], **dict.fromkeys(HASHES, "a" * 64))
    models = {"m": {"loading_stage": {"state": "blocked"}}}
    result = review(json.dumps(data).encode(), models)
    assert result["decision"] == "review_required" and result["executable"] is False
    assert result["loading_state"] == "blocked"
    for change in ({"command": "run"}, {"points": []}, {"model": "unknown"},
                   {"points": [[1, True, 1]]}, {"build_sha256": "short"}, {"points": data["points"] * 2}):
        with pytest.raises(ValueError):
            review(json.dumps({**data, **change}).encode(), models)


@pytest.mark.parametrize("code,status", [(0, "PASS"), (3, "FAIL"), (130, "CANCELLED")])
def test_completion_is_owned_by_wrapper(tmp_path, code, status):
    dest = tmp_path / "completion.json"
    env = dict(os.environ, TASK_COMPLETION_FILE=str(dest), TASK_COMPLETION_PARENT_PID=str(os.getpid()))
    cmd = [sys.executable, str(ROOT / "scripts/run_watched.py"), sys.executable, "-c",
           f"import os,sys; assert 'TASK_COMPLETION_FILE' not in os.environ; sys.exit({code})"]
    assert subprocess.run(cmd, env=env).returncode == code
    assert json.loads(dest.read_bytes()) == dict(schema="task-completion/1", status=status, exit_code=code)


def test_depth_growth_ignores_different_images(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(fit, "_current_image", lambda: "new")
    rows = [dict(source="m", card_sizes=[6000], runtime_image=image, growth_mb=[growth])
            for image, growth in [("old", 1000), ("new", 100)]]
    monkeypatch.setattr(fit.observations, "rows", lambda kind: rows)
    assert fit.growth_margin_mb(SimpleNamespace(source="m"), [{"total_mb": 6000}]) == 400


def test_only_matching_ordinary_oom_limits_fit(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(fit, "_current_image", lambda: "new")
    default = dict(source="m", ubatch=1, oom=True, card_sizes=[6000], planned_ctx=8192)
    rows = [dict(default, placement="strata"), dict(default, runtime_image="old"),
            dict(default, runtime_backend="vulkan")]
    monkeypatch.setattr(fit.observations, "rows", lambda kind: rows if kind == "load_failed" else [])
    shape = SimpleNamespace(source="m")
    assert fit.failed_ceiling(shape, 1, [6000]) is None
    rows.append(dict(default, runtime_image="new"))
    assert fit.failed_ceiling(shape, 1, [6000]) == 8192
