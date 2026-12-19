import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
import sys

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from scenario_projection import project
from rig_control.agent_plan import plan
from rig_control.manager.errors import ManagerError


def record(model, score=None, slots=0):
    return dict(model=model, evidence_id=model + str(slots), evidence_sha256="a"*64,
                profile="*" if score is not None else "default", status="qualified",
                task="code_analysis" if score is not None else "recall",
                comparison_group="repo1" if score is not None else None,
                score=score, slots=slots, gpu_name="GPU" if slots else None,
                context_per_slot=16384 if slots else 0, verified_input_tokens=8000 if slots else 0,
                layout="single_gpu" if slots else "model_only")


def catalog(*rows):
    models = {r["model"]: dict(status="active", profiles={"default": {}}) for r in rows}
    return dict(source_sha256="current", agent_scenarios=project(
        {"scenario_library": {"schema": "model-scenarios/1", "rows": list(rows)}}, models))


@pytest.fixture
def manager():
    async def fit(model, **opts):
        return dict(ctx=opts["ctx"], parallel=opts["parallel"], per_slot_ctx=opts["ctx"]//opts["parallel"],
                    gpus=[0], fits=True, source_sha256="current", registry_profile="default", runtime_backend="cuda")
    return SimpleNamespace(fit_model=AsyncMock(side_effect=fit), observe=AsyncMock(return_value={
        "mode": "idle", "guard": {"fresh": True, "loads_admitted": True},
        "gpu_scan": {"ok": True, "cards": [{"name": "GPU", "index": 0,
                     "identity_stable": True, "runtime_backends": ["cuda"]}]}}))


def run(manager, data, **kw):
    return asyncio.run(plan(manager, data, {"task": "code_analysis", "agents": 6,
                                           "context_tokens": 16384, **kw}))


def test_score_does_not_create_capacity(manager):
    data = catalog(record("best", .9), record("other", .6), record("other", slots=8),
                   record("best", slots=4), record("unscored", slots=8))
    choice = run(manager, data)["recommendation"]
    assert choice["model"] == "other" and choice["total_context"] == 131072
    assert run(manager, data, agents=4)["recommendation"]["model"] == "best"
    assert run(manager, data, input_tokens=8001)["recommendation"] is None
    assert run(manager, data, model="best")["recommendation"] is None
    assert run(manager, data, agents=9)["recommendation"] is None
    assert run(manager, data, task="unmeasured")["recommendation"] is None


def test_no_stale_or_unavailable_capacity(manager):
    data = catalog(record("m", .9), record("m", slots=8))
    obs = manager.observe.return_value
    obs["guard"]["fresh"] = False
    assert run(manager, data)["recommendation"] is None
    manager.fit_model.assert_not_called()
    obs["guard"]["fresh"] = True
    obs["gpu_scan"]["cards"][0]["name"] = "different"
    assert run(manager, data)["recommendation"] is None
    data["source_sha256"] = "stale"
    with pytest.raises(ManagerError):
        run(manager, data)


def test_ignore_failures_and_never_mix_comparison_groups(manager):
    data = catalog(record("m", .9), dict(record("m", slots=8), status="failed"))
    assert run(manager, data)["recommendation"] is None
    data = catalog(record("m", .9), dict(record("b", .8), comparison_group="another"))
    assert run(manager, data)["reason"] == "choose_comparison_group"
    with pytest.raises(ValueError):
        run(manager, data, agents=True)
    with pytest.raises(ValueError):
        run(manager, data, extra_args=["--parallel", "9"])


@pytest.mark.parametrize("change", [dict(score=True), dict(score=float("nan")), dict(argv=[]),
                                   dict(slots=1), dict(evidence_sha256="bad")])
def test_invalid_projections(change):
    with pytest.raises(ValueError):
        catalog(dict(record("m", .4), **change))


def test_review_requires_success_and_wide_capacity(manager):
    zero = dict(record("zero", 0), task="repository_review")
    score = dict(record("reviewer", .625), task="repository_review")
    capacity = dict(record("reviewer", slots=8), context_per_slot=65536)
    rejected = run(manager, catalog(zero, dict(capacity, model="zero")), task="repository_review")
    assert rejected["recommendation"] is None
    assert rejected["excluded"] == [{"model": "zero", "reason": "no_successful_tasks"}]
    assert run(manager, catalog(score, record("reviewer", slots=8)), task="repository_review")["recommendation"] is None
    manager.fit_model.assert_not_called()
    result = run(manager, catalog(score, capacity), task="repository_review")
    assert result["recommendation"]["context_per_slot"] == 65536
