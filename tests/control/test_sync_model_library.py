"""Focused checks for the benchmarking to Manager import report."""

from __future__ import annotations

import importlib.util
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
spec = importlib.util.spec_from_file_location(
    "sync_model_library", Path(__file__).resolve().parents[2] / "shared/scripts" / "sync_model_library.py")
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)


def write_export(root: Path, recipes: dict | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "gpu-rig-model-library/2",
               "registry": {"models": {"model-a": {"profiles": {}}}}, "resolved_profiles": {"model-a": {}},
               "load_recipes": {"schema_version": 1, "recipes": recipes or {}}}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=True).encode()).hexdigest()
    path = root / "model_library_export.json"
    path.write_text(json.dumps({"source_sha256": digest, **payload}))
    return path


def test_recipe_handoff_is_evidence_linked_and_not_executable(tmp_path):
    root = tmp_path / "benchmarking"
    recipe = {"model": "model-a", "status": "research", "procedure": "private_kv_v1",
              "placement": {"weights": ["gpu0"], "chat_state": ["gpu_workers"]},
              "evidence": ["results/runtime_experiments/case/README.md"]}
    write_export(root, {"case_v1": recipe})
    assert sync.gen.load_recipes(sync.gen.load_export(root), {"models": {"model-a": {}}})["recipes"]["case_v1"] == recipe

    recipe["status"] = "manager_ready"
    write_export(root, {"case_v1": recipe})
    import pytest
    with pytest.raises(ValueError, match="Manager execution requires"):
        sync.gen.load_recipes(sync.gen.load_export(root), {"models": {"model-a": {}}})

    recipe["status"] = "validated"
    recipe["evidence"] = ["../outside.md"]
    write_export(root, {"case_v1": recipe})
    with pytest.raises(ValueError, match="missing or invalid evidence"):
        sync.gen.load_recipes(sync.gen.load_export(root), {"models": {"model-a": {}}})


def test_export_hash_tampering_is_rejected(tmp_path):
    path = write_export(tmp_path)
    doc = json.loads(path.read_text())
    doc["registry"]["models"]["extra"] = {}
    path.write_text(json.dumps(doc))
    import pytest
    with pytest.raises(ValueError, match="hash mismatch"):
        sync.gen.load_export(tmp_path)


def test_reject_old_contract(tmp_path):
    import pytest
    path = write_export(tmp_path)
    path.write_text(path.read_text().replace("gpu-rig-model-library/2", "gpu-rig-model-library/1"))
    with pytest.raises(ValueError, match="unsupported"):
        sync.gen.load_export(tmp_path)


def test_roles_require_active_reviewed_profiles():
    import pytest
    policy = {"agent_role_order": {"coding": ["worker"], "research": []}, "roles": {"worker": {"model": "m", "profile": "default", "good_for": ["coding"]}}}
    entry = {"status": "active", "profiles": {"default": {}}}
    registry = {"models": {"m": entry}}
    sync.gen.validate_policy(policy, registry)
    for field, value in (("status", "archived"), ("in_testing", True), ("profiles", {})):
        with pytest.raises(ValueError, match="role worker"):
            sync.gen.validate_policy(policy, {"models": {"m": {**entry, field: value}}})


def test_controller_and_rig_share_exact_profiles():
    digest = sync.verify_local_snapshot()
    controller = sync.read_json(sync.gen.CATALOG_PATH)
    rig = sync.read_json(sync.SNAPSHOT)
    assert controller["summary"]["source_sha256"] == digest
    assert controller["subagent_catalog"] == rig["subagent_catalog"]
    assert set(controller["models"]) == set(rig["registry"]["models"])
    for mid, entry in rig["registry"]["models"].items():
        profiles = controller["models"][mid]["profiles"]
        assert set(profiles) == set(entry["profiles"])
        for name, row in entry["profiles"].items():
            assert profiles[name] == {k: v for k, v in row.items()
                                      if k not in ("model", "profile", "status", "gguf_path")}


def test_failed_replacement_restores_previous_documents(tmp_path, monkeypatch):
    import pytest
    a, b = tmp_path / "first", tmp_path / "second"
    a.write_text("a")
    b.write_text("b")
    replace = sync.os.replace

    def fail_second(src, dst):
        if dst == b:
            raise OSError("replace failed")
        replace(src, dst)

    monkeypatch.setattr(sync.os, "replace", fail_second)
    with pytest.raises(OSError, match="replace failed"):
        sync.write_files({a: {}, b: {}})
    assert (a.read_text(), b.read_text()) == ("a", "b")
