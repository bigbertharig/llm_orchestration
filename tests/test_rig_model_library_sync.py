from pathlib import Path
import importlib.util


PATH = Path(__file__).resolve().parents[1] / "shared/scripts/sync_model_library.py"
SPEC = importlib.util.spec_from_file_location("sync_model_library", PATH)
sync_model_library = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(sync_model_library)


def test_blocked_models_must_stay_out_of_routine_admission():
    import pytest
    entry = {"status": "active", "loading_stage": {"state": "blocked"}}
    registry = {"models": {"demo": entry}}
    with pytest.raises(ValueError, match="blocked model"):
        sync_model_library.check_admission(registry)
    entry["in_testing"] = True
    sync_model_library.check_admission(registry)


def snapshot(updated):
    return {"registry": {"updated": updated}}


def test_unattended_import_detects_an_older_registry():
    assert sync_model_library.would_downgrade_registry(
        snapshot("2026-12-08"), snapshot("2026-11-06"))


def test_equal_newer_or_unversioned_registry_is_not_a_downgrade():
    current = snapshot("2026-12-08")
    assert not sync_model_library.would_downgrade_registry(current, snapshot("2026-12-08"))
    assert not sync_model_library.would_downgrade_registry(current, snapshot("2026-12-09"))
    assert not sync_model_library.would_downgrade_registry(current, snapshot("unknown"))
