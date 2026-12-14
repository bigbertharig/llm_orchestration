"""Checks use synthetic telemetry. No GPU, checkout mutation or network required."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rig_preflight as preflight

CARD = dict(id="nvidia:fixture", memory_total_bytes=1024, memory_used_bytes=256)


def test_mixed_inventory():
    data = dict(schema="accelerator-telemetry/1", devices=[CARD, dict(CARD, id="amd:fixture")])
    assert preflight.inventory(data) == data


@pytest.mark.parametrize("devices", [
    [], [CARD, CARD], [dict(CARD, id="")], [dict(CARD, memory_used_bytes=1025)],
    [dict(CARD, memory_used_bytes=False)], [dict(CARD, memory_total_bytes=None)],
])
def test_invalid_inventory(devices):
    with pytest.raises(ValueError):
        preflight.inventory(dict(schema="accelerator-telemetry/1", devices=devices))


def test_no_overwrite(tmp_path, monkeypatch):
    receipt = tmp_path / "prior.json"
    receipt.write_text("keep")
    monkeypatch.setattr(preflight, "checkout", lambda *_: "fixture")
    monkeypatch.setattr(sys, "argv", ["rig_preflight", "--output", str(receipt)])
    with pytest.raises(SystemExit):
        preflight.main()
    assert receipt.read_text() == "keep"


def test_no_other_checkout_needed(monkeypatch, capsys):
    import json
    monkeypatch.setattr(preflight, "checkout", lambda root, files: "fixture")
    monkeypatch.setattr(sys, "argv", ["rig_preflight", "--inventory"])
    monkeypatch.setattr(preflight.accelerator_telemetry, "snapshot",
                        lambda selection: dict(schema="accelerator-telemetry/1", devices=[CARD]))
    assert preflight.main() == 0
    data = json.loads(capsys.readouterr().out)
    assert data["authorized"] is False and data["llm_orchestration"] == "fixture"
    assert "benchmarking" not in data


def test_unavailable_lifecycle(monkeypatch, capsys):
    from types import SimpleNamespace
    monkeypatch.setattr(preflight, "checkout", lambda *_: "fixture")
    monkeypatch.setattr(sys, "argv", ["rig_preflight", "--runtime"])
    monkeypatch.setattr(preflight.subprocess, "run", lambda *_args, **_kw: SimpleNamespace(returncode=1))
    assert preflight.main() == 1
    assert "Lifecycle CLI unavailable" in capsys.readouterr().out
