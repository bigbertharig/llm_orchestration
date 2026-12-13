from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from accelerator_policy import inventory_generation
from placement_screen import screen

CARDS = [dict(index=i, uuid=f"abc{i}", name="fixture", total_mb=1024, used_mb=128,
              pci_bus=f"0000:0{i}:00.0", health_ok=True, runtime_backends=backends)
         for i, backends in enumerate((["cuda", "vulkan"], ["cuda"]))]
NEEDS = [dict(role=b, device="fixture", backend=b, observed_mib=768) for b in ("cuda", "vulkan")]


def run(cards=CARDS, **overrides):
    ctl = dict(fresh=True, in_control=True, loads_admitted=True, claims=[], leases=[],
               inventory_generation=inventory_generation(CARDS))
    return screen(cards, NEEDS, margin_mb=128, controller={**ctl, **overrides})


def test_mapping():
    result = run()
    assert result == run(CARDS[::-1])
    assert result["live"] == {"cuda": "nvidia:abc1", "vulkan": "nvidia:abc0"}
    assert result["status"] == "needs_claim_and_runtime_mapping"
    assert not result["authorized"]


@pytest.mark.parametrize("field,value", [("used_mb", 129), ("health_ok", None)])
def test_live_exclusion(field, value):
    result = run([CARDS[0], dict(CARDS[1], **{field: value})])
    assert result["capacity"] and result["live"] is None


@pytest.mark.parametrize("field,value", [("used_mb", None), ("used_mb", -1), ("uuid", "abc0"),
                                        ("identity_stable", False), ("pci_bus", CARDS[0]["pci_bus"])])
def test_bad_card(field, value):
    with pytest.raises(ValueError):
        run([CARDS[0], dict(CARDS[1], **{field: value})])


@pytest.mark.parametrize("field,value,expected", [
    ("claims", ["other"], "exclusive_rig_unavailable"),
    ("leases", None, "exclusive_rig_unavailable"),
    ("fresh", False, "guard_hold"),
    ("inventory_generation", "stale", "inventory_mismatch"),
])
def test_controller(field, value, expected):
    result = run(**{field: value})
    assert result["status"] == expected and not result["authorized"]
