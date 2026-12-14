import pytest

from rig_control.manager.device_policy import (
    normalize_device,
    plan_roles,
    rank_devices,
    runtime_backend,
)
from rig_control.manager.placement import place


DEVICES = [
    {"device_id": 0, "name": "NVIDIA RTX 3090 Ti", "capacity_mb": 24564},
    {"device_id": 2, "name": "NVIDIA GTX 1070", "capacity_mb": 8192},
    {"device_id": 3816, "name": "AMD Radeon Vega 64", "capacity_mb": 8192},
    {"device_id": 5864, "name": "AMD Radeon Vega 64", "capacity_mb": 8192},
    *[
        {"device_id": index, "name": "NVIDIA GTX 1060", "capacity_mb": 6144}
        for index in (1, 3, 4, 5)
    ],
]


def test_inventory_normalizes_vendor_and_legacy_fields():
    amd = normalize_device(DEVICES[2])
    assert amd["vendor"] == "amd"
    assert amd["runtime_backends"] == ["vulkan"]
    assert amd["index"] == amd["device_id"] == 3816
    assert amd["device_uid"] == "legacy:3816"
    assert amd["addresses"] == {"legacy_id": 3816}
    legacy = normalize_device({"index": 7, "name": "GeForce", "total_mb": 6144})
    assert legacy["capacity_mb"] == 6144 and legacy["vendor"] == "nvidia"


def test_role_plan_reserves_four_small_devices_and_orders_weight_anchors():
    plan = plan_roles(DEVICES, agent_slots=4, agent_min_capacity_mb=6000)
    assert plan["agent_context_devices"] == [1, 3, 4, 5]
    assert plan["model_weight_devices"][0] == 0
    assert set(plan["model_weight_devices"][1:]) == {2, 3816, 5864}


def test_ranking_and_requirement_purpose_are_vendor_neutral():
    strongest = rank_devices(DEVICES, purpose="model_weights")
    assert strongest[0]["device_id"] == 0
    assert place([{"min_vram_mb": 6000}], DEVICES) == [1]
    assert place([{"min_vram_mb": 6000, "purpose": "model_weights"}], DEVICES) == [0]


def test_runtime_backend_comes_from_device_capabilities():
    assert runtime_backend([DEVICES[0]]) == "cuda"
    assert runtime_backend([DEVICES[2], DEVICES[3]]) == "vulkan"
    assert runtime_backend([DEVICES[1], DEVICES[2]]) == "cuda_vulkan"
    with pytest.raises(ValueError, match="no compatible"):
        runtime_backend([
            DEVICES[2],
            {"device_id": 9, "vendor": "unknown", "capacity_mb": 8192, "backends": ["metal"]},
        ])
