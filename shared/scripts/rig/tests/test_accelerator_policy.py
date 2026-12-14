from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accelerator_policy


NVIDIA = {"index": 2, "total_mb": 8192, "used_mb": 0, "vendor": "nvidia",
          "device_uid": "nvidia:GPU-nvidia", "uuid": "GPU-nvidia", "pci_bus": "0000:09:00.0"}
AMD_A = {"index": 3816, "total_mb": 8176, "used_mb": 0, "vendor": "amd",
         "device_uid": "amd:vega-a", "uuid": "amd:vega-a", "pci_bus": "0000:0b:00.0",
         "render_node": "/dev/dri/renderD128"}
AMD_B = {"index": 5864, "total_mb": 8176, "used_mb": 0, "vendor": "amd",
         "device_uid": "amd:vega-b", "uuid": "amd:vega-b", "pci_bus": "0000:13:00.0",
         "render_node": "/dev/dri/renderD129"}


def test_normalization_preserves_wire_fields_and_adds_generic_aliases():
    row = accelerator_policy.normalize(NVIDIA)
    assert (row["device_id"], row["capacity_mb"]) == (2, 8192)
    assert (row["index"], row["total_mb"]) == (2, 8192)
    assert row["runtime_backends"] == ["cuda"]
    assert row["device_uid"] == "nvidia:GPU-nvidia"
    assert row["location"]["pci_address"] == "0000:09:00.0"
    assert row["addresses"] == {"legacy_id": 2}


def test_mixed_mapping_preserves_tensor_order_and_groups_runtime_ordinals():
    result = accelerator_policy.runtime_mapping([AMD_B, NVIDIA, AMD_A])
    assert result["runtime_backend"] == "cuda_vulkan"
    assert result["runtime_devices"] == ["Vulkan0", "CUDA0", "Vulkan1"]
    assert result["cuda_device_ids"] == [2]
    assert result["render_nodes"] == ["/dev/dri/renderD129", "/dev/dri/renderD128"]
    assert [(row["device_id"], row["runtime_device"]) for row in result["receipt"]] == [
        (5864, "Vulkan0"), (2, "CUDA0"), (3816, "Vulkan1")]
    assert [row["device_uid"] for row in result["receipt"]] == [
        "amd:vega-b", "nvidia:GPU-nvidia", "amd:vega-a"]
    assert result["receipt"][0]["addresses"] == {"legacy_id": 5864, "runtime": "Vulkan0"}
    assert result["inventory_generation"].startswith("sha256:")


@pytest.mark.parametrize(("cards", "backend", "devices"), [
    ([NVIDIA], "cuda", ["CUDA0"]),
    ([AMD_A, AMD_B], "vulkan", ["Vulkan0", "Vulkan1"]),
])
def test_single_backend_mapping(cards, backend, devices):
    result = accelerator_policy.runtime_mapping(cards)
    assert result["runtime_backend"] == backend
    assert result["runtime_devices"] == devices


def test_requested_backend_mismatch_fails_before_launch():
    with pytest.raises(accelerator_policy.AcceleratorPolicyError, match="does not match"):
        accelerator_policy.runtime_mapping([NVIDIA, AMD_A], "cuda")


def test_duplicate_device_identity_is_refused():
    with pytest.raises(accelerator_policy.AcceleratorPolicyError, match="unique"):
        accelerator_policy.runtime_mapping([NVIDIA, NVIDIA])


def test_duplicate_stable_identity_is_refused_even_with_different_legacy_ids():
    duplicate = {**NVIDIA, "index": 9}
    with pytest.raises(accelerator_policy.AcceleratorPolicyError, match="UIDs"):
        accelerator_policy.runtime_mapping([NVIDIA, duplicate])


def test_vulkan_device_without_render_node_is_refused_before_container_start():
    with pytest.raises(accelerator_policy.AcceleratorPolicyError, match="render nodes"):
        accelerator_policy.runtime_mapping([
            {"device_id": 77, "capacity_mb": 4096, "runtime_backends": ["vulkan"]}])


def test_declared_capability_not_vendor_name_selects_backend():
    device = {"device_id": 77, "capacity_mb": 4096, "vendor": "future-vendor",
              "runtime_backends": ["vulkan"]}
    assert accelerator_policy.backend_for([device]) == "vulkan"
