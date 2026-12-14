from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accelerator_inventory


def test_amd_discovery_separates_hardware_identity_from_location(tmp_path):
    d = tmp_path / "0000:13:00.0"
    (d / "drm" / "renderD135").mkdir(parents=True)
    for name, value in {"vendor": "0x1002", "device": "0x687f",
                        "unique_id": "0215065B70CE4184",
                        "mem_info_vram_total": str(8 * 1048576 * 1024),
                        "mem_info_vram_used": str(2 * 1048576 * 1024)}.items():
        (d / name).write_text(value)
    card, = accelerator_inventory.amd_cards(tmp_path)
    assert card["index"] == accelerator_inventory.amd_index("0000:13:00.0")
    assert card["device_uid"] == card["uuid"] == "amd:0215065b70ce4184"
    assert card["identity_source"] == "drm_unique_id" and card["identity_stable"] is True
    assert card["location"] == {"pci_address": "0000:13:00.0", "render_node": "/dev/dri/renderD135"}
    assert card["addresses"] == {"legacy_id": card["index"]}
    assert card["render_node"] == "/dev/dri/renderD135"
    assert (card["total_mb"], card["used_mb"]) == (8192, 2048)
    assert (card["device_id"], card["capacity_mb"]) == (card["index"], card["total_mb"])
    assert card["runtime_backends"] == ["vulkan"]


def test_amd_discovery_labels_pci_identity_as_a_fallback(tmp_path):
    d = tmp_path / "0000:0b:00.0"
    (d / "drm" / "renderD134").mkdir(parents=True)
    for name, value in {"vendor": "0x1002", "device": "0x687f",
                        "mem_info_vram_total": str(8 * 1048576 * 1024),
                        "mem_info_vram_used": "0"}.items():
        (d / name).write_text(value)
    card, = accelerator_inventory.amd_cards(tmp_path)
    assert card["device_uid"] == "amd-pci:0000:0b:00.0"
    assert card["identity_source"] == "pci_address_fallback" and card["identity_stable"] is False
