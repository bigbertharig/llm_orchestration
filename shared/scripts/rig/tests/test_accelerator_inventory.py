from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accelerator_inventory


def test_amd_discovery_uses_pci_identity_and_render_node(tmp_path):
    d = tmp_path / "0000:13:00.0"
    (d / "drm" / "renderD135").mkdir(parents=True)
    for name, value in {"vendor": "0x1002", "device": "0x687f",
                        "mem_info_vram_total": str(8 * 1048576 * 1024),
                        "mem_info_vram_used": str(2 * 1048576 * 1024)}.items():
        (d / name).write_text(value)
    card, = accelerator_inventory.amd_cards(tmp_path)
    assert card["index"] == accelerator_inventory.amd_index("0000:13:00.0")
    assert card["uuid"] == "amd-pci:0000:13:00.0"
    assert card["render_node"] == "/dev/dri/renderD135"
    assert (card["total_mb"], card["used_mb"]) == (8192, 2048)
    assert (card["device_id"], card["capacity_mb"]) == (card["index"], card["total_mb"])
    assert card["runtime_backends"] == ["vulkan"]
