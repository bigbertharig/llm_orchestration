"""AMD accelerator discovery for explicit managed loads.

The legacy rig API uses integer GPU IDs. AMD IDs occupy a disjoint range and are
derived from PCI BDF, so NVIDIA indices never alias an AMD lease. The PCI address
is included in every card receipt; a physical move can change the ID.
"""
from __future__ import annotations

from pathlib import Path

AMD_ID_BASE = 1000


def amd_index(pci: str) -> int:
    domain, bus, slot_func = pci.lower().split(":")
    slot, function = slot_func.split(".")
    return AMD_ID_BASE + int(domain, 16) * 65536 + int(bus, 16) * 256 + int(slot, 16) * 8 + int(function)


def amd_cards(sysfs_root: Path = Path("/sys/bus/pci/devices")) -> list[dict]:
    cards = []
    for device in sorted(sysfs_root.iterdir()):
        try:
            if (device / "vendor").read_text().strip().lower() != "0x1002":
                continue
            render_nodes = sorted((device / "drm").glob("renderD*"))
            if len(render_nodes) != 1:
                continue
            total = int((device / "mem_info_vram_total").read_text())
            used = int((device / "mem_info_vram_used").read_text())
            pci = device.name.lower()
            chip = (device / "device").read_text().strip()
            device_id = amd_index(pci)
            capacity_mb = total // 1048576
            cards.append({"device_id": device_id, "index": device_id, "uuid": "amd-pci:" + pci,
                          "vendor": "amd", "name": "AMD GPU " + chip,
                          "bus": pci.removeprefix("0000:"),
                          "pci_bus": pci, "render_node": "/dev/dri/" + render_nodes[0].name,
                          "capacity_mb": capacity_mb, "total_mb": capacity_mb,
                          "used_mb": used // 1048576, "runtime_backends": ["vulkan"],
                          "link_gen": None, "link_width": None,
                          "root_port": None, "via": []})
        except (OSError, ValueError):
            continue
    return cards
