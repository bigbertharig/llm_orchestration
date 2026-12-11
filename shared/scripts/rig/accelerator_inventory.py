"""AMD accelerator discovery for explicit managed loads.

``device_uid`` is the physical identity.  On amdgpu this comes from DRM's
``unique_id`` and therefore survives a PCI slot move.  PCI BDF, render node and
the PCI-derived integer are addresses: useful for this boot, but not identity.
The integer remains for the legacy lease wire contract.
"""
from __future__ import annotations

from pathlib import Path

AMD_ID_BASE = 1000


def amd_index(pci: str) -> int:
    domain, bus, slot_func = pci.lower().split(":")
    slot, function = slot_func.split(".")
    return AMD_ID_BASE + int(domain, 16) * 65536 + int(bus, 16) * 256 + int(slot, 16) * 8 + int(function)


def amd_identity(device: Path, pci: str) -> tuple[str, str, bool]:
    """Return UID, source and whether the UID is independent of location."""
    try:
        unique_id = (device / "unique_id").read_text().strip().lower()
    except OSError:
        unique_id = ""
    if unique_id and any(char != "0" for char in unique_id):
        return "amd:" + unique_id, "drm_unique_id", True
    return "amd-pci:" + pci, "pci_address_fallback", False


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
            device_uid, identity_source, identity_stable = amd_identity(device, pci)
            capacity_mb = total // 1048576
            render_node = "/dev/dri/" + render_nodes[0].name
            cards.append({"device_id": device_id, "index": device_id, "legacy_id": device_id,
                          "device_uid": device_uid, "uuid": device_uid,
                          "identity_source": identity_source, "identity_stable": identity_stable,
                          "vendor": "amd", "name": "AMD GPU " + chip,
                          "bus": pci.removeprefix("0000:"),
                          "pci_bus": pci, "render_node": render_node,
                          "location": {"pci_address": pci, "render_node": render_node},
                          "addresses": {"legacy_id": device_id},
                          "capacity_mb": capacity_mb, "total_mb": capacity_mb,
                          "used_mb": used // 1048576, "runtime_backends": ["vulkan"],
                          "link_gen": None, "link_width": None,
                          "root_port": None, "via": []})
        except (OSError, ValueError):
            continue
    return cards
