"""Canonical accelerator records and deterministic runtime-device mapping.

The rig API retains ``gpu_ids`` and the legacy ``index``/``total_mb`` fields for
wire compatibility.  Policy code uses the generic aliases added here.  Runtime
names are container-local ordinals, so every launch also gets an explicit
receipt mapping the rig identity to CUDA/Vulkan identity.
"""

from __future__ import annotations

from typing import Iterable


class AcceleratorPolicyError(ValueError):
    pass


def normalize(card: dict) -> dict:
    """Return one canonical accelerator record without dropping legacy fields."""
    row = dict(card)
    device_id = row.get("device_id", row.get("index"))
    capacity_mb = row.get("capacity_mb", row.get("total_mb"))
    if not isinstance(device_id, int) or not isinstance(capacity_mb, int):
        raise AcceleratorPolicyError("accelerator needs integer device_id/index and capacity_mb/total_mb")
    vendor = str(row.get("vendor") or "nvidia").lower()
    backends = row.get("runtime_backends")
    if backends is None:
        backends = ["vulkan"] if vendor == "amd" else ["cuda"] if vendor == "nvidia" else []
    backends = list(dict.fromkeys(str(value).lower() for value in backends))
    if not backends or any(value not in {"cuda", "vulkan", "metal"} for value in backends):
        raise AcceleratorPolicyError(f"accelerator {device_id} has no supported runtime backend")
    row.update(device_id=device_id, index=device_id,
               capacity_mb=capacity_mb, total_mb=capacity_mb,
               used_mb=int(row.get("used_mb", 0)), vendor=vendor,
               runtime_backends=backends)
    return row


def normalize_all(cards: Iterable[dict]) -> list[dict]:
    return [normalize(card) for card in cards]


def backend_for(cards: Iterable[dict]) -> str | None:
    rows = normalize_all(cards)
    if not rows:
        return None
    engines = {_engine(card) for card in rows}
    if engines == {"cuda"}:
        return "cuda"
    if engines == {"vulkan"}:
        return "vulkan"
    if engines == {"metal"}:
        return "metal"
    if engines == {"cuda", "vulkan"}:
        return "cuda_vulkan"
    raise AcceleratorPolicyError(f"no runtime supports accelerator backend mix {sorted(engines)}")


def _engine(card: dict) -> str:
    """Choose a device engine from declared capability, independent of its ID."""
    backends = card["runtime_backends"]
    # CUDA is the native path for cards which declare it. Other devices use
    # Vulkan on this Linux rig. Metal remains representable for other sites.
    return "cuda" if "cuda" in backends else "vulkan" if "vulkan" in backends else "metal"


def runtime_mapping(cards: Iterable[dict], requested_backend: str | None = None) -> dict:
    """Map rig devices to deterministic container-local runtime ordinals.

    Input order is preserved in ``runtime_devices`` because it must match the
    tensor-split order. Per-engine device exposure uses that same order.
    """
    rows = normalize_all(cards)
    if not rows:
        raise AcceleratorPolicyError("at least one accelerator is required")
    if len({row["device_id"] for row in rows}) != len(rows):
        raise AcceleratorPolicyError("accelerator device IDs must be unique")
    backend = backend_for(rows)
    if requested_backend is not None and requested_backend != backend:
        raise AcceleratorPolicyError(
            f"{requested_backend} runtime does not match selected accelerator capabilities ({backend})")
    engines = {row["device_id"]: _engine(row) for row in rows}
    groups = {name: [row for row in rows if engines[row["device_id"]] == name]
              for name in ("cuda", "vulkan", "metal")}
    missing_nodes = [row["device_id"] for row in groups["vulkan"] if not row.get("render_node")]
    if missing_nodes:
        raise AcceleratorPolicyError(f"Vulkan accelerator(s) lack render nodes: {missing_nodes}")
    receipt = []
    runtime_devices = []
    for row in rows:
        engine = engines[row["device_id"]]
        ordinal = groups[engine].index(row)
        runtime_device = {"cuda": "CUDA", "vulkan": "Vulkan", "metal": "Metal"}[engine] + str(ordinal)
        runtime_devices.append(runtime_device)
        receipt.append({
            "device_id": row["device_id"],
            "vendor": row["vendor"],
            "backend": engine,
            "runtime_device": runtime_device,
            "uuid": row.get("uuid"),
            "pci_bus": row.get("pci_bus") or row.get("bus"),
            "render_node": row.get("render_node"),
        })
    return {
        "runtime_backend": backend,
        "runtime_devices": runtime_devices,
        "cuda_device_ids": [row["device_id"] for row in groups["cuda"]],
        "render_nodes": [row["render_node"] for row in groups["vulkan"] if row.get("render_node")],
        "receipt": receipt,
    }
