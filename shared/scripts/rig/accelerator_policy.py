"""Canonical accelerator records and deterministic runtime-device mapping.

The rig API retains ``gpu_ids`` and the legacy ``index``/``total_mb`` fields for
wire compatibility.  Policy code uses the generic aliases added here.  Runtime
names are container-local ordinals, so every launch also gets an explicit
receipt mapping the rig identity to CUDA/Vulkan identity.
"""

from __future__ import annotations

import hashlib
import json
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
    raw_uuid = str(row.get("uuid") or "").strip()
    device_uid = str(row.get("device_uid") or "").strip()
    if not device_uid:
        device_uid = f"{vendor}:{raw_uuid}" if raw_uuid else f"legacy:{device_id}"
    pci_address = row.get("pci_bus") or row.get("bus")
    if pci_address and len(str(pci_address).split(":")) == 2:
        pci_address = "0000:" + str(pci_address)
    location = dict(row.get("location") or {})
    location.setdefault("pci_address", pci_address)
    location.setdefault("render_node", row.get("render_node"))
    addresses = dict(row.get("addresses") or {})
    addresses.setdefault("legacy_id", device_id)
    row.update(device_id=device_id, index=device_id, legacy_id=device_id,
               capacity_mb=capacity_mb, total_mb=capacity_mb,
               used_mb=int(row.get("used_mb", 0)), vendor=vendor,
               runtime_backends=backends, device_uid=device_uid,
               identity_source=row.get("identity_source") or ("vendor_uuid" if raw_uuid else "legacy_id"),
               identity_stable=bool(row.get("identity_stable", bool(raw_uuid))),
               location=location, addresses=addresses)
    return row


def normalize_all(cards: Iterable[dict]) -> list[dict]:
    return [normalize(card) for card in cards]


def inventory_generation(cards: Iterable[dict]) -> str:
    """Hash physical identity, current location and launch capabilities."""
    rows = normalize_all(cards)
    basis = [{
        "device_uid": row["device_uid"],
        "location": row["location"],
        "capacity_mb": row["capacity_mb"],
        "runtime_backends": row["runtime_backends"],
    } for row in sorted(rows, key=lambda item: item["device_uid"])]
    digest = hashlib.sha256(json.dumps(basis, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return "sha256:" + digest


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
    tensor-split order. CUDA is UUID-pinned. Vulkan ordinals follow PCI order and require log verification.
    """
    rows = normalize_all(cards)
    if not rows:
        raise AcceleratorPolicyError("at least one accelerator is required")
    if len({row["device_id"] for row in rows}) != len(rows):
        raise AcceleratorPolicyError("accelerator device IDs must be unique")
    if len({row["device_uid"] for row in rows}) != len(rows):
        raise AcceleratorPolicyError("accelerator device UIDs must be unique")
    backend = backend_for(rows)
    if requested_backend is not None and requested_backend != backend:
        raise AcceleratorPolicyError(
            f"{requested_backend} runtime does not match selected accelerator capabilities ({backend})")
    engines = {row["device_id"]: _engine(row) for row in rows}
    groups = {name: [row for row in rows if engines[row["device_id"]] == name]
              for name in ("cuda", "vulkan", "metal")}
    if len(groups["vulkan"]) > 1:
        # Docker render-node argument order does not control Vulkan enumeration.
        def address(row):
            return str(row.get("pci_bus") or row.get("bus") or "").lower()
        buses = [address(row) for row in groups["vulkan"]]
        if not all(buses) or len(set(buses)) != len(buses):
            raise AcceleratorPolicyError("Multiple Vulkan devices require distinct PCI addresses")
        groups["vulkan"].sort(key=address)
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
        addresses = {**row["addresses"], "runtime": runtime_device}
        receipt.append({
            "device_id": row["device_id"],
            "device_uid": row["device_uid"],
            "identity_source": row["identity_source"],
            "identity_stable": row["identity_stable"],
            "vendor": row["vendor"],
            "backend": engine,
            "runtime_device": runtime_device,
            "runtime_address": runtime_device,
            "location": row["location"],
            "addresses": addresses,
            "uuid": row.get("uuid"),
            "pci_bus": row.get("pci_bus") or row.get("bus"),
            "render_node": row.get("render_node"),
        })
    return {
        "runtime_backend": backend,
        "inventory_generation": inventory_generation(rows),
        "runtime_devices": runtime_devices,
        "cuda_device_ids": [row["device_id"] for row in groups["cuda"]],
        "render_nodes": [row["render_node"] for row in groups["vulkan"] if row.get("render_node")],
        "receipt": receipt,
    }
