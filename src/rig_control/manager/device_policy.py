"""Vendor-neutral accelerator inventory and role policy.

Model artifacts describe bytes and runtime requirements. This module maps those
constraints onto discovered devices without naming a vendor or physical slot.
Legacy GPU-shaped rows remain accepted while the wire contract migrates.
"""

from __future__ import annotations

from typing import Any, Iterable


SCHEMA = "accelerator-role-plan/1"


def _vendor(row: dict[str, Any]) -> str:
    explicit = str(row.get("vendor") or "").strip().lower()
    if explicit:
        return explicit
    name = str(row.get("name") or row.get("product") or "").lower()
    if "nvidia" in name or "geforce" in name or "tesla" in name:
        return "nvidia"
    if "amd" in name or "radeon" in name or "vega" in name:
        return "amd"
    if "apple" in name:
        return "apple"
    return "unknown"


def _backends(row: dict[str, Any], vendor: str) -> tuple[str, ...]:
    supplied = row.get("runtime_backends") or row.get("backends")
    if isinstance(supplied, (list, tuple)) and all(isinstance(item, str) for item in supplied):
        return tuple(dict.fromkeys(item.lower() for item in supplied))
    return {
        "nvidia": ("cuda", "vulkan"),
        "amd": ("vulkan",),
        "apple": ("metal",),
    }.get(vendor, ())


def normalize_device(row: dict[str, Any]) -> dict[str, Any]:
    """Return one canonical discrete accelerator while retaining source fields."""
    if not isinstance(row, dict):
        raise ValueError("accelerator row must be an object")
    raw_id = row.get("device_id", row.get("accelerator_id", row.get("index")))
    capacity = row.get("capacity_mb", row.get("total_mb"))
    used = row.get("used_mb", row.get("allocated_mb", 0))
    if type(raw_id) is not int:
        raise ValueError("accelerator requires an integer rig device_id")
    if not isinstance(capacity, (int, float)) or capacity <= 0:
        raise ValueError("accelerator requires positive capacity_mb")
    if not isinstance(used, (int, float)) or used < 0:
        raise ValueError("accelerator used_mb must be nonnegative")
    vendor = _vendor(row)
    raw_uuid = str(row.get("uuid") or "").strip()
    device_uid = str(row.get("device_uid") or "").strip()
    if not device_uid:
        device_uid = f"{vendor}:{raw_uuid}" if raw_uuid else f"legacy:{raw_id}"
    pci_address = row.get("pci_bus") or row.get("bus")
    if pci_address and len(str(pci_address).split(":")) == 2:
        pci_address = "0000:" + str(pci_address)
    location = dict(row.get("location") or {})
    location.setdefault("pci_address", pci_address)
    location.setdefault("render_node", row.get("render_node"))
    addresses = dict(row.get("addresses") or {})
    addresses.setdefault("legacy_id", raw_id)
    normalized = dict(row)
    normalized.update({
        "device_id": raw_id,
        "index": raw_id,  # compatibility for current leases and runtime adapters
        "legacy_id": raw_id,
        "device_uid": device_uid,
        "identity_source": row.get("identity_source") or ("vendor_uuid" if raw_uuid else "legacy_id"),
        "identity_stable": bool(row.get("identity_stable", bool(raw_uuid))),
        "location": location,
        "addresses": addresses,
        "capacity_mb": int(capacity),
        "total_mb": int(capacity),
        "used_mb": used,
        "vendor": vendor,
        "runtime_backends": list(_backends(row, vendor)),
        "runtime_ordinal": int(row.get("runtime_ordinal", raw_id)),
    })
    return normalized


def normalize_devices(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    devices = [normalize_device(row) for row in rows]
    ids = [row["device_id"] for row in devices]
    if len(ids) != len(set(ids)):
        raise ValueError("accelerator device_id values must be unique")
    uids = [row["device_uid"] for row in devices]
    if len(uids) != len(set(uids)):
        raise ValueError("accelerator device_uid values must be unique")
    return devices


def strength_key(row: dict[str, Any]) -> tuple[float, float, int]:
    """Capacity dominates; optional measured score breaks same-capacity ties."""
    device = normalize_device(row)
    measured = float(device.get("measured_strength") or device.get("performance_score") or 0)
    return (float(device["capacity_mb"]), measured, -int(device["device_id"]))


def rank_devices(rows: Iterable[dict[str, Any]], *, purpose: str) -> list[dict[str, Any]]:
    """Weight anchors run strongest-first; context workers consume smallest-fit first."""
    devices = normalize_devices(rows)
    if purpose == "model_weights":
        return sorted(devices, key=strength_key, reverse=True)
    if purpose == "agent_context":
        return sorted(devices, key=lambda row: (
            int(row["capacity_mb"]),
            -float(row.get("measured_strength") or row.get("performance_score") or 0),
            int(row["device_id"]),
        ))
    raise ValueError("purpose must be model_weights or agent_context")


def plan_roles(
    rows: Iterable[dict[str, Any]],
    *,
    agent_slots: int,
    agent_min_capacity_mb: int,
) -> dict[str, Any]:
    """Reserve the smallest capable devices, leaving stronger devices for model weights."""
    if type(agent_slots) is not int or agent_slots < 0:
        raise ValueError("agent_slots must be a nonnegative integer")
    if type(agent_min_capacity_mb) is not int or agent_min_capacity_mb <= 0:
        raise ValueError("agent_min_capacity_mb must be positive")
    devices = normalize_devices(rows)
    candidates = [
        row for row in rank_devices(devices, purpose="agent_context")
        if row["capacity_mb"] >= agent_min_capacity_mb
    ]
    if len(candidates) < agent_slots:
        raise ValueError(
            f"requested {agent_slots} agent slots but only {len(candidates)} capable accelerators exist"
        )
    agents = candidates[:agent_slots]
    agent_ids = {row["device_id"] for row in agents}
    weights = rank_devices(
        [row for row in devices if row["device_id"] not in agent_ids],
        purpose="model_weights",
    )
    return {
        "schema": SCHEMA,
        "model_weight_devices": [row["device_id"] for row in weights],
        "agent_context_devices": [row["device_id"] for row in agents],
        "devices": devices,
    }


def runtime_backend(rows: Iterable[dict[str, Any]]) -> str:
    """Select a generic runtime adapter from the capabilities of one placement."""
    devices = normalize_devices(rows)
    if not devices:
        raise ValueError("a runtime placement requires at least one accelerator")
    backend_sets = [set(row["runtime_backends"]) for row in devices]
    vendors = {row["vendor"] for row in devices}
    if vendors <= {"nvidia", "amd"} and "nvidia" in vendors and "amd" in vendors:
        if all(
            (row["vendor"] == "nvidia" and "cuda" in row["runtime_backends"])
            or (row["vendor"] == "amd" and "vulkan" in row["runtime_backends"])
            for row in devices
        ):
            return "cuda_vulkan"
    common = set.intersection(*backend_sets)
    for candidate in ("cuda", "vulkan", "metal"):
        if candidate in common:
            return candidate
    raise ValueError("selected accelerators have no compatible runtime backend")


def runtime_overhead_mb(row: dict[str, Any], fallback) -> float:
    """Use backend evidence when inventory provides it, otherwise retain calibrated fallback."""
    device = normalize_device(row)
    explicit = device.get("runtime_overhead_mb")
    if isinstance(explicit, (int, float)) and explicit >= 0:
        return float(explicit)
    return float(fallback(int(device["capacity_mb"])))
