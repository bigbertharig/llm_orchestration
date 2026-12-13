"""Offline comparison against qualified device classes. Never grants a lease."""
from __future__ import annotations

from accelerator_policy import AcceleratorPolicyError, inventory_generation, normalize


def screen(cards, requirements, *, margin_mb, controller):
    """Evaluate one whole-rig scenario with MiB units and a trusted controller snapshot."""
    if type(margin_mb) is not int or margin_mb < 0:
        raise AcceleratorPolicyError("invalid margin")
    rows, seen, buses, indices = [], set(), set(), set()
    for raw in cards:
        used = raw.get("used_mb")
        if type(used) is not int or used < 0:
            raise AcceleratorPolicyError("missing or invalid usage")
        row = normalize(raw)
        uid, index = row["device_uid"], row["device_id"]
        pci = str(row["location"].get("pci_address") or "").lower()
        if (not pci or uid in seen or index in indices or pci in buses or
                not row["identity_stable"] or uid.startswith("legacy:")):
            raise AcceleratorPolicyError("unverified or duplicate hardware identity")
        if not 0 <= used <= row["capacity_mb"] or row["capacity_mb"] <= 0:
            raise AcceleratorPolicyError("invalid capacity")
        seen.add(uid)
        indices.add(index)
        buses.add(pci)
        rows.append(row)
    needs = list(requirements)
    if not rows or not needs:
        raise AcceleratorPolicyError("empty inventory or plan")
    roles = set()
    for need in needs:
        if (not all(isinstance(need.get(k), str) and need[k].strip()
                    for k in ("role", "device", "backend")) or need["role"] in roles or
                type(need.get("observed_mib")) is not int or need["observed_mib"] <= 0):
            raise AcceleratorPolicyError("invalid role or memory bound")
        roles.add(need["role"])

    def match(live):
        # Use augmenting paths so a dual-backend card cannot strand a single-backend role.
        owners = {}

        def place(i, visited):
            need = needs[i]
            for row in sorted(rows, key=lambda x: x["device_uid"]):
                uid = row["device_uid"]
                available = row["capacity_mb"] - (row["used_mb"] if live else 0)
                if (uid in visited or row.get("name") != need["device"] or
                        need["backend"].lower() not in row["runtime_backends"] or
                        available < need["observed_mib"] + margin_mb or
                        (live and row.get("health_ok") is not True)):
                    continue
                visited.add(uid)
                if uid not in owners or place(owners[uid], visited):
                    owners[uid] = i
                    return True
            return False

        if not all(place(i, set()) for i in range(len(needs))):
            return None
        return {needs[i]["role"]: uid for uid, i in owners.items()}

    generation = inventory_generation(rows)
    capacity, live = match(False), match(True)
    if not all(controller.get(k) is True for k in ("fresh", "in_control", "loads_admitted")):
        status = "guard_hold"
    elif generation != controller.get("inventory_generation"):
        status = "inventory_mismatch"
    elif controller.get("claims") != [] or controller.get("leases") != []:
        status = "exclusive_rig_unavailable"
    elif capacity is None:
        status = "unqualified"
    elif live is None:
        status = "busy_or_unhealthy"
    else:
        status = "needs_claim_and_runtime_mapping"
    return dict(status=status, capacity=capacity, live=live, authorized=False)
