"""Apply a reviewed Benchmarking comparison only after ordinary rig fit.

The existing chat choice is always the control. A missing, unverified or
incomparable alternative cannot turn a load into a hardware experiment.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import accelerator_policy
import fit
import reviewed_evidence


def _valid_receipt(row: dict) -> bool:
    times = [row.get(key) for key in ("best_ms", "median_ms", "worst_ms")]
    return (
        row.get("status") == "validated"
        and all(row.get(k) is True for k in ("parity", "cleanup", "quality"))
        and type(row.get("samples")) is int and row["samples"] >= 3
        and all(type(t) in (float, int) and 0 < t <= 1e12 for t in times)
        and times == sorted(times)
        and isinstance(row.get("comparison_id"), str) and bool(row["comparison_id"].strip())
        and isinstance(row.get("source_receipt_sha256"), str)
        and bool(re.fullmatch(r"[0-9a-f]{64}", row["source_receipt_sha256"]))
        and all(isinstance(row.get(k), str)
                and row[k].startswith("results/runtime_experiments/")
                and row[k].endswith(ext) and ".." not in Path(row[k]).parts
                for k, ext in (("source_receipt", ".json"), ("evidence", ".md")))
    )


def select(baseline, *, request, registry, resolved, cards, free, shape, plan_args):
    """Compare exact, live, whole-model CUDA layouts from one matched campaign."""
    def retain(reason):
        return {**baseline, "placement_decision": {"basis": "fit_policy", "reason": reason}}

    if request.get("runtime_override") or request.get("extra_args"):
        return retain("runtime_override")
    rows = registry.get("placement_evidence")
    if not isinstance(rows, list) or not rows:
        return retain("no_published_measurements")
    if not reviewed_evidence.approved_placements(rows):
        return retain("unreviewed_projection")
    if not baseline.get("fits"):
        return retain("no_gpu_fit")
    model, profile = resolved["model"], resolved["profile"]
    runtime = resolved.get("runtime") or {}
    if (request.get("batch_size") not in (None, runtime.get("batch_size", 64))
            or any(str(a).partition("=")[0] in ("-np", "--parallel")
                   for a in resolved.get("extra_args") or [])):
        return retain("runtime_override")
    if any(not c.get("identity_stable") or c["device_uid"].startswith("legacy:") for c in cards):
        return retain("unstable_inventory")
    pool = {c["device_uid"]: c for c in free}
    if len({c["device_uid"] for c in cards}) != len(cards) or len(pool) != len(free):
        return retain("duplicate_identity")
    if any(c["identity_stable"] is not True or not any(
            c["device_uid"] == a["device_uid"] and c["index"] == a["index"]
            and c["total_mb"] == a["total_mb"] for a in cards) for c in free):
        return retain("inventory_mismatch")
    pool = {"sha256:" + hashlib.sha256(uid.encode()).hexdigest(): c
            for uid, c in pool.items()}
    profile_bytes = json.dumps(registry["models"][model]["profiles"][profile],
                               sort_keys=True, separators=(",", ":")).encode()
    match = {
        "schema": "placement-evidence/1", "workload": "interactive",
        "profile_sha256": hashlib.sha256(profile_bytes).hexdigest(),
        "model": model, "profile": profile, "gguf": Path(resolved["gguf_path"]).name,
        "inventory_generation": accelerator_policy.inventory_generation(cards),
        "runtime_image": plan_args["runtime_image"], "backend": "cuda",
        "ctx": baseline["ctx"], "parallel": plan_args["parallel"], "ubatch": plan_args["ubatch"],
    }
    if not match["runtime_image"]:
        return retain("unknown_runtime")
    groups = {}
    for row in rows:
        if not isinstance(row, dict) or any(type(row.get(k)) is not type(v) or row[k] != v
                                            for k, v in match.items()):
            continue
        uids = row.get("device_uids")
        if (not isinstance(uids, list) or not uids or len(uids) > len(free)
                or not all(isinstance(u, str) and u in pool for u in uids)
                or len(set(uids)) != len(uids)):
            continue
        devices = [pool[u] for u in uids]
        if (len({c["index"] for c in devices}) != len(devices)
                or any("cuda" not in c["runtime_backends"] for c in devices)):
            continue
        if not _valid_receipt(row):
            return retain("unqualified_measurement")
        candidate = fit.plan(shape, devices, **plan_args)
        if (not candidate["fits"] or candidate["ctx"] != baseline["ctx"]
                or candidate["gpus"] != [c["index"] for c in devices]
                or "tensor_split" not in row or candidate["tensor_split"] != row["tensor_split"]):
            continue
        group = groups.setdefault(row["comparison_id"], {})
        key = tuple(candidate["gpus"])
        if key in group:
            return retain("duplicate_measurement")
        group[key] = (candidate, row)
    matched = [group for group in groups.values()
               if tuple(baseline["gpus"]) in group and len(group) >= 2]
    if len(matched) != 1:
        return retain("incomparable_campaigns" if matched else "no_matched_control")
    group = matched[0]
    if len({row["samples"] for _, row in group.values()}) != 1:
        return retain("unbalanced_trials")
    ranked = sorted(group.values(), key=lambda entry: entry[1]["median_ms"])
    winner, row = ranked[0]
    if any(row["worst_ms"] >= other["best_ms"] for _, other in ranked[1:]):
        return retain("overlapping_measurements")
    return {**winner, "performance_basis": row["evidence"],
            "estimated_response_seconds": round(row["median_ms"] / 1000, 6),
            "placement_decision": {
                "basis": "measured_interactive", "control_gpus": baseline["gpus"],
                "comparison_id": row["comparison_id"], "samples_per_layout": row["samples"],
                "profile_sha256": match["profile_sha256"],
                "inventory_generation": match["inventory_generation"],
                "layouts": [{"gpus": plan["gpus"], **{key: record[key] for key in (
                    "tensor_split", "median_ms", "best_ms", "worst_ms",
                    "source_receipt", "source_receipt_sha256")}} for plan, record in ranked]}}
