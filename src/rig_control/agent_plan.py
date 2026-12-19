"""Read-only planning for a single resident model with fixed native slots."""
from .manager.errors import ManagerError


async def plan(manager, catalog, request):
    if not isinstance(request, dict) or set(request) - {
        "task", "agents", "context_tokens", "input_tokens", "model", "profile", "comparison_group"
    }:
        raise ValueError("unsupported agent plan options")
    task = request.get("task")
    count, size = request.get("agents"), request.get("context_tokens")
    depth = request.get("input_tokens", 0)
    if (not isinstance(task, str) or not task or type(count) is not int or not 1 <= count <= 128
            or type(size) is not int or not 1 <= size <= 2**24
            or type(depth) is not int or not 0 <= depth <= size
            or any(not isinstance(request[k], str) or not request[k]
                   for k in ("model", "profile", "comparison_group") if k in request)):
        raise ValueError("need task, positive agent count and context per agent, and optional input depth")
    evidence = catalog.get("agent_scenarios", {})
    scores = [s for s in evidence.get("scores", []) if s["task"] == task
              and s["model"] == request.get("model", s["model"])
              and s["comparison_group"] == request.get("comparison_group", s["comparison_group"])]
    result = {"request": request, "source_sha256": catalog.get("source_sha256"),
              "recommendation": None, "admission_required": True, "alternatives": [],
              "excluded": [], "basis": "independent_task_score_and_fixed_slot_recall"}
    if not scores:
        return dict(result, reason="no_comparable_task_results")
    groups = sorted({s["comparison_group"] for s in scores})
    if len(groups) != 1:
        return dict(result, reason="choose_comparison_group", comparison_groups=groups)
    observed = await manager.observe(fresh=True)
    guard = observed.get("guard") or {}
    scan = observed.get("gpu_scan") or {}
    if (observed.get("from_copy") or observed.get("mode") not in ("idle", "remote")
            or guard.get("loads_admitted") is not True or guard.get("fresh") is not True
            or scan.get("ok") is not True):
        return dict(result, reason="live_admission_unavailable")
    result["observed_at"] = observed.get("observed_at")
    devices = {c["index"]: c.get("name") for c in scan.get("cards", [])
               if c.get("identity_stable") is True and "cuda" in c.get("runtime_backends", [])}
    for score in sorted(scores, key=lambda s: (-s["score"], s["model"])):
        model = score["model"]
        if score["score"] == 0:
            result["excluded"].append({"model": model, "reason": "no_successful_tasks"})
            continue
        # The wide Harness policy was evaluated with 64K available per reviewer.
        required_size = max(size, 65536) if task == "repository_review" else size
        shapes = [s for s in evidence.get("single_gpu_recall", [])
                  if s["model"] == model and s["profile"] == request.get("profile", s["profile"])
                  and s["slots"] >= count and s["context_per_slot"] >= required_size
                  and s["verified_input_tokens"] >= depth]
        reason = "no_tested_shape"
        for shape in sorted(shapes, key=lambda s: (s["slots"] * s["context_per_slot"], s["profile"])):
            total = shape["slots"] * shape["context_per_slot"]
            try:
                fit = await manager.fit_model(model, use="chat", profile=shape["profile"],
                                              ctx=total, parallel=shape["slots"], runtime_override=True)
            except ManagerError as exc:
                if exc.status >= 500:
                    raise
                reason = "fit_refused"
                continue
            ids = fit.get("gpus") or []
            if (not result["source_sha256"] or fit.get("source_sha256") != result["source_sha256"]):
                raise ManagerError(503, "Model library changed while planning. Refresh and retry.")
            if (fit.get("fits") is not True or fit.get("ctx") != total or len(ids) != 1
                    or fit.get("parallel") != shape["slots"] or fit.get("per_slot_ctx") != shape["context_per_slot"]
                    or fit.get("runtime_backend") != "cuda" or fit.get("placement", "gpu") != "gpu"
                    or devices.get(ids[0]) != shape["gpu_name"] or fit.get("tensor_split")
                    or fit.get("registry_profile") != shape["profile"]):
                reason = "tested_layout_unavailable"
                continue
            result["alternatives"].append({
                "model": model, "profile": shape["profile"], "score": score["score"],
                "comparison_group": score["comparison_group"], "gpu_ids": ids,
                "parallel": shape["slots"], "total_context": total,
                "context_per_slot": shape["context_per_slot"],
                "verified_input_tokens": shape["verified_input_tokens"],
                "quality_evidence": score["evidence_id"], "capacity_evidence": shape["evidence_id"],
            })
            break
        else:
            result["excluded"].append({"model": model, "reason": reason})
    if not result["alternatives"]:
        return dict(result, reason="no_qualified_live_fit")
    result["recommendation"] = result["alternatives"][0]
    return result
