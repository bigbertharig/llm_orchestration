"""Extract advisory task scores and tested fixed-slot shapes, never commands."""
import re

FIELDS = set("model profile task slots context_per_slot verified_input_tokens status evidence_id evidence_sha256 score comparison_group layout gpu_name".split())


def project(artifact, models):
    data = artifact.get("scenario_library", {"schema": "model-scenarios/1", "rows": []})
    if (not isinstance(data, dict) or data.get("schema") != "model-scenarios/1"
            or not isinstance(data.get("rows"), list) or len(data["rows"]) > 4096):
        raise ValueError("invalid scenario library")
    scores, shapes, seen = [], [], set()
    for r in data["rows"]:
        if not isinstance(r, dict) or set(r) != FIELDS:
            raise ValueError("invalid scenario fields")
        def ident(v):
            return isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", v)
        if (not all(ident(r[k]) for k in ("model", "task", "evidence_id", "layout"))
                or not isinstance(r["evidence_sha256"], str)
                or not re.fullmatch("[a-f0-9]{64}", r["evidence_sha256"])
                or r["status"] not in ("qualified", "incomplete", "failed")
                or not all(type(r[k]) is int and 0 <= r[k] <= 2**24
                           for k in ("context_per_slot", "verified_input_tokens", "slots"))):
            raise ValueError("invalid scenario identity or size")
        entry = models.get(r["model"])
        if not entry:
            raise ValueError("unknown scenario model")
        if entry.get("status") != "active" or entry.get("in_testing") or r["status"] != "qualified":
            continue
        ref = {k: r[k] for k in ("model", "evidence_id", "evidence_sha256")}
        if r["layout"] == "model_only":
            key = (r["model"], r["task"], r["comparison_group"])
            if (r["profile"] != "*" or any(r[k] for k in ("slots", "context_per_slot", "verified_input_tokens"))
                    or not ident(r["comparison_group"]) or type(r["score"]) not in (int, float)
                    or not 0 <= r["score"] <= 1 or key in seen):
                raise ValueError("invalid or duplicate task score")
            seen.add(key)
            scores.append(dict(ref, task=r["task"], score=r["score"], comparison_group=r["comparison_group"]))
        elif r["layout"] == "single_gpu" and r["task"] == "recall":
            if (not ident(r["profile"]) or r["profile"] not in entry["profiles"]
                    or not isinstance(r["gpu_name"], str) or not 1 <= len(r["gpu_name"]) <= 128
                    or not 1 <= r["slots"] <= 128
                    or not 0 < r["verified_input_tokens"] <= r["context_per_slot"]
                    or r["score"] is not None):
                raise ValueError("invalid fixed slot shape")
            shapes.append({**ref, **{k: r[k] for k in (
                "profile", "slots", "context_per_slot", "verified_input_tokens", "gpu_name")}})
    return {"scores": scores, "single_gpu_recall": shapes}
