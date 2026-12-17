"""Orchestration approvals live outside the imported Benchmarking snapshot."""
import hashlib
import json

# Canonical projections reviewed against the original experiments. An empty
# placement list withdraws rankings without requiring a new approval.
PLACEMENT_SHA256 = "eee047d01d2484ea9a661fdd750b8c0b460d47b36bd42b10df976f1fd586965c"
ADMISSION_SHA256 = {
    "qwen35_shared_1060": "9dcfb183d6589cebd0b31497086e9600847e33344c869e7d6e5709ae1a180183",
    "nemotron74_shared_1060": "5bc658117e3a52c27e6d6fc1d01424b790e121eb016095f4abcd8b6e0d5624f5",
    "qwen35_headless_worker_pool": "336ffd643a9910609c096fdf106a19ef5d5a86f6b5f710ae207f01f7b8e8eb77",
}


def digest(value):
    try:
        data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError, RecursionError):
        return None
    return hashlib.sha256(data.encode()).hexdigest()


def approved_placements(rows):
    return isinstance(rows, list) and (not rows or digest(rows) == PLACEMENT_SHA256)


def approved_admission(name, candidate):
    return name in ADMISSION_SHA256 and digest(candidate) == ADMISSION_SHA256[name]


def verify(snapshot):
    if not approved_placements(snapshot["registry"].get("placement_evidence", [])):
        raise ValueError("unreviewed placement evidence; check the Orchestration approval")
    candidates = snapshot.get("subagent_catalog", {}).get("candidates", {})
    for name in ADMISSION_SHA256:
        if name in candidates and not approved_admission(name, candidates[name]):
            raise ValueError(f"unreviewed shared admission profile: {name}")
