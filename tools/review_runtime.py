"""Inspect a compact runtime candidate offline. No state changes or launcher access."""
import argparse
import hashlib
import json
import re
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "model_catalog.json"
HASHES = {"build_sha256", "settings_sha256", "hardware_sha256", "model_sha256", "receipt_sha256"}


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def review(raw, models):
    if len(raw) > 16384:
        raise ValueError("oversize evidence")
    data = json.loads(raw, object_pairs_hook=unique)
    if (not isinstance(data, dict) or set(data) != HASHES | {
            "schema", "engine", "run_id", "model", "phase", "points"}
            or data["schema"] != "runtime-evidence/1"):
        raise ValueError("invalid evidence fields or schema")
    for k in HASHES | {"model", "run_id"}:
        pattern = "[a-f0-9]{64}" if k in HASHES else "[a-zA-Z0-9][a-zA-Z0-9._:+-]{0,127}"
        if not isinstance(data[k], str) or not re.fullmatch(pattern, data[k]):
            raise ValueError(f"invalid {k}")
    engine, phase = data["engine"], data["phase"]
    if (engine, phase) not in (("strata", "9B"), ("strata", "9C"),
                                ("magnitude", "trial"), ("custom", "trial")):
        raise ValueError("unsupported trial type")
    points = data["points"]
    if not isinstance(points, list) or not 1 <= len(points) <= 128:
        raise ValueError("missing or excessive trial points")
    seen = set()
    for point in points:
        if (not isinstance(point, list) or len(point) != 3
                or any(type(i) is not int or not 0 < i <= 2**31-1 for i in point)):
            raise ValueError("invalid trial point")
        n, slots, count = point
        if ((n, slots) in seen or (phase == "9C" and (slots, count) != (1, 2))
                or (phase == "9B" and (slots != count or n % 1000 or
                                       n != points[0][0]))):
            raise ValueError("inconsistent trial coverage")
        seen.add((n, slots))
    entry = models.get(data["model"])
    if not entry:
        raise ValueError("unknown model")
    return dict(candidate=data, bundle_sha256=hashlib.sha256(raw).hexdigest(),
                decision="review_required", executable=False,
                loading_state=(entry.get("loading_stage") or {}).get("state"),
                registered_strata_pack=bool(entry.get("strata")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    try:
        with args.bundle.open("rb") as stream:
            report = review(stream.read(16385), json.loads(CATALOG.read_bytes())["models"])
        print(json.dumps(report, indent=2))
    except (ValueError, KeyError, OSError, RecursionError) as exc:
        parser.error(str(exc))
