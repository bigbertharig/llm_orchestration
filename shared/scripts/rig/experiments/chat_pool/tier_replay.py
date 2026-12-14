"""Offline comparison of matched RAM and peer observations. No lease authority."""
from math import isfinite
from statistics import median


def recommend(pairs, *, profile, repark):
    """Compare complete measured windows only. Never scale short decodes linearly.

    The caller groups by host inventory generation, backend/build, model hash,
    card layout, concurrency, occupied depth and generation budget. The profile
    is the fingerprint of that complete group. Each pair uses the same state.
    """
    def hold(reason):
        return dict(preference=None, reason=reason, authorized=False)

    if not isinstance(profile, str) or not profile.strip() or type(repark) is not bool:
        return hold("invalid_request")
    phases = ["restore_ms", "decode_ms"]
    if repark:
        phases.extend(["save_ms", "park_ms"])
    costs = {"ram": [], "peer": []}
    seen = set()
    for pair in pairs:
        if not isinstance(pair, dict) or pair.get("profile") != profile:
            return hold("profile_mismatch")
        sample = pair.get("sample")
        if not isinstance(sample, str) or not sample.strip() or sample in seen:
            return hold("invalid_sample")
        seen.add(sample)
        if any(pair.get(k) is not True for k in ("parity", "recall", "cleanup")):
            return hold("quality_gate")
        for tier in costs:
            data = pair.get(tier)
            if not isinstance(data, dict):
                return hold("missing_tier")
            values = [data.get(k) for k in phases]
            if any(type(v) not in (float, int) or not 0 < v <= 1e12 or not isfinite(v)
                   for v in values):
                return hold("missing_or_invalid_timing")
            costs[tier].append(sum(values))
    if len(seen) < 2:
        return hold("insufficient_pairs")
    winners = {("ram" if a < b else "peer" if b < a else None)
               for a, b in zip(costs["ram"], costs["peer"])}
    if len(winners) != 1 or None in winners:
        return hold("inconsistent")
    return dict(preference=winners.pop(), reason="matched_windows", authorized=False,
                pairs=len(seen), median_ms={k: median(v) for k, v in costs.items()})
