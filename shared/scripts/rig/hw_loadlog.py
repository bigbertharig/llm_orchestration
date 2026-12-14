"""What a llama-server load actually got, read from its startup log. Rig-side, pure (no I/O).

The controller plans a load from the GGUF (llm-gateway `manager/fit.py`); the rig checks the result
against llama.cpp's own numbers:
- llama.cpp's fit projection per device, printed before any weights load (`common_params_fit_impl`);
- layers offloaded (`load_tensors: offloaded N/M layers to GPU`): fewer than all means part of the
  model runs on the CPU, which the rig refuses;
- the context it allocated (`llama_context: n_ctx`) and the model, KV and compute buffers per device.
CUDA and Vulkan device names are mapped to the explicit runtime device order for managed loads.
"""

from __future__ import annotations

import re
from typing import Any

_PROJ = re.compile(r"common_params_fit_impl:\s+- (CUDA|Vulkan)(\d+) \(.*?\)\s*:\s+(\d+) total,\s+(\d+) used,\s+(-?\d+) free")
_BUF = re.compile(r"(CUDA\d+|Vulkan\d+|CPU_Mapped|CPU|CUDA_Host|Vulkan_Host) (model|KV|compute) buffer size =\s+([\d.]+) MiB")
_OFFLOAD = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
_CTX = re.compile(r"llama_context: n_ctx\s+=\s+(\d+)")
_ERR = re.compile(r"( E |error|failed|out of memory|cannot meet)", re.IGNORECASE)


_DEVICE = re.compile(r"using device ((?:CUDA|Vulkan)\d+)\b[^\n]*?\(([0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])\)")


def placement_error(entry: dict, info: dict) -> str | None:
    """Mixed/AMD loads must prove physical identity and weights even with host layers."""
    if entry.get("runtime_backend") not in ("vulkan", "cuda_vulkan"):
        return None
    mapping = entry.get("accelerator_mapping") or []
    if not mapping or [row["device_id"] for row in mapping] != entry.get("gpus"):
        return "missing accelerator mapping"
    weights = {c["gpu"] for c in info["cards"] if c["model_mb"] > 0}
    for row in mapping:
        device = row["runtime_device"]
        expected = str(row.get("pci_bus") or "").lower().lstrip("0")
        observed = info.get("device_buses", {}).get(device, "").lower().lstrip("0")
        if not expected or observed != expected:
            return f"{device} physical identity unverified"
        if row["device_id"] not in weights:
            return f"{device} has no measured model allocation"
    return None


def parse(log: str, gpus: list[int] | None = None,
          runtime_devices: list[str] | None = None) -> dict[str, Any]:
    """{offloaded, layers, full_offload, n_ctx, projection[], cards[], host_mb, errors[]}."""
    gpus = list(gpus or [])
    mapping = dict(zip(runtime_devices or [f"CUDA{i}" for i in range(len(gpus))], gpus))
    name = lambda dev: mapping.get(dev, dev)  # noqa: E731  (runtime device -> rig GPU id)
    projection, buffers, errors = [], {}, []
    first_projection_seen = set()
    for line in log.splitlines():
        m = _PROJ.search(line)
        if m:
            dev = m.group(1) + m.group(2)
            if dev not in first_projection_seen:  # the projection with the requested parameters
                first_projection_seen.add(dev)
                projection.append({"gpu": name(dev), "total_mb": int(m.group(3)),
                                   "projected_mb": int(m.group(4)), "free_mb": int(m.group(5))})
            continue
        for dev_name, kind, mib in _BUF.findall(line):
            buffers.setdefault(dev_name, {})[kind] = buffers.setdefault(dev_name, {}).get(kind, 0.0) + float(mib)
        if _ERR.search(line) and "common_params_fit_impl: (for bugs" not in line:
            errors.append(line.strip()[-300:])
    off = _OFFLOAD.search(log)
    ctxs = _CTX.findall(log)
    cards = []
    for dev_name in (runtime_devices or sorted((d for d in buffers if re.fullmatch(r"(CUDA|Vulkan)\d+", d)))):
        b = buffers.get(dev_name, {})
        if not b:
            continue
        cards.append({"gpu": name(dev_name), "model_mb": round(b.get("model", 0)),
                      "kv_mb": round(b.get("KV", 0)), "compute_mb": round(b.get("compute", 0)),
                      "total_mb": round(sum(b.values()))})
    host = sum(v for d in ("CPU_Mapped", "CPU", "CUDA_Host", "Vulkan_Host") for v in buffers.get(d, {}).values())
    return {
        "device_buses": dict(_DEVICE.findall(log)),
        "offloaded": int(off.group(1)) if off else None,
        "layers": int(off.group(2)) if off else None,
        "full_offload": bool(off) and off.group(1) == off.group(2),
        "n_ctx": int(ctxs[-1]) if ctxs else None,
        "projection": projection,
        "projected_short": [p for p in projection if p["free_mb"] < 0],
        "cards": cards,
        "host_mb": round(host),
        "errors": errors[-8:],
    }


def summary(info: dict[str, Any]) -> str:
    """One readable paragraph for a failed or refused load."""
    parts = []
    if info.get("projected_short"):
        parts.append("llama.cpp projects these cards short: " + ", ".join(
            f"GPU {p['gpu']} {p['projected_mb']} of {p['total_mb']} MiB ({-p['free_mb']} MiB over)"
            for p in info["projected_short"]))
    if info.get("offloaded") is not None and not info.get("full_offload"):
        parts.append(f"only {info['offloaded']}/{info['layers']} layers on the GPUs")
    if info.get("errors"):
        parts.append("log: " + " | ".join(info["errors"][-3:]))
    return "; ".join(parts) or "no fit information in the log"
