#!/usr/bin/env python3
"""Orchestration-owned read-only accelerator telemetry (accelerator-telemetry/1)."""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def read(path: Path, scale: float = 1) -> float | None:
    try:
        return float(path.read_text().strip()) * scale
    except (OSError, ValueError):
        return None


def nvidia() -> list[dict]:
    fields = "index,uuid,pci.bus_id,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks.sm,memory.used,memory.total"
    try:
        result = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=10, check=True)
    except FileNotFoundError:
        return []
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"nvidia-smi failed: {exc.stderr.strip()}") from exc
    devices = []
    for line in result.stdout.splitlines():
        row = [part.strip() for part in line.split(",")]
        if len(row) != 10:
            raise RuntimeError(f"invalid nvidia-smi row: {line}")
        index, uuid, pci, power, power_limit, temp, util, clock, used, total = row
        def value(raw: str, scale: float = 1) -> float | None:
            return None if raw in ("", "N/A", "[Not Supported]") else float(raw) * scale
        used_mib, total_mib = value(used), value(total)
        devices.append({"id": f"nvidia:{uuid}", "vendor": "nvidia", "api": "cuda",
                        "legacy_index": int(index), "pci_bus": pci.lower(),
                        "power_w": value(power), "power_source": "nvidia-smi:power.draw",
                        "power_cap_w": value(power_limit),
                        "temperature_c": value(temp),
                        "utilization_pct": value(util), "clock_mhz": value(clock),
                        "memory_used_bytes": int(used_mib * 1048576) if used_mib is not None else None,
                        "memory_total_bytes": int(total_mib * 1048576) if total_mib is not None else None})
    return devices


def active_dpm_clock(path: Path) -> float | None:
    try:
        rows = path.read_text().splitlines()
    except OSError:
        return None
    for row in rows:
        if "*" in row:
            try:
                return float(row.split(":", 1)[1].split("Mhz", 1)[0].strip())
            except (IndexError, ValueError):
                return None
    return None


def labeled_temperatures(sensor: Path) -> dict[str, float]:
    temperatures = {}
    for source in sorted(sensor.glob("temp*_input")):
        value = read(source, 1e-3)
        if value is None:
            continue
        label_path = source.with_name(source.name.replace("_input", "_label"))
        try:
            label = label_path.read_text().strip().lower()
        except OSError:
            label = source.name.split("_")[0]
        temperatures[label] = value
    return temperatures


def amd(root: Path = Path("/sys/class/drm")) -> list[dict]:
    devices = []
    for render in sorted(root.glob("renderD[0-9]*")):
        node = render / "device"
        try:
            if (node / "vendor").read_text().strip().lower() != "0x1002":
                continue
        except OSError:
            continue
        pci = node.resolve().name.lower()
        hwmons = sorted((node / "hwmon").glob("hwmon*"))
        sensor = hwmons[0] if hwmons else None
        used, total = read(node / "mem_info_vram_used"), read(node / "mem_info_vram_total")
        temperatures = labeled_temperatures(sensor) if sensor else {}
        power = read(sensor / "power1_average", 1e-6) if sensor else None
        power_source = "power1_average" if power is not None else None
        if power is None and sensor:
            power = read(sensor / "power1_input", 1e-6)
            power_source = "power1_input" if power is not None else None
        devices.append({"id": f"amd:{pci}", "vendor": "amd", "api": "vulkan",
                        "pci_bus": pci, "render_node": f"/dev/dri/{render.name}",
                        "power_w": power, "power_source": power_source,
                        "temperature_c": temperatures.get("edge", read(sensor / "temp1_input", 1e-3) if sensor else None),
                        "temperatures_c": temperatures,
                        "power_cap_w": read(sensor / "power1_cap", 1e-6) if sensor else None,
                        "utilization_pct": read(node / "gpu_busy_percent"),
                        "clock_mhz": active_dpm_clock(node / "pp_dpm_sclk"),
                        "memory_clock_mhz": active_dpm_clock(node / "pp_dpm_mclk"),
                        "memory_used_bytes": int(used) if used is not None else None,
                        "memory_total_bytes": int(total) if total is not None else None})
    return devices


def snapshot(selection: str = "all") -> dict:
    requested = [part.strip() for part in selection.split(",")]
    if not requested or any(not part for part in requested) or len(requested) != len(set(requested)):
        raise ValueError("device selection must contain unique nonempty IDs")
    if selection != "all" and any(not (part.isdecimal() or part.startswith(("nvidia:", "amd:")))
                                  for part in requested):
        raise ValueError("use vendor-qualified device IDs")
    devices = (nvidia() if selection == "all" or any(
        x.isdecimal() or x.startswith("nvidia:") for x in requested) else [])
    devices += amd() if selection == "all" or any(x.startswith("amd:") for x in requested) else []
    aliases = {str(d["legacy_index"]): d for d in devices if d["vendor"] == "nvidia"}
    by_id = {d["id"]: d for d in devices}
    if selection != "all":
        missing = [x for x in requested if x not in aliases and x not in by_id]
        if missing:
            raise RuntimeError(f"selected devices unavailable: {missing}")
        devices = [aliases[x] if x in aliases else by_id[x] for x in requested]
    return {"schema": "accelerator-telemetry/1",
            "observed_at": datetime.now(timezone.utc).isoformat(), "devices": devices}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", default="all")
    args = parser.parse_args()
    try:
        print(json.dumps(snapshot(args.selection)))
    except (RuntimeError, ValueError) as exc:
        parser.exit(2, f"telemetry unavailable: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
