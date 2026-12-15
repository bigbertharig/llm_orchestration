#!/usr/bin/env python3
"""Persist GPU-host health samples on an independent witness machine."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def snapshot() -> dict:
    from accelerator_telemetry import amd

    devices = amd()
    expected = {"amd:0000:0b:00.0", "amd:0000:13:00.0"}
    present = {device["id"] for device in devices}
    sensor_faults = [
        {"id": device["id"], "temperature_c": device.get("temperature_c"),
         "power_w": device.get("power_w")}
        for device in devices
        if (device.get("temperature_c") is not None and device["temperature_c"] >= 250)
        or (device.get("power_w") is not None and device["power_w"] >= 1000)
    ]
    return {
        "schema": "rig-diagnostic-snapshot/1",
        "observed_at": utc_now(),
        "hostname": os.uname().nodename,
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "uptime_s": float(Path("/proc/uptime").read_text().split()[0]),
        "load_average": os.getloadavg(),
        "amd_devices": devices,
        "missing_amd_ids": sorted(expected - present),
        "sensor_faults": sensor_faults,
    }


def write_record(path: Path, row: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    daily = path.with_name(f"{path.stem}-{utc_now()[:10]}{path.suffix}")
    with daily.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row, separators=(",", ":")) + "\n")
        output.flush()
        os.fsync(output.fileno())
    return daily


def watch(args: argparse.Namespace) -> int:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3",
        "-o", "ServerAliveInterval=2", "-o", "ServerAliveCountMax=2",
        args.host, "python3", args.remote_script, "snapshot",
    ]
    count = 0
    while not args.max_samples or count < args.max_samples:
        started = time.monotonic()
        row = {"schema": "rig-witness-sample/1", "witness_at": utc_now(),
               "host": args.host}
        try:
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=args.timeout)
            row["duration_s"] = round(time.monotonic() - started, 3)
            row["reachable"] = result.returncode != 255
            if result.returncode:
                row["error"] = result.stderr.strip()[-500:]
                row["exit_code"] = result.returncode
            else:
                row["snapshot"] = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            row["reachable"] = True
            row["error"] = f"invalid snapshot JSON: {exc}"
        except (OSError, subprocess.TimeoutExpired) as exc:
            row["reachable"] = False
            row["error"] = str(exc)[-500:]
        snap = row.get("snapshot", {})
        if snap.get("sensor_faults") or snap.get("missing_amd_ids"):
            row["fault_stop"] = True
        write_record(args.output, row)
        if row.get("fault_stop"):
            return 0
        count += 1
        time.sleep(max(0, args.interval - (time.monotonic() - started)))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("snapshot")
    marker = sub.add_parser("mark")
    marker.add_argument("--output", type=Path, required=True)
    marker.add_argument("--event", required=True)
    marker.add_argument("--detail", default="")
    watcher = sub.add_parser("watch")
    watcher.add_argument("--host", default="gpu")
    watcher.add_argument("--remote-script",
                         default=str(Path.home() / "llm_orchestration/scripts/rig_crash_witness.py"))
    watcher.add_argument("--output", type=Path, required=True)
    watcher.add_argument("--interval", type=float, default=2)
    watcher.add_argument("--timeout", type=float, default=8)
    watcher.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "snapshot":
        print(json.dumps(snapshot(), separators=(",", ":")))
        return 0
    if args.mode == "mark":
        path = write_record(args.output, {"schema": "rig-witness-event/1",
                                         "witness_at": utc_now(), "event": args.event,
                                         "detail": args.detail})
        print(path)
        return 0
    if args.interval <= 0 or args.timeout <= 0 or args.max_samples < 0:
        parser.error("interval and timeout must be positive; max-samples cannot be negative")
    return watch(args)


if __name__ == "__main__":
    sys.exit(main())
