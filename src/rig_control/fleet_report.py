"""Report one explicitly paired Orchestration device to Gateway Fleet."""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import shutil
import socket
import subprocess
import time
from uuid import uuid4
from urllib.parse import quote, urlsplit

import httpx

from .node_contract import Node


def gateway_origin(url):
    parsed = urlsplit(url)
    secure = parsed.scheme == "https" or (
        parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    )
    if not (secure and parsed.hostname and parsed.username is None and parsed.password is None
            and parsed.path in {"", "/"} and not parsed.query and not parsed.fragment):
        raise ValueError("Use an HTTPS Gateway origin or an HTTP loopback tunnel")
    return url.rstrip("/")


def gpu_inventory():
    """Read visible NVIDIA devices for the monitoring-only quick install."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"state": "limited", "mode": "hardware monitor"}
    try:
        report = subprocess.run(
            [executable, "--query-gpu=name,memory.total,memory.used,temperature.gpu,utilization.gpu",
             "--format=csv,noheader,nounits"],
            check=True, text=True, capture_output=True, timeout=5,
        )
        devices = []
        for name, *values in csv.reader(report.stdout.splitlines(), skipinitialspace=True):
            numbers = [int(value.strip()) if value.strip().lstrip("-").isdigit() else None
                       for value in values]
            if len(numbers) == 4:
                devices.append(dict(zip(("total_mib", "used_mib", "temp_c", "util_pct"), numbers),
                                    name=name.strip()[:32]))
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"state": "limited", "mode": "hardware monitor"}
    return {"state": "online" if devices else "limited", "gpus": len(devices),
            "mode": "hardware monitor", "devices": devices}


async def controller_inventory(manager):
    status = await manager.status()
    if status.get("from_copy") or (status.get("rig") or {}).get("reachable") is False:
        return {"state": "unreachable", "mode": "controller"}
    cards = status.get("gpus") or []
    limited = ((status.get("guard") or {}).get("loads_admitted") is False
               or (status.get("gpu_scan") or {}).get("ok") is False)
    devices = []
    for card in cards:
        observed = card.get("observed") or {}
        devices.append({"name": str(card.get("name") or "GPU")[:32], "total_mib": card.get("vram_mb"),
                        "used_mib": observed.get("used_mb"), "temp_c": observed.get("temp_c"),
                        "util_pct": observed.get("util_pct")})
    plan = status.get("plan") or {}
    return {"state": "limited" if limited else "online",
            "mode": "controller", "gpus": len(cards), "devices": devices,
            "free_gpus": sum(card.get("verdict") == "free" for card in cards),
            "loaded_models": sum(profile.get("state") == "ready"
                                 for profile in (status.get("profiles") or {}).values()),
            "active_jobs": sum(item.get("state") in {"queued", "running"} for item in plan.get("items", []))}


async def announce(url, node_id, read_inventory, *, once=False):
    target = gateway_origin(url) + "/v1/fleet/rigs/" + quote(Node(node_id).node_id, safe="") + "/heartbeat"
    token_file = os.environ.get("ORCHESTRATION_FLEET_TOKEN_FILE")
    headers = {}
    if token_file:
        from pathlib import Path
        headers["Authorization"] = "Bearer " + Path(token_file).read_text(encoding="utf-8").strip()
    async with httpx.AsyncClient(headers=headers, timeout=6, trust_env=False) as client:
        while True:
            try:
                report = await asyncio.wait_for(read_inventory(), timeout=10)
                response = await client.post(target, json=report)
                response.raise_for_status()
            except Exception:
                if once:
                    raise
            if once:
                return
            await asyncio.sleep(10)


async def advertise(node_id, read_inventory, *, once=False):
    from zeroconf import IPVersion, ServiceInfo
    from zeroconf.asyncio import AsyncZeroconf

    node = Node(node_id)
    service_type = "_llm-rig._tcp.local."
    # The service carries a Fleet snapshot. It offers no control port.
    instance = uuid4().hex
    publisher = AsyncZeroconf(ip_version=IPVersion.V4Only)
    service = None
    try:
        while True:
            try:
                report = await asyncio.wait_for(read_inventory(), timeout=10)
            except Exception:
                report = {"state": "unreachable", "mode": "controller"}
            cards = report.pop("devices", [])[:8]
            properties = {"node": node.node_id, "report": json.dumps(report),
                          "tick": str(int(time.monotonic()))}
            for index, card in enumerate(cards):
                properties[f"gpu{index}"] = json.dumps(card, ensure_ascii=False, separators=(",", ":"))
            info = ServiceInfo(service_type, f"{instance}.{service_type}", port=0,
                               properties=properties,
                               server=f"{instance}.local.", host_ttl=45, other_ttl=45)
            if service is None:
                await publisher.async_register_service(info)
            else:
                await publisher.async_update_service(info)
            service = info
            if once:
                return
            await asyncio.sleep(10)
    finally:
        if service:
            await publisher.async_unregister_service(service)
        await publisher.async_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", default=os.getenv("ORCHESTRATION_FLEET_GATEWAY"))
    parser.add_argument("--node", default=os.getenv("ORCHESTRATION_NODE_ID") or socket.gethostname().lower())
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    async def inventory():
        return await asyncio.to_thread(gpu_inventory)

    if args.once:
        print(json.dumps(gpu_inventory()))
        return
    asyncio.run(announce(args.gateway, args.node, inventory)
                if args.gateway else advertise(args.node, inventory))


if __name__ == "__main__":
    main()
