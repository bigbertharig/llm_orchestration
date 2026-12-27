#!/usr/bin/env python3
"""Rig mode selector. Runs on the GPU rig; other machines call it over SSH.

    ssh rig rig status [--json]
    ssh rig rig start remote [profile ...] [--force]
    ssh rig rig start remote <id> --spec JSON --gpus G --port P   any model, placed by the rig manager
    ssh rig rig stop [profile ...]

One mode at a time. Boot leaves the rig idle (nothing running, no model on any GPU).
`start` refuses while a different mode is active unless --force is given.
Load modes are additive: `start remote <id>` loads that profile onto free GPUs that match
its requirements, alongside profiles already loaded. `stop <id>` unloads one profile; the last one
returns the rig to idle. A manager load spec's use picks the load mode: `benchmark` runs in `bench`,
anything else (chat, worker, published profiles) in `remote` (isolated modes, 2026-10-23: each mode owns
every card while active; benchmarking/docker/CAMPAIGN_RUNNER_REFACTOR.md).
Rig operations: shared/scripts/rig/README.md
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from filelock import Timeout as FileLockTimeout

# Rig-local tree: the checkout this file lives in (<LOCAL>/scripts/rig/rig.py). State, config,
# catalog, profiles and the runtime script come from here, so idle/remote never need the network.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hw_jobs  # noqa: E402  (rig-side detached jobs, beside this file)
import hw_state  # noqa: E402  (rig-side lease and claim record, beside this file)
import hw_guard  # noqa: E402  (rig-side power/thermal/memory guard and load admission, beside this file)
import hw_plan  # noqa: E402  (active controller + queue of what to do next; rig-plan.service works through it)
import hw_loadlog  # noqa: E402  (what a load actually got: llama.cpp fit projection, offload, ctx, buffers)
import accelerator_inventory  # noqa: E402  (AMD PCI and render-node discovery)
import accelerator_policy  # noqa: E402  (generic capability and runtime-device mapping)
import hw_power  # noqa: E402  (rig-local power policy)
import model_fit  # noqa: E402  (rig-owned model memory and placement fit)
import schedule_preview  # noqa: E402  (read-only workload placement alternatives)
import observations  # noqa: E402  (rig-owned fit calibration receipts)

LOCAL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LOCAL / "model_library"))
import orchestration_model_library  # noqa: E402
# Network storage (shared drive, later a NAS). Only the orchestration/bench stacks, the control
# policy they read, and the model archive live here; it may be missing at any time.
SHARED = Path("/mnt/shared")
STATE_PATH = LOCAL / "brain" / "rig_mode.json"
LOCK_PATH = LOCAL / "brain" / "rig_mode.lock"
CONFIG_PATH = Path(os.environ.get("RIG_SITE_CONFIG", str(LOCAL / "rig_site_config.json")))
# Remote loads require a complete manager spec; this checkout owns no gateway offer file.
RUN_RUNTIME = LOCAL / "scripts" / "llama_runtime" / "run_runtime.sh"
# GPU leases and claims are rig-local hardware state.
HW_STATE_ROOT = LOCAL / "brain" / "hw"
# The cards seen at the last boot (index, UUID, bus), so a scan can say what changed; never a requirement.
LAYOUT_PATH = HW_STATE_ROOT / "gpu_layout.json"
# Explicit on-demand scan. Unlike the boot layout, this is refreshed whenever an
# operator runs `rig scan`; consumers must check observed_at before using it.
INVENTORY_PATH = HW_STATE_ROOT / "hardware_inventory.json"

MODES = ("bench", "remote")
LOAD_MODES = ("bench", "remote")  # modes made of manager or published profile loads (additive)
# Remote profiles get the lowest free port in this range (all inside the desktop rig-llm tunnel).
REMOTE_PORTS = range(11434, 11442)
REMOTE_CONTAINER_PREFIX = "rig-remote-"
REMOTE_MEMORY_LIMIT = "20g"
STRATA_ROOT = Path(os.environ.get("RIG_STRATA_ROOT", "/data/bench-staging/strata-v0.2.10"))
if not STRATA_ROOT.is_absolute():
    raise ValueError("RIG_STRATA_ROOT must be absolute")
STRATA_CONTROL = STRATA_ROOT / "control/bin/strata"
STRATA_COMPONENTS = STRATA_ROOT / "components"
STRATA_HOME = STRATA_ROOT / "home-rig"

# A GPU counts as free for remote placement only if nearly empty (catches strays).
GPU_FREE_MAX_USED_MB = 1000
REMOTE_READY_TIMEOUT_S = 600
# A queued (detached) remote load waits this long for its turn while another load runs.
REMOTE_QUEUE_TIMEOUT_S = 1800
LOCK_WAIT_S = 5

EXIT_FAIL = 1
EXIT_BUSY = 2
EXIT_LOCKED = 3
EXIT_NO_CAPACITY = 4


class RigError(RuntimeError):
    def __init__(self, msg: str, code: int = EXIT_FAIL):
        super().__init__(msg)
        self.code = code


def say(msg: str) -> None:
    try:
        print(msg, flush=True)
    except BrokenPipeError:  # reader went away (`rig status | head`); the command itself carries on
        sys.stdout = open(os.devnull, "w")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def caller() -> str:
    # RIG_CALLER: a detached job (hw_jobs) keeps the address of whoever asked for it.
    if os.environ.get("RIG_CALLER"):
        return os.environ["RIG_CALLER"]
    ssh = os.environ.get("SSH_CLIENT", "").split()
    return ssh[0] if ssh else "local"


# ---------------------------------------------------------------- state

def read_state() -> dict:
    if not STATE_PATH.exists():
        return {"mode": "idle", "status": "idle"}
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def write_atomic(path: Path, body: str) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(path)


def save_state(state: dict) -> dict:
    body = json.dumps(state, indent=2) + "\n"
    write_atomic(STATE_PATH, body)
    return state


def write_state(**fields) -> dict:
    state = {"mode": "idle", "status": "idle", "since": now_iso(), "from": caller()}
    state.update(fields)
    return save_state(state)


class Lock:
    """Exclusive rig lock. Held only for quick state changes, never while a model loads."""

    def __enter__(self):
        self.fh = open(LOCK_PATH, "w")
        deadline = time.time() + LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except BlockingIOError:
                if time.time() >= deadline:
                    st = read_state()
                    self.fh.close()
                    raise RigError(
                        f"locked: another rig command is running "
                        f"({st.get('status')} {st.get('mode')}, from {st.get('from')})",
                        EXIT_LOCKED,
                    )
                time.sleep(0.5)

    def __exit__(self, *exc):
        self.fh.close()


# ---------------------------------------------------------------- probes

def run(cmd: list[str], check: bool = True, timeout: int | None = 60) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise RigError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}")
    return proc


def read_layout() -> dict:
    try:
        return json.loads(LAYOUT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def layout_changes(before: list[dict], now: list[dict]) -> list[str]:
    """What differs between scans, keyed by stable identity rather than address."""
    old = {g.get("device_uid") or g.get("uuid"): g for g in before if g.get("device_uid") or g.get("uuid")}
    if not old:
        return []  # nothing recorded yet (first boot with a layout): nothing to compare against
    new = {g.get("device_uid") or g.get("uuid"): g for g in now if g.get("device_uid") or g.get("uuid")}
    out = [f"gone: GPU{g['index']} {g['name']} ({g.get('bus', '?')})" for u, g in old.items() if u not in new]
    out += [f"new: GPU{g['index']} {g['name']} ({g.get('bus', '?')})" for u, g in new.items() if u not in old]
    for u in old.keys() & new.keys():
        a, b = old[u], new[u]
        if (a["index"], a.get("bus")) != (b["index"], b.get("bus")):
            out.append(f"moved: {b['name']} GPU{a['index']} ({a.get('bus', '?')}) -> GPU{b['index']} ({b.get('bus', '?')})")
    return out


def gpu_check() -> dict:
    """Scan what the rig has now. Not ok only when the driver reports a fault (a card off the bus, nvidia-smi
    failing) or sees no card: a different layout from last time, or cards the config names but this rig does
    not have, are notes, not faults. Changes are against the layout recorded at boot (`cmd_boot`)."""
    proc = run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id,memory.total,memory.used,"
         "pcie.link.gen.max,pcie.link.width.current,memory.free", "--format=csv,noheader,nounits"],
        check=False,
    )
    visible = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 9 and parts[0].isdigit():
            bus = parts[3].removeprefix("00000000:")
            legacy_id = int(parts[0])
            pci_address = "0000:" + bus
            device_uid = "nvidia:" + parts[1]
            visible.append({"index": legacy_id, "device_id": legacy_id, "legacy_id": legacy_id,
                            "device_uid": device_uid, "uuid": parts[1],
                            "identity_source": "nvidia_uuid", "identity_stable": True,
                            "name": parts[2], "vendor": "nvidia", "bus": bus, "pci_bus": pci_address,
                            "location": {"pci_address": pci_address, "render_node": None},
                            "addresses": {"legacy_id": legacy_id}, "runtime_backends": ["cuda"],
                            "total_mb": int(parts[4]), "used_mb": int(parts[5]),
                            "free_mb": int(parts[8]) if parts[8].isdigit() else 0,
                            "link_gen": int(parts[6]) if parts[6].isdigit() else None,
                            "link_width": int(parts[7]) if parts[7].isdigit() else None,
                            **pci_route(bus)})
    errors = [l.strip() for l in proc.stderr.splitlines() if l.strip()]
    if proc.returncode != 0 and not errors:
        errors = [f"nvidia-smi exited {proc.returncode}"]
    if not visible and not errors:
        errors = ["no GPU visible"]
    for card in accelerator_inventory.amd_cards():
        card.update(pci_route(card["bus"]))
        visible.append(card)
    device_uids = [card.get("device_uid") for card in visible]
    duplicates = sorted({uid for uid in device_uids if uid and device_uids.count(uid) > 1})
    if duplicates:
        errors.append(f"duplicate accelerator identity: {duplicates}")
    ids = {g["index"] for g in visible}
    layout = read_layout()
    return {"ok": not errors, "visible": visible, "ids": sorted(ids), "errors": errors[:5],
            "changes": layout_changes(layout.get("gpus", []), visible),
            "since_boot": layout.get("changes_at_boot", [])}


def pci_route(bus: str) -> dict:
    """The card's way to the CPU from sysfs: its root port, and the bridges in between (a PCIe switch on the
    board shares one uplink between its slots; on the B250 Mining Expert, slots C17/C18 sit behind a gen 1 one)."""
    try:
        parts = Path(f"/sys/bus/pci/devices/0000:{bus.lower()}").resolve().parts
    except OSError:
        return {"root_port": None, "via": []}
    hops = [p.removeprefix("0000:") for p in parts if len(p) == 12 and p.startswith("0000:") and p[7] == ":"]
    return {"root_port": hops[0] if len(hops) > 1 else None, "via": hops[1:-1]}


def link_notes(visible: list[dict]) -> list[str]:
    """Cards on a slower path than the rest: behind a switch, or trained below the best gen any card reached."""
    best = max((g["link_gen"] for g in visible if g.get("link_gen")), default=None)
    out = []
    for g in visible:
        slow = g.get("link_gen") and best and g["link_gen"] < best
        if g.get("via") or slow:
            where = f"behind a PCIe switch on root port {g['root_port']}" if g.get("via") else f"root port {g.get('root_port')}"
            out.append(f"GPU{g['index']} {g['name']} is {where}, link gen {g.get('link_gen')} x{g.get('link_width')}"
                       + (f" (others reach gen {best})" if slow else ""))
    return out


def gpu_notes(g: dict) -> list[str]:
    notes = link_notes(g["visible"])
    notes += [f"changed since boot: {c}" for c in g["changes"]]
    notes += [f"changed at boot from the last layout: {c}" for c in g["since_boot"]]
    return notes


def save_hardware_inventory(g: dict) -> dict:
    """Persist one already-observed scan; shared by boot and explicit/runtime scans."""
    inventory = {
        "schema": "rig-hardware-inventory/2",
        "observed_at": now_iso(),
        "boot_id": boot_id(),
        "generation": accelerator_policy.inventory_generation(g["visible"]),
        "ok": g["ok"],
        "errors": g["errors"],
        "notes": gpu_notes(g),
        "cards": [{k: card.get(k) for k in ("index", "device_id", "legacy_id", "device_uid", "uuid",
                                               "identity_source", "identity_stable", "name", "total_mb", "bus",
                                               "link_gen", "link_width", "root_port", "via",
                                               "vendor", "pci_bus", "render_node", "location", "addresses",
                                               "runtime_backends")}
                  for card in g["visible"]],
    }
    write_atomic(INVENTORY_PATH, json.dumps(inventory, indent=2) + "\n")
    return inventory


def cmd_scan(_args) -> int:
    """Refresh the rig-owned hardware inventory without changing leases or loads."""
    g = gpu_check()
    inventory = save_hardware_inventory(g)
    return emit({**inventory, "saved_to": str(INVENTORY_PATH)}, 0 if g["ok"] else EXIT_FAIL)


def check_gpu_ids(gpus, g: dict | None = None) -> None:
    """Refuse cards this rig does not have now (by index)."""
    g = g or gpu_check()
    unknown = sorted({int(x) for x in gpus} - set(g["ids"]))
    if unknown:
        raise hw_state.StateError("invalid", f"unknown GPU(s) {unknown}; rig has {g['ids']}")


def http_get(url: str, timeout: float = 2.0) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception:
        return 0, ""


def served_model(port: int) -> str | None:
    code, body = http_get(f"http://127.0.0.1:{port}/v1/models")
    if code != 200:
        return None
    try:
        return Path(json.loads(body)["data"][0]["id"]).name
    except Exception:
        return "?"


def live_ports() -> dict[int, str]:
    out = {}
    for port in range(11434, 11446):
        m = served_model(port)
        if m:
            out[port] = m
    return out


def running_model_containers() -> list[str]:
    proc = run(["docker", "ps", "--format", "{{.Names}}"], check=False)
    return [n for n in proc.stdout.split()
            if n == "qwen35-kv-chat-service" or n.startswith("llama-") or n.startswith(REMOTE_CONTAINER_PREFIX)]


def gpu_telemetry() -> list[dict]:
    proc = run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,power.draw,"
         "temperature.gpu,fan.speed,power.limit", "--format=csv,noheader,nounits"],
        check=False,
    )
    out = []
    for line in proc.stdout.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) != 9 or not p[0].isdigit():
            continue
        num = lambda v: float(v) if v.replace(".", "", 1).isdigit() else None  # noqa: E731
        out.append({"index": int(p[0]), "name": p[1], "total_mb": int(p[2]), "used_mb": int(p[3]),
                    "util_pct": num(p[4]), "power_w": num(p[5]), "temp_c": num(p[6]), "fan_pct": num(p[7]),
                    "power_limit_w": num(p[8])})
    return out


def llama_containers(include_stopped: bool = False) -> list[dict]:
    """Every llama-server container, whoever started it: name, GPU ids, port (running ones by default)."""
    ids = run(["docker", "ps", "-aq" if include_stopped else "-q"], check=False).stdout.split()
    if not ids:
        return []
    try:
        items = json.loads(run(["docker", "inspect", *ids], check=False, timeout=30).stdout or "[]")
    except ValueError:
        return []
    out = []
    for c in items:
        cfg = c.get("Config") or {}
        cmd = [str(x) for x in (cfg.get("Cmd") or [])]
        if not any("llama-server" in x for x in cmd + [str(x) for x in (cfg.get("Entrypoint") or [])]):
            continue
        gpus: set[int] = set()
        label_ids = (cfg.get("Labels") or {}).get("org.llm-orchestration.gpu-ids")
        if label_ids:
            gpus.update(int(d) for d in label_ids.split(",") if d.isdigit())
        for req in (c.get("HostConfig") or {}).get("DeviceRequests") or []:
            for dev in req.get("DeviceIDs") or []:
                gpus.update(int(d) for d in str(dev).split(",") if d.strip().isdigit())
        for env in cfg.get("Env") or []:
            if env.startswith("NVIDIA_VISIBLE_DEVICES="):
                gpus.update(int(d) for d in env.split("=", 1)[1].split(",") if d.strip().isdigit())
        port = next((int(cmd[i + 1]) for i, a in enumerate(cmd[:-1]) if a == "--port" and cmd[i + 1].isdigit()), None)
        st = c.get("State") or {}
        out.append({"name": str(c.get("Name", "")).lstrip("/"), "gpus": sorted(gpus), "port": port,
                    "started_at": st.get("StartedAt"), "running": bool(st.get("Running")),
                    "exit_code": st.get("ExitCode"), "oom_killed": bool(st.get("OOMKilled")),
                    "finished_at": st.get("FinishedAt"), "error": st.get("Error") or ""})
    return out


def _docker_time(value: str | None) -> datetime | None:
    """Docker's RFC 3339 UTC time (nanoseconds) as a local datetime; None for unset."""
    if not value or value.startswith("0001-"):
        return None
    try:
        return datetime.fromisoformat(value[:19] + "+00:00").astimezone().replace(tzinfo=None)
    except ValueError:
        return None


def why_runtime(port: int | None = None, container: str | None = None) -> dict:
    """Why a llama runtime is down: its container state, rig guard actions against it, and
    earlyoom / kernel OOM kills since it started. The newest container for the port or name wins."""
    found = [c for c in llama_containers(include_stopped=True)
             if (container and c["name"] == container) or (port is not None and c["port"] == port)]
    if not found:
        return {"found": False, "summary": f"no llama container for {container or f':{port}'} "
                                           "(it was removed; the launcher's own log has its last output)"}
    c = max(found, key=lambda x: x.get("started_at") or "")
    started = _docker_time(c.get("started_at")) or datetime.now()
    guard = []
    if hw_guard.EVENTS_PATH.exists():
        for line in hw_guard.EVENTS_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            if line[:19] >= started.isoformat(timespec="seconds") and (
                    c["name"] in line or "-> critical" in line):
                guard.append(line)
    since = started.strftime("%Y-%m-%d %H:%M:%S")
    kills = [l for l in run(["sudo", "-n", "journalctl", "-u", "earlyoom", "--since", since, "-o", "cat"],
                            check=False).stdout.splitlines() if "sending" in l.lower() or "kill" in l.lower()]
    kills += [l for l in run(["sudo", "-n", "journalctl", "-k", "--since", since, "-o", "cat"],
                             check=False).stdout.splitlines() if "killed process" in l.lower()]
    logs = run(["docker", "logs", "--tail", "5", c["name"]], check=False)
    if c["running"]:
        summary = f"{c['name']} is still running"
    elif any(c["name"] in g and "stopped" in g for g in guard):
        summary = f"{c['name']} was stopped by the rig guard to free RAM"
    elif c["oom_killed"]:
        summary = f"{c['name']} was OOM-killed (container memory limit)"
    elif kills:
        summary = f"{c['name']} exited ({c['exit_code']}); an OOM killer acted while it ran"
    else:
        summary = f"{c['name']} exited with code {c['exit_code']}" + (f": {c['error']}" if c["error"] else "")
    return {"found": True, "summary": summary, "container": c, "guard_events": guard[-5:],
            "oom_kills": kills[-5:], "log_tail": (logs.stdout + logs.stderr).strip().splitlines()[-5:]}


# ---------------------------------------------------------------- stop

def strata_env() -> dict[str, str]:
    return {**os.environ, "STRATA_HOME": str(STRATA_HOME),
            "STRATA_COMPONENTS_DIR": str(STRATA_COMPONENTS), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}


def stop_strata() -> None:
    proc = subprocess.run([str(STRATA_CONTROL), "launch", "--stop", "--output", "json"],
                          env=strata_env(), capture_output=True, text=True, timeout=90)
    if proc.returncode:
        raise RigError(f"Strata stop failed ({proc.returncode}): {proc.stderr[-800:]}")


def stop_everything() -> None:
    """Stop any mode and return to idle. Caller holds the lock."""
    kv_state = LOCAL / "brain" / "kv_chat_mode.json"
    if kv_state.exists():
        say("  stopping shared-weight KV chat service")
        run([sys.executable, str(LOCAL / "scripts/rig/kv_chat_control.py"), "stop"], timeout=90)
    if any(e.get("backend") == "strata" for e in read_state().get("profiles", {}).values()):
        stop_strata()
    # Remove managed llama containers before returning to idle.
    for name in running_model_containers():
        say(f"  removing container {name}")
        run(["docker", "rm", "-f", name], check=False, timeout=60)
    leftovers = live_ports()
    if leftovers:
        raise RigError(f"model ports still serving after stop: {leftovers}")
    write_state(mode="idle", status="idle")


def drop_remote_profile(state: dict, pid: str, error: str | None = None) -> dict:
    """Unload one remote profile; go idle when none remain. Caller holds the lock."""
    entry = state.get("profiles", {}).pop(pid, None)
    if entry:
        if entry.get("backend") == "strata":
            stop_strata()
        else:
            run(["docker", "rm", "-f", entry["container"]], check=False, timeout=60)
    if error:
        state["error"] = error
    if not state.get("profiles"):
        return save_state({"mode": "idle", "status": "idle", "since": now_iso(),
                           "from": caller(), **({"error": error} if error else {})})
    return save_state(refresh_remote_status(state))


def refresh_remote_status(state: dict) -> dict:
    loading = any(p["state"] == "loading" for p in state["profiles"].values())
    state["status"] = "loading" if loading else "ready"
    return state


# ---------------------------------------------------------------- remote mode

def spec_profile(pid: str, spec: dict) -> dict:
    """A load spec from the rig manager (`--spec`, llm-gateway `load_model`): any registry model, with the
    context and tensor split the manager planned for the GPUs it leased. Same shape as a published profile."""
    from model_paths import resolve_hotset_gguf

    missing = [k for k in ("model", "gguf_path", "ctx_size") if not spec.get(k)]
    if missing:
        raise RigError(f"spec for {pid} lacks {missing}")
    parallel = spec.get("parallel", 1)
    if (type(spec["ctx_size"]) is not int or type(parallel) is not int
            or not 1 <= parallel <= spec["ctx_size"]):
        raise RigError("context and parallel must be positive integers with at least one token per slot")
    if any(a.partition("=")[0] in ("--parallel", "-np") for a in spec.get("extra_args", [])):
        raise RigError("parallel must be supplied in the managed spec")
    if spec.get("allow_partial_offload"):
        layers = spec.get("n_gpu_layers")
        if not isinstance(layers, int) or layers < 1:
            raise RigError("partial offload needs a positive integer n_gpu_layers")
    if spec.get("backend") == "strata":
        cfg = spec.get("strata") or {}
        if cfg.get("family") not in {"qwen", "qwen36"} or not cfg.get("model"):
            raise RigError("Strata spec needs a registered family and model")
        model_path = Path(str(cfg.get("model_path", "")))
        if not model_path.is_absolute() or not model_path.exists() or not model_path.is_relative_to("/data/model-hotset"):
            raise RigError("Strata model_path must exist under /data/model-hotset")
        if cfg.get("data_dir") and not Path(cfg["data_dir"]).is_dir():
            raise RigError("Strata data_dir is missing")
        if cfg.get("prepared_experts_path") and not Path(cfg["prepared_experts_path"]).is_file():
            raise RigError("Strata prepared expert pack is missing")
        budget = cfg.get("resident_budget_gib")
        if budget is not None and not (0 < float(budget) <= 26):
            raise RigError("Strata resident_budget_gib must be 0..26")
    if spec.get("runtime_backend", "cuda") not in {"cuda", "vulkan", "cuda_vulkan"}:
        raise RigError("runtime_backend must be cuda, vulkan, or cuda_vulkan")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.is_file() else {}
    return {"batch_size": 64, "parallel": 1, "extra_args": [], **spec, "id": pid, "spec": True,
            "gguf_path": str(resolve_hotset_gguf(spec["gguf_path"], config))}


def place_profile(profile: dict, free_gpus: list[dict]) -> list[int] | None:
    """Pick one free GPU per requirement, smallest card that fits first (keeps big cards free).

    A requirement is {"min_vram_mb": N} and optionally {"max_vram_mb": M}, which keeps a profile
    meant for small cards (the 1060s) off the 3090 even when the 3090 is free.

    Returns GPU indexes in requirement order (that order matches tensor_split), or None.
    """
    reqs = list(enumerate(profile["gpus_needed"]))
    reqs.sort(key=lambda r: -int(r[1]["min_vram_mb"]))
    pool = sorted(free_gpus, key=lambda g: (g["total_mb"], g["index"]))
    chosen: dict[int, int] = {}
    for pos, req in reqs:
        fit = next((g for g in pool if g["total_mb"] >= int(req["min_vram_mb"])
                    and g["total_mb"] <= int(req.get("max_vram_mb", g["total_mb"]))), None)
        if fit is None:
            return None
        chosen[pos] = fit["index"]
        pool.remove(fit)
    return [chosen[i] for i in range(len(profile["gpus_needed"]))]


def launch_profile(p: dict, gpus: list[int], port: int, lease: str | None = None,
                   cache_ram: int | None = None) -> str:
    if p.get("backend") == "strata":
        if gpus != [0]:
            raise RigError("validated Strata profiles require GPU 0 alone")
        if not STRATA_CONTROL.is_file() or not STRATA_COMPONENTS.is_dir():
            raise RigError("Strata control or components missing on rig")
        cfg = p["strata"]
        cmd = [str(STRATA_CONTROL), "launch", "--family", cfg["family"], "--model", cfg["model"],
               "--model-path", cfg["model_path"], "--gpu", "0", "--backend", "nvidia",
               "--vision", "off", "--context", str(p["ctx_size"]), "--kv", "int8",
               "--parallel", "1", "--drafting", "off", "--mtp", "off", "--port", str(port),
               "--access", "local", "--no-api-key", "--tune", "skip", "--no-tui", "--yes",
               "--output", "json"]
        if cfg.get("data_dir"):
            cmd += ["--data-dir", cfg["data_dir"]]
        if cfg.get("resident_budget_gib") is not None:
            cmd += ["--set", f"resident-budget-gib={cfg['resident_budget_gib']:g}"]
        proc = subprocess.run(cmd, env=strata_env(), capture_output=True, text=True, timeout=900)
        if proc.returncode:
            raise RigError(f"Strata launch failed ({proc.returncode}): {(proc.stdout + proc.stderr)[-1200:]}")
        return "strata"
    name = REMOTE_CONTAINER_PREFIX + p["id"]
    run(["docker", "rm", "-f", name], check=False)
    selected = {card["index"]: card for card in gpu_check()["visible"]}
    if any(g not in selected for g in gpus):
        raise RigError("selected GPU disappeared before launch", EXIT_NO_CAPACITY)
    cards = accelerator_policy.normalize_all(selected[g] for g in gpus)
    backend = p.get("runtime_backend", "cuda")
    try:
        mapping = accelerator_policy.runtime_mapping(cards, backend)
    except accelerator_policy.AcceleratorPolicyError as exc:
        raise RigError(str(exc)) from exc
    amd = [card for card in cards if card.get("vendor") == "amd"]
    if amd:
        rules = hw_power.load_rules()
        power_cards = {card["pci_bus"]: card for card in hw_power.amd_cards()}
        for card in amd:
            power = power_cards.get(card["pci_bus"])
            if power is None or abs(power["limit_w"] - hw_power.planned_amd(power, rules)) >= 0.5:
                raise RigError(f"AMD power cap unavailable or off plan on {card['pci_bus']}", EXIT_LOCKED)
    cuda_ids = [str(device_id) for device_id in mapping["cuda_device_ids"]]
    image = p.get("image")
    if backend == "vulkan":
        image = image or "ghcr.io/ggml-org/llama.cpp@sha256:7c03885f657cc7a4bdf0202f57fde8d5419ab3f1ce409a3a2d631cd689778660"
    elif backend == "cuda_vulkan":
        image = image or "llama-mixed-runtime:20261202"
    cmd = [
        str(RUN_RUNTIME), "--name", name, "--model", p["gguf_path"],
        "--port", str(port), "--gpus", "device=" + ",".join(cuda_ids) if cuda_ids else "none",
        "--runtime-devices", ",".join(mapping["runtime_devices"]),
        "--managed-gpu-ids", ",".join(map(str, gpus)),
        "--ctx-size", str(p["ctx_size"]), "--batch-size", str(p["batch_size"]),
        "--parallel", str(p["parallel"]), "--memory-limit", REMOTE_MEMORY_LIMIT,
    ]
    for render_node in mapping["render_nodes"]:
        cmd += ["--render-node", render_node]
    if image:
        cmd += ["--image", image]
    if p.get("allow_partial_offload"):
        cmd += ["--memory-swap", REMOTE_MEMORY_LIMIT]  # no disk swap for CPU layers
    if p.get("n_gpu_layers") is not None:
        cmd += ["--n-gpu-layers", str(p["n_gpu_layers"])]
    if p.get("tensor_split"):
        cmd += ["--tensor-split", p["tensor_split"]]
    for a in p.get("extra_args", []):
        cmd += ["--extra-arg", a]
    if lease:
        cmd += ["--lease", lease]
    if cache_ram is not None:  # the controller's choice for this use; run_runtime.sh's floor is 0
        cmd += ["--cache-ram", str(int(cache_ram))]
    # No timeout: run_runtime.sh holds the rig-wide model-load lock until the model is
    # serving and bounds its own waits; killing it mid-load would free the lock.
    run(cmd, timeout=None)
    return name


def load_mode(profile: dict) -> str:
    """The mode a load runs in: a manager spec for a benchmark runs in bench, everything else in remote."""
    return "bench" if profile.get("use") == "benchmark" else "remote"


def mode_blocks(active: str, wanted: str, force: bool) -> bool:
    """True when the active mode must be stopped (force) or refused (busy) before a `wanted` load."""
    return active not in ("idle", wanted) or (force and active != "idle")


def remote_loaded_summary(state: dict) -> str:
    profiles = state.get("profiles", {})
    if not profiles:
        return "none"
    return ", ".join(f"{pid} (GPU {e['gpus']}, :{e['port']}, {e['state']})" for pid, e in profiles.items())


def claim_remote(requested: list[str], force: bool, placement: dict | None = None,
                 spec: dict | None = None) -> tuple[list[str], int | None]:
    """Under the lock: enter the load's mode (bench or remote) if needed, place and launch new profiles.

    placement ({"gpus": [...], "port": N, "lease": id}, one profile only) comes from the rig manager
    (llm-gateway): launch exactly there instead of choosing, after checking the GPUs are free.
    spec (one profile, with placement): a manager load spec instead of a published profile.
    Returns (profile ids to wait on, early exit code or None).
    """
    if spec is None or len(requested) != 1 or placement is None or "gpus" not in placement:
        raise RigError("remote load needs one profile, --spec, --gpus, and --port")
    profiles = {requested[0]: spec_profile(requested[0], spec)}
    wanted = requested
    modes = {load_mode(profiles[pid]) for pid in wanted} or {"remote"}
    if len(modes) > 1:
        raise RigError(f"one load mode at a time: {sorted(modes)} requested together")
    mode = modes.pop()

    st = read_state()
    if mode_blocks(st["mode"], mode, force):
        if not force:
            raise RigError(f"rig busy in {st['mode']} mode, cannot start {mode} load", EXIT_BUSY)
        say(f"stopping {st['mode']} (forced by {caller()})...")
        stop_everything()
        st = read_state()

    g = gpu_check()
    entering = st["mode"] == "idle"
    if entering:
        if not g["ok"]:
            raise RigError(f"GPU fault: {g['errors']}; power-cycle the rig")
        for note in gpu_notes(g):
            say(f"  note: {note}")
        st = {"mode": mode, "status": "loading", "since": now_iso(), "from": caller(), "profiles": {}}

    loaded = st.setdefault("profiles", {})
    if any(profiles[pid].get("backend") == "strata" for pid in wanted) and any(
            e.get("backend") == "strata" for e in loaded.values()):
        raise RigError("one Strata engine is already active", EXIT_NO_CAPACITY)
    # One load at a time: concurrent loads share disk and PCIe bandwidth and all finish slower.
    in_flight = [pid for pid, e in loaded.items() if e["state"] == "loading" and pid not in wanted]
    if in_flight:
        raise RigError(f"locked: {', '.join(in_flight)} still loading; retry when ready", EXIT_LOCKED)
    used_gpus = {i for e in loaded.values() for i in e["gpus"]}
    used_ports = {e["port"] for e in loaded.values()}
    free = [x for x in g["visible"] if x["index"] not in used_gpus and x["used_mb"] <= GPU_FREE_MAX_USED_MB]

    plan = []
    for pid in wanted:
        if pid in loaded:
            say(f"  {pid}: already {loaded[pid]['state']} on :{loaded[pid]['port']}")
            continue
        if placement is not None and "gpus" in placement:
            gpus, port = list(placement["gpus"]), int(placement["port"])
            free_ids = {x["index"] for x in free}
            if not profiles[pid].get("spec") and len(gpus) != len(profiles[pid]["gpus_needed"]):
                raise RigError(f"{pid} needs {len(profiles[pid]['gpus_needed'])} GPU(s); manager gave {gpus}")
            if not set(gpus) <= free_ids:
                raise RigError(f"manager placed {pid} on GPU {gpus} but GPU {sorted(set(gpus) - free_ids)} "
                               f"is not free here", EXIT_NO_CAPACITY)
            if port in used_ports or served_model(port):
                raise RigError(f"manager placed {pid} on :{port} but that port is serving", EXIT_NO_CAPACITY)
        else:
            gpus = place_profile(profiles[pid], free)
            port = next((p for p in REMOTE_PORTS if p not in used_ports and not served_model(p)), None)
        if gpus is None or port is None:
            need = ", ".join(f"{r['min_vram_mb']}-{r['max_vram_mb']}MB" if "max_vram_mb" in r
                             else f">={r['min_vram_mb']}MB" for r in profiles[pid]["gpus_needed"])
            free_desc = ", ".join(f"GPU{x['index']} {x['total_mb']}MB" for x in free) or "none"
            raise RigError(
                f"no capacity for {pid} (needs GPUs [{need}]; free: {free_desc}). "
                f"loaded: {remote_loaded_summary(st)}. Unload with `rig stop <profile>`.",
                EXIT_NO_CAPACITY,
            )
        free = [x for x in free if x["index"] not in gpus]
        used_ports.add(port)
        plan.append((pid, gpus, port))

    if plan:
        # Rig guard: a new load adds power, heat and memory; it starts only while the guard reads ok.
        # EXIT_LOCKED makes a queued (detached) load wait for its turn instead of failing.
        admitted, level, why = hw_guard.admission()
        if not admitted:
            raise RigError(f"guard {level}: load held: {why}", EXIT_LOCKED)
        if level == "unknown":
            say(f"  warning: {why}; loading without the guard")
    for pid, gpus, port in plan:
        p = profiles[pid]
        say(f"  loading {pid} ({p['model']}) on GPU {gpus} -> :{port}")
        visible = {card["index"]: card for card in g["visible"]}
        try:
            accelerator_map = accelerator_policy.runtime_mapping(
                [visible[device_id] for device_id in gpus], p.get("runtime_backend", "cuda"))
        except (KeyError, accelerator_policy.AcceleratorPolicyError) as exc:
            raise RigError(f"cannot map selected accelerators: {exc}") from exc
        # Recorded before the launch: run_runtime.sh waits for the rig load lock and returns only once
        # the model serves, and observers (the Pi manager) need to see the load while it waits.
        loaded[pid] = {"model": p["model"], "port": port, "gpus": gpus, "ctx_size": p["ctx_size"],
                       "parallel": 1 if p.get("backend") == "strata" else p["parallel"],
                       "state": "loading", "container": REMOTE_CONTAINER_PREFIX + pid,
                       "backend": p.get("backend", "llama"),
                       "runtime_backend": accelerator_map["runtime_backend"],
                       "runtime_devices": accelerator_map["runtime_devices"],
                       "accelerator_mapping": accelerator_map["receipt"],
                       "since": now_iso(),
                       "from": caller(), "lease": (placement or {}).get("lease"),
                       **({"spec": True, "tensor_split": p.get("tensor_split"),
                            "allow_partial_offload": bool(p.get("allow_partial_offload")),
                            "n_gpu_layers": p.get("n_gpu_layers")} if p.get("spec") else {})}
        save_state(refresh_remote_status(st))
        try:
            launch_profile(p, gpus, port, (placement or {}).get("lease"), (placement or {}).get("cache_ram"))
        except Exception:
            drop_remote_profile(st, pid, error=f"{pid}: launch failed")
            raise
    if loaded:
        save_state(refresh_remote_status(st))
    return wanted, None


def partial_ready_error(pid: str, entry: dict, info: dict, mem_available_mb: int | None) -> str | None:
    """Reject a partial load unless the actual layers, context and host reserve match."""
    requested = entry.get("n_gpu_layers")
    if info["offloaded"] != requested or info["layers"] is None:
        return f"{pid}: partial offload mismatch: requested {requested}, {hw_loadlog.summary(info)}"
    if info["n_ctx"] != entry["ctx_size"]:
        return f"{pid}: context mismatch: requested {entry['ctx_size']}, got {info['n_ctx']}"
    if mem_available_mb is None or mem_available_mb < 4096:
        return f"{pid}: less than 4096 MB host RAM available after partial load ({mem_available_mb})"
    return None


def slot_capacity(entry: dict, total: int) -> int | None:
    """Cap a single chat by both its equal share and llama-server's reported slot size."""
    count = entry.get("parallel")
    if type(total) is not int or type(count) is not int or not 1 <= count <= total:
        return None
    code, body = http_get(f"http://127.0.0.1:{entry['port']}/props")
    if code != 200:
        return None
    try:
        props = json.loads(body)
        reported = props["total_slots"]
        capacity = props["default_generation_settings"]["n_ctx"]
    except (TypeError, KeyError, ValueError):
        return None
    if type(reported) is not int or reported != count or type(capacity) is not int or capacity < 1:
        return None
    return min(capacity, total // count)


def wait_remote(pid: str) -> str | None:
    """Wait (without the lock) until a profile is ready. Returns an error string or None."""
    deadline = time.time() + REMOTE_READY_TIMEOUT_S
    while True:
        entry = read_state().get("profiles", {}).get(pid)
        if entry is None:
            return f"{pid} was unloaded while waiting"
        if entry["state"] == "ready":
            return None
        if http_get(f"http://127.0.0.1:{entry['port']}/health")[0] == 200:
            if entry.get("backend") == "strata":
                mem = hw_guard.memory_sample().get("mem_available_mb")
                if mem is None or mem < 4096:
                    err = f"{pid}: Strata left less than 4096 MB host RAM available ({mem})"
                    with Lock():
                        drop_remote_profile(read_state(), pid, error=err)
                    return err
                upstream_model = served_model(entry["port"])
                if not upstream_model or upstream_model == "?":
                    err = f"{pid}: Strata health is ready but /v1/models has no model id"
                    with Lock():
                        drop_remote_profile(read_state(), pid, error=err)
                    return err
                with Lock():
                    st = read_state()
                    if pid in st.get("profiles", {}):
                        st["profiles"][pid]["upstream_model"] = upstream_model
                        st["profiles"][pid]["state"] = "ready"
                        st["profiles"][pid]["per_slot_ctx"] = entry["ctx_size"]
                        st["profiles"][pid]["fit"] = {"n_ctx": entry["ctx_size"], "backend": "strata",
                                                       "mem_available_mb": mem}
                        save_state(refresh_remote_status(st))
                return None
            info = load_info(entry)
            identity_error = hw_loadlog.placement_error(entry, info)
            if identity_error:
                err = f"{pid}: {identity_error}"
                with Lock():
                    drop_remote_profile(read_state(), pid, error=err)
                return err
            partial = entry.get("allow_partial_offload", False)
            if partial:
                mem = hw_guard.memory_sample().get("mem_available_mb")
                err = partial_ready_error(pid, entry, info, mem)
                if err:
                    with Lock():
                        drop_remote_profile(read_state(), pid, error=err[:800])
                    return err
            elif entry.get("runtime_backend") != "cuda" and (
                    not info["full_offload"] or len(info["cards"]) != len(entry["gpus"])):
                err = f"{pid}: mixed/AMD placement unverified: {hw_loadlog.summary(info)}"
                with Lock():
                    drop_remote_profile(read_state(), pid, error=err[:800])
                return err
            elif info["offloaded"] is not None and not info["full_offload"]:
                err = f"{pid}: refused, not fully on the GPUs: {hw_loadlog.summary(info)}"
                with Lock():
                    drop_remote_profile(read_state(), pid, error=err[:800])
                return err
            capacity = slot_capacity(entry, info["n_ctx"] or entry["ctx_size"])
            if capacity is None:
                err = f"{pid}: could not confirm the managed slot count and context from llama-server"
                with Lock():
                    st = read_state()
                    if st.get("profiles", {}).get(pid) == entry:
                        drop_remote_profile(st, pid, error=err)
                return err
            with Lock():
                st = read_state()
                if st.get("profiles", {}).get(pid) != entry:
                    return f"{pid}: profile changed during slot verification"
                if pid in st.get("profiles", {}):
                    e = st["profiles"][pid]
                    e["state"] = "ready"
                    e["per_slot_ctx"] = capacity
                    e["fit"] = {k: info[k] for k in ("n_ctx", "offloaded", "layers", "cards", "host_mb", "projection")}
                    if info["n_ctx"]:
                        e["ctx_size"] = info["n_ctx"]  # what llama.cpp allocated
                    save_state(refresh_remote_status(st))
            return None
        running = ("true" if entry.get("backend") == "strata" else
                   run(["docker", "inspect", "-f", "{{.State.Running}}", entry["container"]],
                       check=False).stdout.strip())
        if running != "true" or time.time() > deadline:
            if entry.get("backend") == "strata":
                err = f"{pid}: Strata API not ready within {REMOTE_READY_TIMEOUT_S}s"
            else:
                logs = run(["docker", "logs", "--tail", "15", entry["container"]], check=False)
                why = "container exited" if running != "true" else f"not ready within {REMOTE_READY_TIMEOUT_S}s"
                err = f"{pid}: {why}: {hw_loadlog.summary(load_info(entry))}\n{logs.stdout}{logs.stderr}".strip()
            with Lock():
                drop_remote_profile(read_state(), pid, error=err[:800])
            return err
        time.sleep(3)


def load_info(entry: dict) -> dict:
    """What the runtime's llama.cpp reported at load (hw_loadlog), GPU ids in the load's order."""
    logs = run(["docker", "logs", entry["container"]], check=False, timeout=30)
    return hw_loadlog.parse(logs.stdout + logs.stderr, entry.get("gpus"),
                            entry.get("runtime_devices"))


def detach_remote(pid: str, args) -> int:
    """Run `start remote <pid> --queue ...` as a rig job and return at once (see hw_jobs)."""
    entry = read_state().get("profiles", {}).get(pid)
    if entry:
        job = {"job": hw_jobs.unit_name(pid), "profile": pid, "active_state": "inactive",
               "profile_state": entry["state"], "port": entry["port"], "already_running": True}
    else:
        argv = [sys.executable, str(Path(__file__).resolve()), "start", "remote", pid, "--queue"]
        if args.gpus is not None:
            argv += ["--gpus", args.gpus, "--port", str(args.port)]
        if args.lease:
            argv += ["--lease", args.lease]
        if args.cache_ram is not None:
            argv += ["--cache-ram", str(args.cache_ram)]
        if args.spec:
            argv += ["--spec", args.spec]
        job = {**hw_jobs.launch(pid, argv, caller(), f"rig remote load {pid}"), "profile": pid}
    print(json.dumps(job) if args.json else
          f"{pid}: job {job['job']} {'already running' if job['already_running'] else 'started'}", flush=True)
    return 0


def claim_remote_queued(pid: str, force: bool, placement: dict | None,
                        spec: dict | None = None) -> tuple[list[str], int | None]:
    """claim_remote, waiting for our turn while another load runs (rig rule: one load at a time)."""
    deadline = time.time() + REMOTE_QUEUE_TIMEOUT_S
    while True:
        try:
            with Lock():
                return claim_remote([pid], force, placement, spec)
        except RigError as exc:
            if exc.code != EXIT_LOCKED or time.time() > deadline:
                raise
            time.sleep(3)


def cmd_start_remote(args) -> int:
    if not args.spec or len(args.profiles) != 1:
        raise RigError("remote load needs one profile id and a manager --spec")
    try:
        spec = json.loads(args.spec)
    except ValueError as exc:
        raise RigError(f"--spec is not JSON: {exc}")
    requested = args.profiles
    placement = None
    if args.gpus is not None or args.port is not None or args.lease:
        if len(requested) != 1 or args.gpus is None or args.port is None:
            raise RigError("--gpus/--port/--lease place exactly one profile and need both --gpus and --port")
        placement = {"gpus": [int(g) for g in args.gpus.split(",")], "port": args.port, "lease": args.lease}
    if args.cache_ram is not None:
        placement = {**(placement or {}), "cache_ram": args.cache_ram}
    if args.detach:
        if len(requested) != 1:
            raise RigError("--detach starts exactly one profile")
        return detach_remote(requested[0], args)
    wanted: list[str] = []
    errors: list[str] = []
    # Load sequentially: claim and launch one profile, wait until it serves, then the next.
    for i, pid in enumerate(requested):
        if args.queue:
            claimed, early = claim_remote_queued(pid, args.force and i == 0, placement, spec)
        else:
            with Lock():
                claimed, early = claim_remote([pid], args.force and i == 0, placement, spec)
        if early is not None:
            return early
        wanted += claimed
        if err := wait_remote(pid):
            errors.append(err)
            break
    st = read_state()
    for pid, e in st.get("profiles", {}).items():
        if pid in wanted:
            say(f"  ready {pid} on :{e['port']} (GPU {e['gpus']}, ctx {e['ctx_size']})")
    if errors:
        for e in errors:
            say(f"FAILED: {e}")
        return EXIT_FAIL
    say("done: remote ready")
    return 0


# ---------------------------------------------------------------- commands

def status_payload() -> dict:
    st = read_state()
    kv = None
    kv_state = LOCAL / "brain" / "kv_chat_mode.json"
    if kv_state.exists():
        try:
            result = subprocess.run(
                [sys.executable, str(LOCAL / "scripts/rig/kv_chat_control.py"), "status"],
                capture_output=True, text=True, timeout=8, check=True)
            kv = json.loads(result.stdout)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            kv = {"status": "down", "reason": str(exc)}
    g = gpu_check()
    profiles = [
        {"id": pid, **{k: e.get(k) for k in ("model", "port", "gpus", "ctx_size", "parallel", "per_slot_ctx", "state", "since", "from", "lease",
                                            "backend", "runtime_backend", "runtime_devices", "accelerator_mapping",
                                            "fit", "upstream_model")}}
        for pid, e in st.get("profiles", {}).items()
    ]
    return {
        "mode": st["mode"], "status": st["status"], "since": st.get("since"), "from": st.get("from"),
        "last_error": st.get("error"), "profiles": profiles, "detail": st.get("detail"),
        "shared_kv_service": kv,
        "guard": guard_summary(),
        "gpus": {"visible": len(g["visible"]), "ids": g["ids"], "ok": g["ok"], "errors": g["errors"],
                 "notes": gpu_notes(g)},
    }


def cmd_status(args) -> int:
    s = status_payload()
    if args.json:
        print(json.dumps(s, indent=2))
        return 0
    say(f"mode: {s['mode']}   status: {s['status']}   since: {s['since'] or '-'}   from: {s['from'] or '-'}")
    for p in s["profiles"]:
        say(f"  {p['id']:<10} {p['state']:<8} :{p['port']}  GPU {p['gpus']}  ctx {p['ctx_size']}  ({p['model']})")
    if s["shared_kv_service"]:
        kv = s["shared_kv_service"]
        say(f"shared KV service: {kv['status']} :{kv.get('port', '-')} ({kv.get('model', '-')})")
    if s["detail"]:
        say(f"detail: {json.dumps(s['detail'])}")
    if s["last_error"]:
        say(f"last error: {s['last_error']}")
    g = s["gpus"]
    say(f"gpus: {g['visible']} visible {g['ids']}" + (f"  FAULT {g['errors']}" if g["errors"] else ""))
    for note in g["notes"]:
        say(f"  note: {note}")
    gs = guard_summary()
    say(f"guard: {gs['level']} (loads {'admitted' if gs['loads_admitted'] else 'held'}) {gs['why']}")
    ports = live_ports()
    say("ports: " + (", ".join(f":{p} {m}" for p, m in ports.items()) if ports else "none serving"))
    if s["mode"] == "idle" and ports and not s["shared_kv_service"]:
        say("WARNING: state says idle but something is running; run `rig stop` to clean up")
    return 0


def guard_summary() -> dict:
    admitted, level, why = hw_guard.admission()
    st = hw_guard.read_state() or {}
    smp = st.get("sample", {})
    return {"schema": "rig-hardware-telemetry/1", "owner": "orchestration",
            "level": level, "loads_admitted": admitted, "why": why, "since": st.get("since"),
            "sampled_at": (datetime.fromtimestamp(float(st["updated_ts"]), timezone.utc).isoformat()
                           if level != "unknown" and st.get("updated_ts") else None),
            "fresh": level != "unknown" and bool(st.get("updated_ts")),
            "gpu_power_total_w": smp.get("gpu_power_total_w"), "gpu_temp_max_c": smp.get("gpu_temp_max_c"),
            "cpu_package_c": smp.get("cpu_package_c"), "mem_available_mb": smp.get("mem_available_mb"),
            "gpus": smp.get("gpus", [])}


def open_hw_state() -> hw_state.HardwareState:
    return hw_state.HardwareState(HW_STATE_ROOT)


def emit(payload: dict, code: int = 0) -> int:
    print(json.dumps(payload, indent=2), flush=True)
    return code


def open_plan() -> hw_plan.Plan:
    return hw_plan.Plan(HW_STATE_ROOT)


def lease_availability(hs: hw_state.HardwareState, requested_claim: str | None = None) -> tuple[list[dict], list[dict], dict[int, str]]:
    """One authoritative live view of cards available to fit and lease admission."""
    scan = gpu_check()
    if not scan["ok"]:
        raise hw_state.StateError("state", "GPU scan failed: " + "; ".join(scan["errors"]))
    cards = scan["visible"]
    leases, claims, containers = hs.leases(), hs.claims(), llama_containers()
    if requested_claim and not any(c["name"] == requested_claim for c in claims):
        raise hw_state.StateError("not_found", f"no claim {requested_claim}")
    held = {int(g): lease for lease in leases for g in lease.get("gpu_ids", [])}
    claimed = {int(g): claim for claim in claims for g in claim.get("gpu_ids", [])}
    running = {int(g): container for container in containers for g in container.get("gpus", [])}
    free, unavailable = [], {}
    for card in cards:
        index = card["index"]
        if index in held:
            unavailable[index] = f"leased by {held[index].get('controller')}/{held[index].get('owner')}"
        elif index in running:
            unavailable[index] = f"runtime {running[index].get('name')} is using it"
        elif card.get("used_mb", 0) > 1000:
            unavailable[index] = f"{card['used_mb']} MiB already in use"
        elif index in claimed and claimed[index]["name"] != requested_claim:
            unavailable[index] = f"claimed by {claimed[index]['name']}"
        elif requested_claim and claimed.get(index, {}).get("name") != requested_claim:
            unavailable[index] = f"outside claim {requested_claim}"
        else:
            free.append(card)
    return cards, free, unavailable


def admit_lease_spec(spec: dict, hs: hw_state.HardwareState) -> dict:
    """Select cards from current rig state before the lease store records them.

    The admission lock serializes fit decisions from current controllers. The
    lease store still rejects overlaps from older explicit-card callers.
    """
    if not isinstance(spec, dict):
        raise hw_state.StateError("invalid", "lease spec must be a JSON object")
    if bool(spec.get("gpus_needed")) == bool(spec.get("gpu_ids")):
        raise hw_state.StateError("invalid", "give exactly one of gpus_needed or gpu_ids")
    cards, free, unavailable = lease_availability(hs, (spec.get("metadata") or {}).get("claim"))
    if spec.get("gpu_ids"):
        ids = [int(g) for g in spec["gpu_ids"]]
        if len(ids) != len(set(ids)) or not ids:
            raise hw_state.StateError("invalid", "gpu_ids must be a nonempty set of card indices")
        missing = [g for g in ids if g not in {card["index"] for card in free}]
        if missing:
            reasons = "; ".join(f"GPU {g}: {unavailable.get(g, 'not present')}" for g in missing)
            raise hw_state.StateError("conflict", "GPU(s) not available: " + reasons)
    else:
        requirements = spec["gpus_needed"]
        if not isinstance(requirements, list) or not requirements or any(
                not isinstance(req, dict) or type(req.get("min_vram_mb")) is not int
                or req["min_vram_mb"] < 1 or ("max_vram_mb" in req and
                (type(req["max_vram_mb"]) is not int or req["max_vram_mb"] < req["min_vram_mb"]))
                for req in requirements):
            raise hw_state.StateError("invalid", "gpus_needed requires positive VRAM bounds per card")
        pool = sorted((card for card in free if card.get("vendor") != "amd"),
                      key=lambda card: (card["total_mb"], card["index"]))
        options = {
            pos: [card["index"] for card in pool if req["min_vram_mb"] <= card["total_mb"]
                  <= req.get("max_vram_mb", 1 << 30)]
            for pos, req in enumerate(requirements)
        }
        # Narrow bounded ranges must be assigned first, but a greedy choice
        # can still strand a later request. Find a complete distinct-card fit.
        order = sorted(options, key=lambda pos: (len(options[pos]), -requirements[pos]["min_vram_mb"]))

        def match_cards(offset: int, used: set[int], chosen: dict[int, int]) -> dict[int, int] | None:
            if offset == len(order):
                return chosen
            pos = order[offset]
            for card_id in options[pos]:
                if card_id not in used:
                    result = match_cards(offset + 1, used | {card_id}, {**chosen, pos: card_id})
                    if result is not None:
                        return result
            return None

        chosen = match_cards(0, set(), {})
        if chosen is None:
            detail = "; ".join(f"GPU {g}: {why}" for g, why in sorted(unavailable.items()))
            raise hw_state.StateError("capacity", f"no capacity for {requirements}; {detail or 'no matching free card'}")
        ids = [chosen[pos] for pos in range(len(requirements))]
    port = 11434 + min(ids)
    if port in live_ports():
        raise hw_state.StateError("conflict", f"port {port} is already serving a runtime")
    spec = dict(spec)
    spec.pop("gpus_needed", None)
    spec["gpu_ids"] = ids
    spec["ports"] = [11434 + g for g in sorted(ids)]
    spec["metadata"] = {**(spec.get("metadata") or {}), "port": port}
    return spec


def cmd_model_fit(args) -> int:
    """Read-only detailed model fit. A later lease acquire rechecks live admission."""
    try:
        request = json.loads(args.request)
        if not isinstance(request, dict):
            raise ValueError("model fit request must be an object")
        hs = open_hw_state()
        with hw_state.FileLock(str(HW_STATE_ROOT / "admission.lock"), timeout=10):
            cards, free, unavailable = lease_availability(hs, request.get("claim"))
            if request.get("assume_idle") is True:
                if request.get("claim"):
                    raise ValueError("assume_idle cannot be combined with a claim")
                free = [model_fit.fit.idle_card(card) for card in cards]
                unavailable = {}
            guard = guard_summary()
            result = model_fit.preview(request, library=orchestration_model_library,
                                       cards=cards, free=free, unavailable=unavailable,
                                       host_available=guard.get("mem_available_mb"))
        return emit({"fit": result, "source_sha256": result["source_sha256"]})
    except (ValueError, TypeError) as exc:
        return emit({"error": str(exc), "kind": "invalid"}, EXIT_FAIL)
    except model_fit.ModelFitError as exc:
        return emit({"error": str(exc), "kind": exc.kind, **exc.details}, EXIT_FAIL)
    except hw_state.StateError as exc:
        return emit({"error": str(exc), "kind": exc.kind}, EXIT_FAIL)


def cmd_schedule_preview(args) -> int:
    """Read-only scheduling snapshot; live admission still happens for every later load."""
    try:
        request = json.loads(args.request)
        hs = open_hw_state()
        with hw_state.FileLock(str(HW_STATE_ROOT / "admission.lock"), timeout=10):
            cards, free, unavailable = lease_availability(hs, None)
            guard = guard_summary()
            plan = plan_report_safe()
            result = schedule_preview.build_preview(
                request,
                library=orchestration_model_library,
                cards=cards,
                free=free,
                unavailable=unavailable,
                host_available=guard.get("mem_available_mb"),
                loads_admitted=bool(guard.get("loads_admitted")),
                guard_level=str(guard.get("level") or "unknown"),
                boot_id=boot_id(),
                plan_version=int(plan.get("version") or 0),
                mode=read_state().get("mode", "idle"),
                observed_at=now_iso(),
                load_history=observations.rows(),
            )
        return emit(result)
    except (ValueError, TypeError) as exc:
        return emit({"error": str(exc), "kind": "invalid"}, EXIT_FAIL)
    except model_fit.ModelFitError as exc:
        return emit({"error": str(exc), "kind": exc.kind, **exc.details}, EXIT_FAIL)
    except hw_state.StateError as exc:
        return emit({"error": str(exc), "kind": exc.kind}, EXIT_FAIL)


def cmd_fit_observation(args) -> int:
    """Store a completed load receipt beside the rig's fit calibration state."""
    try:
        row = json.loads(args.row)
        if not isinstance(row, dict):
            raise ValueError("fit observation must be an object")
        kind = row.get("kind")
        if kind not in ("load", "load_failed"):
            raise ValueError("fit observation kind must be load or load_failed")
        if not isinstance(row.get("source"), str) or not row["source"]:
            raise ValueError("fit observation source is required")
        stored = observations.record(kind, **{k: v for k, v in row.items() if k != "kind"})
        return emit({"recorded": True, "kind": stored["kind"], "at": stored["at"]})
    except (ValueError, TypeError, OSError) as exc:
        return emit({"error": str(exc), "kind": "invalid"}, EXIT_FAIL)


def cmd_lease(args) -> int:
    """Lease record for controllers: list | preview | acquire | renew | release. JSON out.
    Writes need --controller <active controller id> once a controller is registered (hw_plan)."""
    try:
        hs = open_hw_state()
        if args.action == "list":
            return emit({"leases": hs.leases(), "claims": hs.claims()})
        if args.action == "preview":
            try:
                spec = json.loads(args.spec or "")
            except ValueError as exc:
                raise hw_state.StateError("invalid", f"--spec is not JSON: {exc}") from exc
            # Preview uses the same live matching path as acquire. It neither
            # requires controller ownership nor records a lease. A later
            # acquire must check again because capacity can change meanwhile.
            with hw_state.FileLock(str(HW_STATE_ROOT / "admission.lock"), timeout=10):
                proposed = admit_lease_spec(spec, hs)
            return emit({"admitted": True, "gpu_ids": proposed["gpu_ids"],
                         "ports": proposed["ports"], "port": proposed["metadata"]["port"]})
        open_plan().require_active(args.controller)
        if args.action == "acquire":
            try:
                spec = json.loads(args.spec or "")
            except ValueError as exc:
                raise hw_state.StateError("invalid", f"--spec is not JSON: {exc}") from exc
            with hw_state.FileLock(str(HW_STATE_ROOT / "admission.lock"), timeout=10):
                spec = admit_lease_spec(spec, hs)
                spec["metadata"]["controller_host"] = caller()
                lease = hs.acquire(spec)
            return emit({"lease": lease})
        if args.action == "renew":
            return emit({"lease": hs.renew(args.lease_id, args.owner, args.ttl)})
        hs.release(args.lease_id, args.owner, args.force)
        return emit({"released": args.lease_id})
    except FileLockTimeout:
        return emit({"error": "rig admission is busy; retry the lease request", "kind": "conflict"}, EXIT_FAIL)
    except (hw_state.StateError, hw_plan.PlanError) as exc:
        return emit({"error": str(exc), "kind": exc.kind}, EXIT_FAIL)


def cmd_claim(args) -> int:
    """Claims take cards out of the shared pool: list | add NAME --gpus [--ttl S --owner O] |
    extend NAME --gpus [--owner O] | renew NAME [--ttl S] | remove NAME. A claim may cover cards that are still leased: that is how a
    split reserves its cards while it waits (MANAGER.md, "Reservations"). JSON out."""
    try:
        hs = open_hw_state()
        if args.action == "list":
            return emit({"claims": hs.claims()})
        open_plan().require_active(args.controller)
        # Claims and card selection share one admission lock. Otherwise a
        # claim can appear after the lease reads claims but before it records
        # the selected cards.
        with hw_state.FileLock(str(HW_STATE_ROOT / "admission.lock"), timeout=10):
            if args.action == "add":
                gpus = [int(g) for g in args.gpus.split(",")]
                check_gpu_ids(gpus)
                return emit({"claim": hs.add_claim(args.name, gpus, args.note, args.by or caller(), owner=args.owner,
                                                   ttl_s=args.ttl, purpose=args.purpose, model=args.model)})
            if args.action == "extend":
                gpus = [int(g) for g in args.gpus.split(",")]
                check_gpu_ids(gpus)
                return emit({"claim": hs.extend_claim(args.name, gpus, args.owner)})
            if args.action == "renew":
                return emit({"claim": hs.renew_claim(args.name, args.owner, args.ttl)})
            return emit({"released": hs.remove_claim(args.name)})
    except FileLockTimeout:
        return emit({"error": "rig admission is busy; retry the claim request", "kind": "conflict"}, EXIT_FAIL)
    except (hw_state.StateError, hw_plan.PlanError) as exc:
        return emit({"error": str(exc), "kind": exc.kind}, EXIT_FAIL)


def cmd_kill(args) -> int:
    """Operator override: stop every llama runtime on these cards, release every lease that holds any of
    them, and drop every claim on them. It does not take the rig mode lock (a load holds it for minutes);
    a profile whose runtime was stopped reads as gone, and the controller's reconciler clears it. A load
    still queued or running in the plan for these cards is not cancelled here (rigctl cancel ITEM)."""
    try:
        gpus = sorted({int(g) for g in args.gpus.split(",")})
        hs = open_hw_state()
        containers = llama_containers()
        # A card that dropped off the bus is still killable while something holds it.
        held = {int(i) for c in containers for i in c["gpus"]}
        held |= {int(i) for x in hs.leases() + hs.claims() for i in x.get("gpu_ids", [])}
        known = set(gpu_check()["ids"]) | held
        unknown = sorted(set(gpus) - known)
        if unknown:
            raise hw_state.StateError("invalid", f"unknown GPU(s) {unknown}; rig has {sorted(known)}")
        open_plan().require_active(args.controller)
        stopped = []
        for c in containers:
            if set(c["gpus"]) & set(gpus):
                run(["docker", "rm", "-f", c["name"]], check=False, timeout=60)
                stopped.append(c["name"])
        released = []
        for lease in hs.leases():
            if set(int(g) for g in lease.get("gpu_ids", [])) & set(gpus):
                hs.release(lease["lease_id"], force=True)
                released.append(lease["lease_id"])
        dropped = [c["name"] for c in hs.remove_claims_on(gpus)]
        print(f"kill GPU {gpus} by {caller()}: stopped {stopped or 'nothing'}, released {released or 'nothing'}, "
              f"claims dropped {dropped or 'none'}" + (f" ({args.reason})" if args.reason else ""), file=sys.stderr)
        return emit({"gpus": gpus, "stopped": stopped, "released": released, "claims_dropped": dropped,
                     "reason": args.reason, "by": caller()})
    except (hw_state.StateError, hw_plan.PlanError) as exc:
        return emit({"error": str(exc), "kind": exc.kind}, EXIT_FAIL)


def cmd_controller(args) -> int:
    """The active controller: show | claim --id ID [--force] | heartbeat --id ID | release --id ID."""
    plan = open_plan()
    try:
        if args.action == "show":
            return emit({"controller": plan.report()["controller"]})
        if args.action == "claim":
            return emit({"controller": plan.claim(args.id, caller(), args.force)})
        if args.action == "heartbeat":
            return emit({"controller": plan.heartbeat(args.id, caller())})
        plan.release(args.id)
        return emit({"released": args.id})
    except hw_plan.PlanError as exc:
        return emit({"error": str(exc), "kind": exc.kind}, EXIT_FAIL)


def start_job(item: dict) -> tuple[bool, str]:
    """A `job` item: start the run as its own unit and record it in the plan's runs; the item is done once the
    unit started (the run's own state follows the unit, `hw_plan.refresh_runs`)."""
    a = item["args"]
    unit = hw_jobs.unit_name(str(a["run"]), hw_jobs.RUN_PREFIX)
    st = hw_jobs.launch(str(a["run"]), [str(x) for x in a["argv"]], f"plan:{item.get('added_by')}",
                        f"rig run {a['run']}" + (f" ({a['note']})" if a.get("note") else ""),
                        prefix=hw_jobs.RUN_PREFIX, cwd=a.get("cwd") or str(Path.home()),
                        env={str(k): str(v) for k, v in (a.get("env") or {}).items()})
    if st.get("already_running"):
        return False, f"run {a['run']} is already running as {unit}"
    open_plan().start_run(a, unit)
    return True, f"started run {a['run']} as {unit} ({st.get('active_state')})"


def run_plan_item(item: dict) -> tuple[bool, str]:
    """Carry out one plan item with the existing rig commands. Blocking; the executor runs one at a time."""
    if item["kind"] == "job":
        return start_job(item)
    a = item["args"]
    pid = str(a["profile"])
    me = [sys.executable, str(Path(__file__).resolve())]
    env = {**os.environ, "RIG_CALLER": f"plan:{item.get('added_by')}"}
    if item["kind"] == "load":
        cmd = [*me, "start", "remote", pid, "--queue"]
        if a.get("gpus") is not None:
            cmd += ["--gpus", ",".join(str(g) for g in a["gpus"]), "--port", str(a["port"])]
        if a.get("lease"):
            cmd += ["--lease", str(a["lease"])]
        if a.get("cache_ram") is not None:
            cmd += ["--cache-ram", str(int(a["cache_ram"]))]
        if a.get("spec"):
            cmd += ["--spec", json.dumps(a["spec"])]
    else:
        cmd = [*me, "stop", pid]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    out = (proc.stdout + proc.stderr).strip()
    if item["kind"] == "unload" and proc.returncode != 0 and "not loaded" in out:
        return True, f"{pid} was not loaded"
    return proc.returncode == 0, out


def cmd_plan(args) -> int:
    """The plan queue: show [--json] | add --controller ID --kind K --args JSON | cancel ITEM --controller ID
    | run (rig-plan.service: work through queued items one at a time, then wait)."""
    plan = open_plan()
    if args.action == "run":
        hold_plan_for_boot()  # also here: the executor can start before rig-boot.service
        for item_id in plan.recover():
            say(f"plan: {item_id} was running when the executor stopped; marked interrupted")
        say("plan executor: waiting for queued items")
        held_said = False
        while True:
            try:
                for r in plan.refresh_runs(hw_jobs.state):
                    say(f"plan: run {r['run']} {r['state']} ({r['result']})")
            except Exception as exc:  # a run check never stops the executor
                say(f"plan: run check failed: {exc}")
            item = plan.take_next()
            if item is None:
                held = (plan.report().get("hold") or {}).get("reason")
                if held and not held_said:
                    say(f"plan executor: plan held ({held}); waiting for the controller to resume it")
                held_said = bool(held)
                time.sleep(3)
                continue
            say(f"plan: {item['id']} {item['kind']} {json.dumps(item['args'])}")
            try:
                ok, out = run_plan_item(item)
            except Exception as exc:  # keep the executor alive; the item records why it failed
                ok, out = False, f"{type(exc).__name__}: {exc}"
            plan.finish(item["id"], ok, out)
            say(f"plan: {item['id']} {'done' if ok else 'FAILED'}")
    try:
        if args.action == "show":
            rep = plan.report()
            if args.json:
                return emit(rep)
            c = rep["controller"]
            say(f"controller: {c['id']} ({c['host']}) since {c['since']}, heartbeat {c['heartbeat_at']}"
                + (" STALE" if c["stale"] else "") if c else "controller: none")
            for i in rep["items"][-15:]:
                say(f"  {i['id']:<20} {i['state']:<9} {i['kind']:<6} {json.dumps(i['args'])}")
            return 0
        if args.action == "add":
            try:
                item_args = json.loads(args.args or "{}")
            except ValueError as exc:
                raise hw_plan.PlanError("invalid", f"--args is not JSON: {exc}") from exc
            return emit({"item": plan.add(args.controller, args.kind, item_args)})
        if args.action == "resume":
            return emit({"plan": plan.resume(args.controller)})
        if args.action == "restore":
            try:
                doc = json.loads(args.doc)
            except ValueError as exc:
                raise hw_plan.PlanError("invalid", f"--doc is not JSON: {exc}") from exc
            return emit({"plan": plan.restore(args.controller, doc)})
        return emit({"item": plan.cancel(args.controller, args.item_id)})
    except hw_plan.PlanError as exc:
        return emit({"error": str(exc), "kind": exc.kind}, EXIT_FAIL)


def cmd_run(args) -> int:
    """Runs (long jobs from `job` plan items): list | stop RUN --controller ID | dismiss RUN --controller ID.
    stop ends the run's unit and marks it stopped; dismiss marks an ended run as not to be resumed. JSON out."""
    plan = open_plan()
    try:
        if args.action == "list":
            return emit({"runs": plan.runs()})
        if args.action == "stop":
            plan.require_active(args.controller)
            rec = next((r for r in plan.runs() if r["run"] == args.run), None)
            if rec is None:
                raise hw_plan.PlanError("not_found", f"no run {args.run}")
            if rec["state"] == "running":
                run(["sudo", "-n", "systemctl", "stop", rec["unit"]], check=False, timeout=120)
            return emit({"run": plan.set_run(args.controller, args.run, "stopped",
                                             f"stopped by {caller()}" + (f": {args.reason}" if args.reason else ""))})
        return emit({"run": plan.set_run(args.controller, args.run, "dismissed",
                                         f"dismissed by {caller()}" + (f": {args.reason}" if args.reason else ""))})
    except hw_plan.PlanError as exc:
        return emit({"error": str(exc), "kind": exc.kind}, EXIT_FAIL)


def cmd_observe(_args) -> int:
    """Read-only snapshot for the rig manager: GPUs, every llama container, served ports, remote state,
    rig jobs, and the lease/claim record."""
    # The plan is read before the profiles: a load marks its profile ready before its plan item done, so
    # a plan item seen done here always has its profile's final state below. Read the other way round,
    # the seconds spent on GPUs, containers and ports let a load finish in between, and the snapshot
    # showed the item done with the profile still loading (the manager then failed a good load).
    plan = plan_report_safe()
    st = read_state()
    try:
        hs = open_hw_state()
        record = {"leases": hs.leases(), "claims": hs.claims()}
    except hw_state.StateError as exc:
        record = {"leases": [], "claims": [], "state_error": str(exc)}
    try:
        containers = llama_containers()
    except FileNotFoundError as exc:
        if exc.filename != "docker":
            raise
        return emit({"error": "Docker CLI is missing on the rig. Managed container observation is unavailable.",
                     "kind": "container_runtime_unavailable"}, EXIT_FAIL)
    running = {c["name"] for c in containers}
    g = gpu_check()
    print(json.dumps({
        **record,
        "observed_at": now_iso(),
        "gpu_scan": {"ids": g["ids"], "ok": g["ok"], "errors": g["errors"], "notes": gpu_notes(g),
                     "schema": "rig-hardware-inventory/2",
                     "generation": accelerator_policy.inventory_generation(g["visible"]),
                     # which physical card each index is now, and its path: what the manager records per load
                     "cards": [{k: x.get(k) for k in ("index", "device_id", "legacy_id", "device_uid", "uuid",
                                                      "identity_source", "identity_stable", "name", "total_mb",
                                                      "bus", "pci_bus", "render_node", "location", "addresses",
                                                      "runtime_backends", "link_gen", "link_width", "root_port", "via")}
                               for x in g["visible"]]},
        "gpus": gpu_telemetry(),
        "containers": containers,
        "ports": {str(p): m for p, m in live_ports().items()},
        "mode": st["mode"],
        "last_error": st.get("error"),
        # A profile whose container is no longer running (the guard stopped it, or it crashed) is "gone".
        "profiles": {pid: {**{k: e.get(k) for k in ("port", "gpus", "state", "container", "backend",
                                                   "lease", "model", "ctx_size", "parallel", "per_slot_ctx", "tensor_split", "fit",
                                                   "upstream_model")
                             if k in e or k in ("port", "gpus", "state", "container", "lease")},
                           **({"state": "gone"} if e.get("state") == "ready" and
                              (http_get(f"http://127.0.0.1:{e['port']}/health")[0] != 200
                               if e.get("backend") == "strata" else e.get("container") not in running)
                              else {})}
                     for pid, e in st.get("profiles", {}).items()},
        "jobs": hw_jobs.jobs(),
        "guard": guard_summary(),
        # "Next": the active controller and the queue the rig is working through (hw_plan).
        "plan": plan,
    }, indent=2))
    return 0


def plan_report_safe() -> dict:
    try:
        return open_plan().report()
    except (hw_plan.PlanError, OSError, ValueError) as exc:
        return {"controller": None, "items": [], "next": [], "error": str(exc)}


def cmd_why(args) -> int:
    """Why a runtime is down (for launchers that find their runtime gone)."""
    if args.port is None and not args.container:
        raise RigError("give --port or --container")
    w = why_runtime(args.port, args.container)
    if args.json:
        print(json.dumps(w, indent=2))
        return 0
    say(w["summary"])
    c = w.get("container")
    if c:
        say(f"  container {c['name']} GPU {c['gpus']} :{c['port']} exit={c['exit_code']} "
            f"oom_killed={c['oom_killed']} started={c['started_at']} finished={c['finished_at']}")
    for key, label in (("guard_events", "guard"), ("oom_kills", "oom"), ("log_tail", "log")):
        for line in w.get(key, []):
            say(f"  {label}: {line}")
    return 0


def cmd_start(args) -> int:
    if args.mode == "remote":
        return cmd_start_remote(args)
    if args.mode == "bench":
        raise RigError("bench mode starts with a benchmark load through the rig manager "
                       "(rigctl load-model MODEL --use benchmark, or a lane or campaign); it ends when the last "
                       "profile is unloaded")
    raise RigError("use a manager load request to start a model")


def cmd_stop(args) -> int:
    with Lock():
        st = read_state()
        if args.profiles:
            if st["mode"] not in LOAD_MODES:
                raise RigError(f"profile stop only applies in a load mode {LOAD_MODES} (mode is {st['mode']})")
            missing = [p for p in args.profiles if p not in st.get("profiles", {})]
            if missing:
                raise RigError(f"not loaded: {missing}; loaded: {remote_loaded_summary(st)}")
            for pid in args.profiles:
                say(f"unloading {pid}...")
                st = drop_remote_profile(st, pid)
            say(f"mode: {st['mode']}; loaded: {remote_loaded_summary(st)}")
            return 0
        say(f"stopping {st['mode']}...")
        save_state({**st, "status": "stopping"})
        stop_everything()
    say("idle")
    return 0


def boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return "unknown"


def hold_plan_for_boot() -> None:
    """First start in a new boot: interrupt what was running and hold the plan for the controller."""
    try:
        hold = open_plan().boot(boot_id())
    except (hw_plan.PlanError, OSError, ValueError) as exc:
        say(f"  warning: plan not checked at boot: {exc}")
        return
    if hold:
        say(f"plan held after boot (interrupted: {', '.join(hold['interrupted']) or 'none'}); "
            "waiting for the controller to resume it")


def cmd_boot(_args) -> int:
    """Called by rig-boot.service at power-on: stop managed runtimes, record idle + GPU health, and hold
    the plan for the controller. Boot cleanup is deliberate even though managed containers currently use
    no Docker restart policy: an old mode/state must not survive a future runtime-policy change.
    The cards seen now become the layout later scans compare against; what changed from the previous boot's
    layout is kept with it as a note (a card may have dropped out, or been moved on purpose)."""
    with Lock():
        stop_everything()
        g = gpu_check()
        save_hardware_inventory(g)
        err = None if g["ok"] else f"boot GPU fault: {g['errors']}"
        write_state(mode="idle", status="idle", **({"error": err} if err else {}), **{"from": "boot"})
        if g["visible"]:
            write_atomic(LAYOUT_PATH, json.dumps({
                "recorded_at": now_iso(), "boot_id": boot_id(), "changes_at_boot": g["changes"],
                "generation": accelerator_policy.inventory_generation(g["visible"]),
                "gpus": [{k: x.get(k) for k in ("index", "device_id", "legacy_id", "device_uid", "uuid",
                                                "identity_source", "identity_stable", "name", "bus", "pci_bus",
                                                "location", "addresses", "runtime_backends", "total_mb", "link_gen",
                                                "link_width", "root_port", "via")} for x in g["visible"]],
            }, indent=2) + "\n")
    hold_plan_for_boot()
    say(f"rig idle; gpus {len(g['visible'])} {g['ids']}" + (f" FAULT {g['errors']}" if g["errors"] else ""))
    for c in g["changes"]:
        say(f"  note: changed from the last layout: {c}")
    for n in link_notes(g["visible"]):
        say(f"  note: {n}")
    return 0 if g["ok"] else EXIT_FAIL


def cmd_shared_kv(args) -> int:
    """Delegate shared-chat lifecycle to the rig-side controller; keep its claims authoritative."""
    command = [sys.executable, str(Path(__file__).resolve().with_name("kv_chat_control.py")), args.action]
    if args.model: command += ["--model", args.model]
    if args.chat_id: command += ["--chat-id", args.chat_id]
    if args.message is not None: command += ["--message", args.message]
    if args.max_tokens is not None: command += ["--max-tokens", str(args.max_tokens)]
    if args.expected_instance: command += ["--expected-instance", args.expected_instance]
    if args.expected_reservation: command += ["--expected-reservation", args.expected_reservation]
    if args.expected_used_tokens is not None: command += ["--expected-used-tokens", str(args.expected_used_tokens)]
    if args.gpu is not None: command += ["--gpu", str(args.gpu)]
    if args.context_cap is not None: command += ["--context-cap", str(args.context_cap)]
    if args.main_context_cap is not None: command += ["--main-context-cap", str(args.main_context_cap)]
    return subprocess.run(command, check=False).returncode


def cmd_inspect(args) -> int:
    from inspection import inspect
    payload, code = inspect(args.action, gpus=getattr(args, "gpus", ""),
                            path=getattr(args, "path", ""), config_path=CONFIG_PATH)
    return emit(payload, code)


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="rig", description="Inspect this host and manage local inference.",
        epilog="New rig? Start with rig scan, rig status and rig models list. See docs/NEW_GPU_RIG.md.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    import starter_models
    starter_models.add_commands(sub, sys.modules[__name__])
    s = sub.add_parser('wire', help='Versioned transport for supported rig CLI operations')
    s.add_argument('--request', required=True)
    s.set_defaults(fn=lambda args: __import__('wire').command(args.request, HW_STATE_ROOT / 'wire'))
    s = sub.add_parser('api', help='Versioned standalone lifecycle request; local profiles need no registry')
    s.add_argument('--request', required=True, help='rig-lifecycle/1 JSON request')
    s.set_defaults(fn=lambda args: __import__('lifecycle_api').command(sys.modules[__name__], args.request))
    s = sub.add_parser("inspect", help="read-only versioned inspection; never repairs or loads")
    inspect_sub = s.add_subparsers(dest="action", required=True)
    power = inspect_sub.add_parser("power", help="verify selected cards against the configured power plan")
    power.add_argument("--gpus", required=True)
    path = inspect_sub.add_parser("model-path", help="resolve an archive path on this runtime host")
    path.add_argument("--path", required=True)
    s.set_defaults(fn=cmd_inspect)
    s = sub.add_parser("status", help="show current mode, GPUs and loaded profiles")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("start", help="advanced launch with an admitted spec and placement")
    s.add_argument("mode", choices=MODES)
    s.add_argument("profiles", nargs="*", help="remote: one manager load id with --spec")
    s.add_argument("--force", action="store_true", help="stop the current mode first")
    s.add_argument("--gpus", help="remote, one profile: GPU ids chosen by the rig manager, e.g. 0 or 1,2")
    s.add_argument("--port", type=int, help="remote, one profile: port chosen by the rig manager")
    s.add_argument("--lease", help="remote, one profile: the manager lease it runs under")
    s.add_argument("--detach", action="store_true",
                   help="remote, one profile: run the load as a rig job and return at once (rig observe tracks it)")
    s.add_argument("--queue", action="store_true", help=argparse.SUPPRESS)  # detached job: wait for our turn
    s.add_argument("--json", action="store_true", help="with --detach: print the job as JSON")
    s.add_argument("--cache-ram", type=int, help="remote: llama-server host prompt cache in MiB (controller's "
                                                  "choice per use; default: run_runtime.sh floor 0)")
    s.add_argument("--spec", help="remote, one profile: required manager load spec (JSON: model, gguf_path, ctx_size, tensor_split, ...)")
    s.set_defaults(fn=cmd_start)
    s = sub.add_parser("shared-kv", help="control the loaded shared-weight chat service")
    s.add_argument("action", choices=("status", "start", "attach", "detach", "reset", "turn", "stop"))
    s.add_argument("--model", choices=("qwen3.6:35b-a3b-xl", "nemotron-3.5-bolt:74b-a9b"))
    s.add_argument("--chat-id")
    s.add_argument("--message")
    s.add_argument("--max-tokens", type=int)
    s.add_argument("--expected-used-tokens", type=int)
    s.add_argument("--expected-instance")
    s.add_argument("--expected-reservation")
    s.add_argument("--gpu", type=int)
    s.add_argument("--context-cap", type=int)
    s.add_argument("--main-context-cap", type=int)
    s.set_defaults(fn=cmd_shared_kv)
    sub.add_parser("observe", help="JSON snapshot for the rig manager").set_defaults(fn=cmd_observe)
    s = sub.add_parser("model-fit", help="read-only detailed model fit from the imported library and live cards")
    s.add_argument("--request", required=True, help="JSON model, use, profile, context, and placement preference")
    s.set_defaults(fn=cmd_model_fit)
    s = sub.add_parser("schedule-preview", help="read-only revisioned placement alternatives for workloads")
    s.add_argument("--request", required=True, help="JSON workloads and optional candidate limit")
    s.set_defaults(fn=cmd_schedule_preview)
    s = sub.add_parser("fit-observation", help="store a completed load receipt for rig-owned fit calibration")
    s.add_argument("--row", required=True, help="JSON load or load_failed observation")
    s.set_defaults(fn=cmd_fit_observation)
    sub.add_parser("scan", help="refresh and save the rig-owned hardware inventory").set_defaults(fn=cmd_scan)
    s = sub.add_parser("why", help="why a runtime is down: exit, OOM, guard action, earlyoom")
    s.add_argument("--port", type=int)
    s.add_argument("--container")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_why)
    s = sub.add_parser("lease", help="GPU lease record: list | preview | acquire | renew | release")
    la = s.add_subparsers(dest="action", required=True)
    la.add_parser("list")
    ctl_help = "active controller id (required once a controller is registered: rig controller claim)"
    x = la.add_parser("preview", help="read-only live admission check; acquire still rechecks atomically")
    x.add_argument("--spec", required=True,
                   help='JSON: {gpus_needed:[{min_vram_mb,...}]} or {gpu_ids:[...]}; optional metadata.claim')
    x = la.add_parser("acquire")
    x.add_argument("--spec", required=True,
                   help='JSON: {controller, owner, run_id, gpu_ids, ports, ttl_s, lane, metadata}')
    x.add_argument("--controller", help=ctl_help)
    x = la.add_parser("renew")
    x.add_argument("lease_id")
    x.add_argument("--owner", required=True)
    x.add_argument("--ttl", type=int, default=120)
    x.add_argument("--controller", help=ctl_help)
    x = la.add_parser("release")
    x.add_argument("lease_id")
    x.add_argument("--owner", default="")
    x.add_argument("--force", action="store_true")
    x.add_argument("--controller", help=ctl_help)
    s.set_defaults(fn=cmd_lease)
    s = sub.add_parser("claim", help="take cards out of the shared pool: list | add | remove")
    ca = s.add_subparsers(dest="action", required=True)
    ca.add_parser("list")
    x = ca.add_parser("add")
    x.add_argument("name")
    x.add_argument("--gpus", required=True)
    x.add_argument("--note", default="")
    x.add_argument("--by", default="")
    x.add_argument("--owner", default="", help="who renews it (default: --by)")
    x.add_argument("--ttl", type=int, default=None, help="seconds until it lapses unless renewed (default: never)")
    x.add_argument("--purpose", default="")
    x.add_argument("--model", default="")
    x.add_argument("--controller", help=ctl_help)
    x = ca.add_parser("extend", help="add cards to a claim (a wait collecting cards as they free)")
    x.add_argument("name")
    x.add_argument("--gpus", required=True)
    x.add_argument("--owner", default="")
    x.add_argument("--controller", help=ctl_help)
    x = ca.add_parser("renew")
    x.add_argument("name")
    x.add_argument("--owner", default="")
    x.add_argument("--ttl", type=int, default=None, help="default: the claim's own ttl")
    x.add_argument("--controller", help=ctl_help)
    x = ca.add_parser("remove")
    x.add_argument("name")
    x.add_argument("--controller", help=ctl_help)
    s.set_defaults(fn=cmd_claim)
    s = sub.add_parser("kill", help="operator override: stop runtimes, release leases, drop claims on cards")
    s.add_argument("--gpus", required=True)
    s.add_argument("--reason", default="")
    s.add_argument("--controller", help=ctl_help)
    s.set_defaults(fn=cmd_kill)
    s = sub.add_parser("controller", help="the active controller: show | claim | heartbeat | release")
    co = s.add_subparsers(dest="action", required=True)
    co.add_parser("show")
    for name in ("claim", "heartbeat", "release"):
        x = co.add_parser(name)
        x.add_argument("--id", required=True, help="controller id, e.g. pi or desktop")
        if name == "claim":
            x.add_argument("--force", action="store_true", help="handoff: take over from an active controller")
    s.set_defaults(fn=cmd_controller)
    s = sub.add_parser("plan", help="queue of what to do next: show | add | cancel | run (rig-plan.service)")
    pa = s.add_subparsers(dest="action", required=True)
    x = pa.add_parser("show")
    x.add_argument("--json", action="store_true")
    x = pa.add_parser("add")
    x.add_argument("--controller", required=True)
    x.add_argument("--kind", required=True, choices=hw_plan.KINDS)
    x.add_argument("--args", required=True, help='JSON, e.g. {"profile": "coder-7b", "gpus": [1], "port": 11435}')
    x = pa.add_parser("cancel")
    x.add_argument("item_id")
    x.add_argument("--controller", required=True)
    x = pa.add_parser("resume", help="the active controller clears the hold after a reboot")
    x.add_argument("--controller", required=True)
    x = pa.add_parser("restore", help="write back the controller's newer copy of the plan")
    x.add_argument("--controller", required=True)
    x.add_argument("--doc", required=True, help="the plan report the controller kept (JSON)")
    pa.add_parser("run")
    s.set_defaults(fn=cmd_plan)
    s = sub.add_parser("run", help="long runs started from job plan items: list | stop | dismiss")
    ra = s.add_subparsers(dest="action", required=True)
    ra.add_parser("list")
    for name in ("stop", "dismiss"):
        x = ra.add_parser(name)
        x.add_argument("run")
        x.add_argument("--controller", required=True)
        x.add_argument("--reason", default="")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("stop", help="unload named profiles (no names stops everything)")
    s.add_argument("profiles", nargs="*", help="remote profile ids to unload (default: stop everything)")
    s.set_defaults(fn=cmd_stop)
    sub.add_parser("boot", help="initialize rig state at boot").set_defaults(fn=cmd_boot)
    args = ap.parse_args()
    if args.cmd not in ("inspect", "api", "wire", "models"):
        STATE_PATH.parent.mkdir(exist_ok=True)
    try:
        return args.fn(args)
    except RigError as exc:
        say(f"error: {exc}")
        return exc.code


if __name__ == "__main__":
    raise SystemExit(main())
