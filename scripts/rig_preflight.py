"""Read-only new rig preflight. Never starts inference or reserves hardware."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import accelerator_telemetry

ROOT = Path(__file__).resolve().parents[1]


def git(path, *args):
    p = subprocess.run(["git", "-C", str(path), *args], capture_output=True,
                       text=True, timeout=30)
    if p.returncode:
        raise ValueError(f"Cannot verify {path.name} checkout ({args[0]})")
    return p.stdout.strip()


def checkout(path, required):
    if Path(git(path, "rev-parse", "--show-toplevel")).resolve() != path.resolve():
        raise ValueError(f"{path.name} needs its own checkout")
    for name in required:
        if not (path / name).is_file():
            raise ValueError(f"{path.name} missing {name}")
        git(path, "ls-files", "--error-unmatch", "--", name)
    dirty = git(path, "status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise ValueError(f"{path.name} has tracked changes. Use a clean checkout.")
    return git(path, "rev-parse", "HEAD")


def inventory(data):
    devices = data.get("devices")
    if data.get("schema") != "accelerator-telemetry/1" or not isinstance(devices, list) or not devices:
        raise ValueError("No usable telemetry. Run on the GPU node and check the driver.")
    ids = set()
    for card in devices:
        if not isinstance(card, dict):
            raise ValueError("Malformed device record")
        uid = card.get("id")
        if not isinstance(uid, str) or not uid.strip() or uid in ids:
            raise ValueError("Missing or duplicate device identity")
        ids.add(uid)
        total, used = card.get("memory_total_bytes"), card.get("memory_used_bytes")
        if type(total) is not int or type(used) is not int or not 0 <= used <= total or not total:
            raise ValueError("Missing or inconsistent device memory readings")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true", help="query the local GPU host")
    parser.add_argument("--runtime", action="store_true", help="verify local lifecycle API capabilities")
    parser.add_argument("--output", type=Path, help="new private JSON receipt, never overwritten")
    args = parser.parse_args()
    result = dict(schema="gpu-rig-preflight/1", authorized=False, status="failed",
                  started=datetime.now(timezone.utc).isoformat())
    try:
        if sys.version_info < (3, 11):
            raise ValueError("Use Python 3.11 or newer")
        result["llm_orchestration"] = checkout(ROOT, [
            "scripts/rig_preflight.py", "scripts/accelerator_telemetry.py",
            "shared/scripts/rig/rig.py", "shared/model_library/model_library.json",
            "shared/scripts/llama_runtime/run_runtime.sh"])
        if args.runtime:
            request = json.dumps(dict(schema="rig-lifecycle/1", operation="capabilities"))
            child = subprocess.run([sys.executable, "-B", str(ROOT/"shared/scripts/rig/rig.py"),
                                    "api", "--request", request],
                                   timeout=25, capture_output=True, text=True)
            if child.returncode:
                raise ValueError("Lifecycle CLI unavailable. Check requirements.txt and docs/STANDALONE.md")
            cap = json.loads(child.stdout)
            needed = {"profile.register", "load", "observe", "stop", "controller.claim"}
            if (cap.get("schema") != "rig-lifecycle/1" or cap.get("ok") is not True
                    or not needed.issubset(cap.get("operations", []))):
                raise ValueError("Missing lifecycle capabilities")
            result["lifecycle"] = "capabilities_checked"
        if args.inventory:
            result["telemetry"] = inventory(accelerator_telemetry.snapshot("all"))
        result["status"] = "inventory_checked" if args.inventory else "checkout_checked"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        result["error"] = str(exc)
    result["finished"] = datetime.now(timezone.utc).isoformat()
    body = json.dumps(result, indent=2) + "\n"
    if args.output:
        try:
            with args.output.open("x") as output:
                output.write(body)
        except OSError as exc:
            parser.error(str(exc))
        print(result["status"], result.get("error", ""), args.output)
    else:
        print(body, end="")
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
