"""New rig preflight with optional private site initialization. Never starts inference or reserves hardware."""
import argparse
import json
import os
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


def summary(data):
    """Allowlist only non-identifying capacity fields."""
    return [{"vendor": d["vendor"] if d.get("vendor") in ("nvidia", "amd") else "unknown",
             "memory_total_bytes": d["memory_total_bytes"],
             "memory_available_bytes": d["memory_total_bytes"] - d["memory_used_bytes"]}
            for d in inventory(data)["devices"]]


def private_write(path, body):
    with open(path, "x", encoding="utf-8",
              opener=lambda name, flags: os.open(name, flags, 0o600)) as output:
        output.write(body)


def init_site(model_root):
    root = model_root.resolve(strict=True)
    if not root.is_dir() or not os.access(root, os.R_OK | os.X_OK):
        raise ValueError("Choose a readable directory for local models.")
    path = Path(os.environ.get("RIG_SITE_CONFIG", ROOT / "shared/rig_site_config.json"))
    if not path.is_absolute():
        raise ValueError("Use an absolute RIG_SITE_CONFIG path.")
    private_write(path, json.dumps({"model_search_roots": [str(root)]}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true", help="query the local GPU host")
    parser.add_argument("--runtime", action="store_true", help="verify local lifecycle API capabilities")
    parser.add_argument("--output", type=Path, help="new private JSON receipt, never overwritten")
    parser.add_argument("--summary", action="store_true", help="discover capacity without device identifiers")
    parser.add_argument("--init-site", type=Path, metavar="MODEL_DIR",
                        help="create a private model search configuration after successful checks")
    args = parser.parse_args()
    if args.summary and args.inventory:
        parser.error("choose either --summary or --inventory")
    if args.init_site and args.output:
        parser.error("create the site and the receipt in separate steps")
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
        if args.summary:
            result["devices"] = summary(accelerator_telemetry.snapshot("all"))
        if args.init_site:
            init_site(args.init_site)
            result["site_created"] = True
        result["status"] = "inventory_checked" if args.inventory or args.summary else "checkout_checked"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        result["error"] = ("Preflight failed. Check checkout, driver, telemetry and site path privately."
                           if args.summary else str(exc))
    result["finished"] = datetime.now(timezone.utc).isoformat()
    body = json.dumps(result, indent=2) + "\n"
    if args.output:
        try:
            private_write(args.output, body)
        except OSError as exc:
            parser.error(str(exc))
        print(result["status"], result.get("error", ""), args.output)
    else:
        print(body, end="")
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
