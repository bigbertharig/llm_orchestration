#!/usr/bin/env python3
"""Import Benchmarking model knowledge into Orchestration-owned runtime files.

The rig boot and plan services use sync-if-available. If Benchmarking is absent,
the last valid local snapshot stays in service and its source hash is logged.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


SHARED = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SHARED.parent / "tools"))
import generate_profiles as gen
from scenario_projection import project
sys.path.insert(0, str(SHARED / "scripts" / "rig"))
import reviewed_evidence

MODEL_LIBRARY_DIR = SHARED / "model_library"
DEFAULT_SOURCE = SHARED.parent.parent / "benchmarking"
SNAPSHOT = MODEL_LIBRARY_DIR / "model_library.json"
CATALOG = MODEL_LIBRARY_DIR / "models.catalog.json"
ACCESS = MODEL_LIBRARY_DIR / "model_access.json"
TUNING = MODEL_LIBRARY_DIR / "model_tuning_profiles.json"
SOURCE_NAME = "model_library_export.json"


def would_downgrade_registry(current: dict, candidate: dict) -> bool:
    """Detect an older dated registry for unattended boot imports.

    Explicit ``sync`` remains the operator escape hatch for an intentional rollback.
    """
    old = current.get("registry", {}).get("updated")
    new = candidate.get("registry", {}).get("updated")
    if not isinstance(old, str) or not isinstance(new, str):
        return False
    try:
        return datetime.fromisoformat(new).date() < datetime.fromisoformat(old).date()
    except ValueError:
        return False


def verify_local_snapshot() -> str:
    snapshot = read_json(SNAPSHOT)
    reviewed_evidence.verify(snapshot)
    check_admission(snapshot["registry"])
    digest = snapshot.get("source_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("local Orchestration snapshot has no Benchmarking source hash")
    if not snapshot.get("registry", {}).get("models"):
        raise ValueError("local Orchestration model registry is empty")
    for path in (CATALOG, ACCESS, TUNING):
        if not isinstance(read_json(path), dict):
            raise ValueError(f"local Orchestration projection is invalid: {path.name}")
    if snapshot.get("schema") != "orchestration-model-library/2" or gen.verify_local_snapshot() != digest:
        raise ValueError("controller and rig snapshots must use the same library")
    return digest


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rendered(value: dict) -> str:
    return json.dumps(value, indent=2, ensure_ascii=True) + "\n"


def check_admission(registry):
    for model, entry in registry["models"].items():
        if ((entry.get("loading_stage") or {}).get("state") == "blocked"
                and entry.get("status") == "active" and not entry.get("in_testing")):
            raise ValueError(f"blocked model marked for routine use: {model}")


def build(source: Path) -> tuple[dict, ...]:
    artifact = gen.load_export(source)
    policy = gen.load_policy()
    registry = artifact["registry"]
    if registry.get("schema") != "model-registry/1":
        raise ValueError("unsupported benchmarking registry schema")
    check_admission(registry)
    gen.validate_policy(policy, registry)
    library = gen.ExportLibrary(artifact)
    offers, errors = gen.build(policy["routes"], library, registry)
    if errors:
        raise ValueError(", ".join(errors))
    recipes = gen.load_recipes(artifact, registry)
    subagents = gen.load_subagent_catalog(artifact, registry)
    summary = {**artifact["summary"], "source_sha256": artifact["source_sha256"]}
    controller = gen.build_catalog(library, registry, policy, summary, recipes, subagents)
    if "scenario_library" in artifact:
        controller["agent_scenarios"] = project(artifact, controller["models"])
    catalog = artifact["models_catalog"]
    tuning = artifact["tuning_profiles"]
    resolved_tuning = artifact["resolved_tuning_profiles"]
    if not isinstance(tuning.get("models"), dict):
        raise ValueError("benchmarking tuning profiles have no models")
    if not isinstance(resolved_tuning, dict) or set(resolved_tuning) != set(tuning["models"]):
        raise ValueError("benchmarking resolved tuning profiles are incomplete")
    if subagents.get("schema_version") != 1 or not isinstance(subagents.get("candidates"), dict):
        raise ValueError("benchmarking subagent catalog is invalid")
    models = registry.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("benchmarking registry has no models")
    # Both consumers use Benchmarking's exact merged profiles.
    runtime_models = {mid: {**entry, "profiles": artifact["resolved_profiles"][mid]}
                      for mid, entry in models.items()}
    snapshot = {
        "schema": "orchestration-model-library/2",
        "source_sha256": artifact["source_sha256"],
        "registry": {**registry, "models": runtime_models},
        "roles": policy["roles"],
        "load_recipes": recipes,
        "subagent_catalog": subagents,
        "resolved_tuning_profiles": resolved_tuning,
    }
    reviewed_evidence.verify(snapshot)
    # The local interactive model list is a planning projection, not a ready roster.
    access = {
        "schema_version": 1,
        "models": sorted(name for name, entry in models.items()
                         if entry.get("status") == "active" and not entry.get("in_testing")
                         and "interactive" in entry.get("profiles", {})),
    }
    return snapshot, catalog, access, tuning, controller, offers


def changes(old: dict, new: dict) -> dict[str, list[str]]:
    before, after = set(old), set(new)
    return {
        "added": sorted(after - before),
        "removed": sorted(before - after),
        "changed": sorted(key for key in before & after if old[key] != new[key]),
    }


def report(snapshot: dict, catalog: dict, access: dict, tuning: dict) -> dict:
    try:
        old = read_json(SNAPSHOT)
        old_catalog = read_json(CATALOG)
        old_access = read_json(ACCESS)
        old_tuning = read_json(TUNING)
    except (OSError, ValueError):
        old, old_catalog, old_access, old_tuning = {}, {}, {}, {}
    old_comparable = {key: value for key, value in old.items() if key != "imported_at"}
    return {
        "source_sha256": snapshot["source_sha256"],
        "current_sha256": old.get("source_sha256"),
        "models": changes(old.get("registry", {}).get("models", {}), snapshot["registry"]["models"]),
        "roles": changes(old.get("roles", {}), snapshot["roles"]),
        "load_recipes": changes(old.get("load_recipes", {}).get("recipes", {}),
                                snapshot["load_recipes"]["recipes"]),
        "subagents": changes(old.get("subagent_catalog", {}).get("candidates", {}),
                             snapshot["subagent_catalog"]["candidates"]),
        "catalog_changed": old_catalog != catalog or CATALOG.read_text(encoding="utf-8") != rendered(catalog),
        "placement_evidence_changed": (old.get("registry", {}).get("placement_evidence", [])
                                       != snapshot["registry"].get("placement_evidence", [])),
        "interactive_models_changed": old_access != access,
        "tuning_profiles_changed": old_tuning != tuning,
        "runtime_image_changed": old.get("registry", {}).get("runtime_image") != snapshot["registry"].get("runtime_image"),
        "orchestration_defaults_changed": old.get("registry", {}).get("orchestration_defaults") != snapshot["registry"].get("orchestration_defaults"),
        "pending": (not old.get("imported_at") or old_comparable != snapshot or old_catalog != catalog
                    or old_access != access or old_tuning != tuning or
                    SNAPSHOT.read_text(encoding="utf-8") != rendered({**snapshot, "imported_at": old.get("imported_at")})
                    or CATALOG.read_text(encoding="utf-8") != rendered(catalog)
                    or TUNING.read_text(encoding="utf-8") != rendered(tuning)),
    }


def write_files(files: dict[Path, dict]) -> None:
    staged: dict[Path, Path] = {}
    previous: dict[Path, tuple[bytes | None, str | None]] = {}
    replaced: list[Path] = []
    try:
        for path, data in files.items():
            previous[path] = (None, os.readlink(path)) if path.is_symlink() else (path.read_bytes(), None) if path.is_file() else (None, None)
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent,
                                             prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
                json.dump(data, handle, indent=2, ensure_ascii=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
                os.chmod(handle.name, path.stat().st_mode & 0o777 if path.exists() else 0o600)
                staged[path] = Path(handle.name)
        for path, temp in staged.items():
            os.replace(temp, path)
            replaced.append(path)
    except Exception:
        for path in reversed(replaced):
            content, link = previous[path]
            if link is not None:
                path.unlink(missing_ok=True)
                path.symlink_to(link)
            elif content is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(content)
        raise
    finally:
        for temp in staged.values():
            temp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("sync", "what-new", "check", "sync-if-available"), default="what-new")
    parser.add_argument("--source", type=Path, default=Path(os.getenv("BENCHMARKING_ROOT", DEFAULT_SOURCE)))
    args = parser.parse_args()
    with Path(__file__).open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return run(args)


def run(args) -> int:
    try:
        if args.action == "sync-if-available" and not (args.source / SOURCE_NAME).is_file():
            print(f"Benchmarking unavailable; using Orchestration snapshot {verify_local_snapshot()}")
            return 0
        snapshot, catalog, access, tuning, controller, offers = build(args.source.resolve())
        if args.action == "sync-if-available" and SNAPSHOT.is_file():
            current = read_json(SNAPSHOT)
            if would_downgrade_registry(current, snapshot):
                print(f"Benchmarking source {snapshot['source_sha256']} from {args.source}: "
                      f"older than deployed registry {current['source_sha256']}; keeping deployed snapshot")
                verify_local_snapshot()
                return 0
        summary = report(snapshot, catalog, access, tuning)
        previous = read_json(gen.OUTPUT_PATH) if gen.OUTPUT_PATH.is_file() else {}
        summary["agent_scenarios_changed"] = (
            read_json(gen.CATALOG_PATH).get("agent_scenarios") if gen.CATALOG_PATH.is_file() else None
        ) != controller.get("agent_scenarios")
        summary["routes"] = changes({row["id"]: row for row in previous.get("remote_profiles", [])},
                                    {row["id"]: row for row in offers["remote_profiles"]})
        for path, data in ((gen.CATALOG_PATH, controller), (gen.OUTPUT_PATH, offers)):
            stale = not path.exists() or path.read_text(encoding="utf-8") != rendered(data)
            summary[path.name] = "pending" if stale else "current"
            summary["pending"] |= stale
        if args.action in ("sync", "sync-if-available") and summary["pending"]:
            snapshot["imported_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            write_files({SNAPSHOT: snapshot, CATALOG: catalog, ACCESS: access, TUNING: tuning,
                         gen.CATALOG_PATH: controller, gen.OUTPUT_PATH: offers})
            summary["pending"] = False
            summary["synced"] = True
            summary[gen.CATALOG_PATH.name] = summary[gen.OUTPUT_PATH.name] = "current"
        if args.action == "sync-if-available":
            state = "updated" if summary.get("synced") else "current"
            print(f"Benchmarking source {summary['source_sha256']} from {args.source}: {state}")
        else:
            print(json.dumps(summary, indent=2))
        return 1 if args.action == "check" and summary["pending"] else 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        if args.action == "sync-if-available":
            print(f"Benchmarking update unavailable: {exc}", file=sys.stderr)
            print(f"Using Orchestration snapshot {verify_local_snapshot()}")
            return 0
        print(f"model-library import: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
