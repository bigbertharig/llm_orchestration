#!/usr/bin/env python3
"""NVIDIA and AMD GPU power caps at boot. Rig-side, runs as root (rig-power.service).

    hw_power.py apply [--dry-run]     set every card to its planned limit (needs root)
    hw_power.py show [--json]         current, default, planned limit per card
    hw_power.py check --gpus 1,3|all [--repair]
                                      exit 0 when those cards run at their planned limit; --repair
                                      re-applies once (sudo -n systemctl restart rig-power.service)

`nvidia-smi -pl` and AMD `power1_cap` do not survive a reboot. The enabled
rig-power.service applies the installed rig-local `brain/hw/power.json` at boot.
See power_profiles/README.md to create and install a profile for a new rig.
If no policy is installed, cards retain their factory defaults.

NVIDIA rules may use by_model and by_index (the latter wins). AMD rules use
by_amd_device (PCI vendor:device:subsystem-vendor:subsystem-device) or
by_amd_pci (full PCI bus address; wins). Values are watts and are clamped
to each card's supported range. Temporary overrides go in
/run/rig/power_override.json and are cleared at boot. NVIDIA managed loads
re-check their selected caps; AMD managed admission is still pending.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import os

LOCAL = Path(__file__).resolve().parents[2]
# Rig-local hardware state, whichever copy of this file runs (rig checkout or the shared drive's copy).
_HW = Path(os.getenv("RIG_HW_DIR") or str(LOCAL / "brain" / "hw"))
CONFIG_PATH = _HW / "power.json"
OVERRIDE_PATH = Path(os.getenv("RIG_POWER_OVERRIDE") or "/run/rig/power_override.json")
DEFAULT_RULES = {"by_model": {}, "by_index": {}, "by_amd_device": {}, "by_amd_pci": {}}


def load_rules(path: Path = CONFIG_PATH, override: Path | None = None) -> dict:
    rules = json.loads(json.dumps(DEFAULT_RULES))
    for f in (path, OVERRIDE_PATH if override is None else override):
        if f.is_file():
            for key, value in json.loads(f.read_text(encoding="utf-8")).items():
                if isinstance(value, dict) and isinstance(rules.get(key), dict):
                    rules[key].update(value)
    return rules


def cards() -> list[dict]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,power.limit,power.default_limit,power.min_limit,power.max_limit",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=True).stdout
    rows = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 6 and p[0].isdigit():
            rows.append({"index": int(p[0]), "name": p[1], "limit_w": float(p[2]), "default_w": float(p[3]),
                         "min_w": float(p[4]), "max_w": float(p[5])})
    return rows


def amd_cards(sysfs_root: Path = Path("/sys/bus/pci/devices")) -> list[dict]:
    """Discover AMD GPUs with a writable hwmon PPT cap, using PCI identity, not render-node order."""
    rows = []
    for device in sorted(sysfs_root.glob("*")):
        try:
            vendor = (device / "vendor").read_text().strip().removeprefix("0x")
            if vendor != "1002" or not any(device.glob("drm/renderD*")):
                continue
            caps = list(device.glob("hwmon/hwmon*/power1_cap"))
            if len(caps) != 1:
                continue
            card_id = ":".join((vendor, (device / "device").read_text().strip().removeprefix("0x"),
                                (device / "subsystem_vendor").read_text().strip().removeprefix("0x"),
                                (device / "subsystem_device").read_text().strip().removeprefix("0x")))
            cap = caps[0]
            rows.append({"pci_bus": device.name, "device_key": card_id, "cap_path": cap,
                         "limit_w": int(cap.read_text()) / 1e6,
                         "default_w": int((cap.parent / "power1_cap_default").read_text()) / 1e6,
                         "min_w": int((cap.parent / "power1_cap_min").read_text()) / 1e6,
                         "max_w": int((cap.parent / "power1_cap_max").read_text()) / 1e6})
        except (OSError, ValueError):
            continue
    return rows


def planned_amd(card: dict, rules: dict) -> float:
    want = rules.get("by_amd_pci", {}).get(card["pci_bus"])
    if want is None:
        want = rules.get("by_amd_device", {}).get(card["device_key"], card["default_w"])
    return max(card["min_w"], min(card["max_w"], float(want)))


def planned(card: dict, rules: dict) -> float:
    """The limit this card should run at (pure)."""
    want = rules.get("by_index", {}).get(str(card["index"]))
    if want is None:
        rule = next((w for model, w in rules.get("by_model", {}).items() if model in card["name"]), None)
        if isinstance(rule, dict):  # watts per factory default limit (overclocked boards differ)
            rule = rule.get(f"{card['default_w']:.0f}")
        want = rule
    if want is None:
        want = card["default_w"]
    return max(card["min_w"], min(card["max_w"], float(want)))


def cmd_show(args) -> int:
    rules = load_rules()
    nvidia = [{**c, "planned_w": planned(c, rules)} for c in cards()]
    amd = [{k: v for k, v in c.items() if k != "cap_path"} | {"vendor": "amd", "planned_w": planned_amd(c, rules)}
           for c in amd_cards()]
    if args.json:
        print(json.dumps(nvidia + amd, indent=2))
    else:
        for r in nvidia:
            print(f"GPU{r['index']} {r['name']:<28} now {r['limit_w']:.0f} W  planned {r['planned_w']:.0f} W  "
                  f"(default {r['default_w']:.0f}, range {r['min_w']:.0f}-{r['max_w']:.0f})")
        for r in amd:
            print(f"AMD {r['pci_bus']} {r['device_key']} now {r['limit_w']:.0f} W  "
                  f"planned {r['planned_w']:.0f} W (default {r['default_w']:.0f})")
        print(f"sum planned GPU caps {sum(r['planned_w'] for r in nvidia + amd):.0f} W")
    return 0


def cmd_apply(args) -> int:
    rules, failed = load_rules(), 0
    for c in cards():
        want = planned(c, rules)
        if abs(c["limit_w"] - want) < 0.5:
            print(f"GPU{c['index']} {c['name']}: {want:.0f} W (already)")
            continue
        cmd = ["nvidia-smi", "-i", str(c["index"]), "-pl", f"{want:.0f}"]
        if args.dry_run:
            print("would run: " + " ".join(cmd))
            continue
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        ok = proc.returncode == 0
        failed += not ok
        print(f"GPU{c['index']} {c['name']}: {c['limit_w']:.0f} -> {want:.0f} W {'ok' if ok else 'FAILED'}"
              + ("" if ok else f": {(proc.stdout + proc.stderr).strip()[-200:]}"))
    for c in amd_cards():
        want = planned_amd(c, rules)
        if abs(c["limit_w"] - want) < 0.5:
            print(f"AMD {c['pci_bus']}: {want:.0f} W (already)")
            continue
        if args.dry_run:
            print(f"would write {want:.0f} W to {c['cap_path']}")
            continue
        try:
            c["cap_path"].write_text(f"{want * 1e6:.0f}\n")
            actual = int(c["cap_path"].read_text()) / 1e6
            ok = abs(actual - want) < 0.5
            detail = "" if ok else f": read back {actual:.0f} W"
        except (OSError, ValueError) as exc:
            ok, detail = False, f": {exc}"
        failed += not ok
        print(f"AMD {c['pci_bus']}: {c['limit_w']:.0f} -> {want:.0f} W {'ok' if ok else 'FAILED'}{detail}")
    return 1 if failed else 0


def mismatches(gpus: str, rules: dict) -> list[str]:
    wanted = None if gpus == "all" else {int(g) for g in gpus.split(",") if g.strip()}
    return [f"GPU{c['index']} {c['name']} at {c['limit_w']:.0f} W, planned {planned(c, rules):.0f} W"
            for c in cards() if (wanted is None or c["index"] in wanted)
            and abs(c["limit_w"] - planned(c, rules)) >= 0.5]


def cmd_check(args) -> int:
    rules = load_rules()
    try:
        bad = mismatches(args.gpus, rules)
    except (OSError, subprocess.SubprocessError) as exc:
        # Same rule as the guard: no reading admits with a warning (a broken driver fails the load anyway).
        print(f"warning: cannot read GPU power limits ({exc}); not checked", file=sys.stderr)
        return 0
    if bad and args.repair and os.getenv("HW_POWER_REPAIR", "on") != "off":
        print("power limits off plan (" + "; ".join(bad) + "); re-applying with rig-power.service", file=sys.stderr)
        subprocess.run(["sudo", "-n", "systemctl", "restart", "rig-power.service"], capture_output=True,
                       text=True, timeout=60)
        bad = mismatches(args.gpus, rules)
    if bad:
        print("power limits off plan: " + "; ".join(bad) + ". Fix: sudo systemctl restart rig-power.service "
              "(scripts/rig/hw_power.py)", file=sys.stderr)
        return 2
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("apply"); s.add_argument("--dry-run", action="store_true"); s.set_defaults(fn=cmd_apply)
    s = sub.add_parser("show"); s.add_argument("--json", action="store_true"); s.set_defaults(fn=cmd_show)
    s = sub.add_parser("check"); s.add_argument("--gpus", required=True); s.add_argument("--repair", action="store_true")
    s.set_defaults(fn=cmd_check)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
