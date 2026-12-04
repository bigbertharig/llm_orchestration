#!/usr/bin/env python3
"""Certify a llama-runtime image against every model the rig actually uses.

The model list is every model named by an imported role or in orchestration's
local interactive model list, plus promotion-critical
Nemotron six-card and Mellum split loads. Each loads alone on its normal lane with its
orchestration profile (default profile if it has none), must give a clean answer to the litmus
question (no leaked reasoning) and answer a completion request, and is stopped before the next.
Results go to the share under logs/runtime_upgrades/.

    smoke_runtime.py llama-runtime:b11669-candidate
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[1]  # <tree>/scripts/llama_runtime -> <tree>
sys.path.insert(0, str(TREE / "model_library"))
import orchestration_model_library as model_library  # noqa: E402
sys.path.insert(0, str(TREE / "scripts" / "rig"))
from model_paths import resolve_hotset_gguf  # noqa: E402

PORT = 11450  # outside every mode's port range
NAME = "llama-runtime-smoke"
LOAD_TIMEOUT_S = 600
LITMUS = "What is 15 * 37? Reply with ONLY the number."
RESULTS_DIR = Path("/mnt/shared/logs/runtime_upgrades")
PROMOTION_MODELS = ("nemotron-3.5-bolt:74b-a9b", "mellum2.1:12b-a2.5b")
# The six-card Nemotron split was measured at 226,816 context on the current rig.
NEMOTRON_SPLIT = "47,8,12,9,7,6"


def lane(entry: dict, model_id: str) -> tuple[str, str | None]:
    """(docker gpus, tensor split) for a model's normal placement."""
    if model_id == "nemotron-3.5-bolt:74b-a9b":
        return "device=0,1,2,3,4,5", NEMOTRON_SPLIT
    sched = entry.get("schedule", {})
    if sched.get("placement") == "split_gpu":
        return "device=1,3", "1,1"
    if int(sched.get("tier", 1)) >= 3:
        return "device=0", None
    return "device=1", None


def models_in_use() -> list[str]:
    roles = model_library.load_roles()
    used = [spec["model"] for spec in roles["roles"].values()]
    access = json.loads((TREE / "model_library" / "model_access.json").read_text(encoding="utf-8"))
    used += access["models"]
    used += PROMOTION_MODELS
    return list(dict.fromkeys(used))


def replay_counts(gpus: str) -> dict[str, int]:
    """Read NVIDIA PCIe replays so a candidate smoke records link instability."""
    result = {}
    for gpu in gpus.removeprefix("device=").split(","):
        info = subprocess.run(["nvidia-smi", "-q", "-i", gpu], capture_output=True, text=True)
        match = re.search(r"Replays Since Reset\s*:\s*(\d+)", info.stdout)
        if match:
            result[gpu] = int(match.group(1))
    return result


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read())


def ready() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def stop() -> None:
    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)


def smoke(image: str, model_id: str, registry: dict, config: dict) -> dict:
    entry = registry["models"][model_id]
    profile = "orchestration" if "orchestration" in entry["profiles"] else "default"
    r = model_library.resolve(model_id, profile, registry)
    gpus, split = lane(entry, model_id)
    split = r.get("tensor_split") or split
    gguf = str(resolve_hotset_gguf(r["gguf_path"], config))
    cmd = [str(HERE / "run_runtime.sh"), "--name", NAME, "--model", gguf, "--port", str(PORT),
           "--gpus", gpus, "--image", image, "--ctx-size", str(r["runtime"]["ctx_size"]),
           "--batch-size", str(r["runtime"].get("batch_size", 64)), "--memory-limit", "20g"]
    if split and "," in gpus:
        cmd += ["--tensor-split", split]
    for arg in r.get("extra_args", []):
        cmd += ["--extra-arg", str(arg)]
    result = {"model": model_id, "profile": profile, "gpus": gpus, "gguf": gguf, "ok": False}
    stop()
    started = time.time()
    launch = subprocess.run(cmd, capture_output=True, text=True)
    if launch.returncode != 0:
        result["error"] = f"launch failed: {launch.stderr.strip()[-400:]}"
        return result
    while time.time() - started < LOAD_TIMEOUT_S and not ready():
        running = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", NAME],
                                 capture_output=True, text=True).stdout.strip()
        if running != "true":
            break
        time.sleep(3)
    result["load_s"] = round(time.time() - started, 1)
    try:
        if not ready():
            raise RuntimeError("not ready")
        # Litmus from NEW_MODEL_INTEGRATION: a clean short answer. Catches builds where a model's
        # thinking leaks into content (b11669 changed --reasoning-budget 0 for Gemma 4).
        # Thinking profiles can spend the first 64 tokens in reasoning.
        # Keep the short-answer assertion, but allow enough output for a final answer.
        reasoning_on = any(
            r.get("extra_args", [])[i:i + 2] == ["--reasoning", "on"]
            for i in range(len(r.get("extra_args", [])) - 1)
        )
        chat = post("/v1/chat/completions", {"messages": [{"role": "user", "content": LITMUS}],
                                             "max_tokens": 512 if reasoning_on else 64,
                                             "temperature": 0})
        post("/v1/completions", {"prompt": "Say OK", "max_tokens": 4})
        # The short litmus alone cannot catch the reported Mellum CUDA decode regression.
        if model_id == "mellum2.1:12b-a2.5b":
            started_decode = time.monotonic()
            speed = post("/v1/completions", {
                "prompt": "Continue this list with many more items: 1, 2, 3, 4, 5,",
                "max_tokens": 128, "temperature": 0,
            })
            elapsed = time.monotonic() - started_decode
            usage = speed.get("usage") or {}
            tokens = int(usage.get("completion_tokens") or 0)
            if tokens < 32:
                raise RuntimeError(f"speed probe produced only {tokens} tokens")
            timings = speed.get("timings") or {}
            result["decode_tps"] = round(float(timings.get("predicted_per_second") or tokens / elapsed), 2)
            result["decode_tokens"] = tokens
        content = str(chat["choices"][0]["message"].get("content") or "").strip()
        result["reply"] = content[:40]
        if "555" not in content or len(content) > 12 or "<think" in content:
            raise RuntimeError(f"litmus answer not clean: {content[:80]!r}")
        result["ok"] = True
    except Exception as exc:
        logs = subprocess.run(["docker", "logs", "--tail", "12", NAME], capture_output=True, text=True)
        result["error"] = f"{exc}: {(logs.stdout + logs.stderr).strip()[-600:]}"
    finally:
        stop()
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--model", action="append", default=[], help="limit to these model ids")
    ap.add_argument("--baseline", type=Path, help="previous smoke JSON; reject Mellum decode below 70%%")
    ap.add_argument("--min-speed-ratio", type=float, default=0.70)
    args = ap.parse_args()

    status = subprocess.run(["rig", "status", "--json"], capture_output=True, text=True)
    if status.returncode == 0 and json.loads(status.stdout).get("mode") != "idle":
        print("rig is not idle; run `rig stop` first", file=sys.stderr)
        return 2
    baseline = {}
    if args.baseline:
        baseline_data = json.loads(args.baseline.read_text(encoding="utf-8"))
        baseline = {r["model"]: r for r in baseline_data.get("results", [])}
    registry = model_library.load_registry()
    selected = args.model or models_in_use()
    if ("mellum2.1:12b-a2.5b" in selected
            and args.image != registry.get("runtime_image")
            and not args.baseline):
        print("candidate Mellum smoke requires --baseline with a stable-image receipt", file=sys.stderr)
        return 2
    config = json.loads((TREE / "agents" / "config.json").read_text(encoding="utf-8"))
    results = []
    for model_id in selected:
        expected_gpus, _ = lane(registry["models"][model_id], model_id)
        before = replay_counts(expected_gpus)
        res = smoke(args.image, model_id, registry, config)
        after = replay_counts(expected_gpus)
        res["pcie_replay_before"] = before
        res["pcie_replay_after"] = after
        res["pcie_replay_delta"] = {gpu: count - before[gpu] for gpu, count in after.items()
                                    if gpu in before}
        old = baseline.get(model_id)
        if old and model_id == "mellum2.1:12b-a2.5b" and old.get("decode_tps") and res.get("decode_tps"):
            ratio = res["decode_tps"] / float(old["decode_tps"])
            res["decode_ratio_vs_baseline"] = round(ratio, 3)
            if ratio < args.min_speed_ratio:
                res["ok"] = False
                res["error"] = f"decode {ratio:.2f}x baseline, below {args.min_speed_ratio:.2f}x"
        results.append(res)
        state = "ok  " if res["ok"] else "FAIL"
        print(f"{state} {model_id:<22} {res['gpus']:<11} load {res.get('load_s', '-')}s  "
              f"{res.get('reply', res.get('error', ''))[:90]}", flush=True)
    failed = [r for r in results if not r["ok"]]
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / f"{args.image.split(':')[-1]}_{datetime.now():%Y%m%d_%H%M%S}.json"
        out.write_text(json.dumps({"image": args.image, "results": results}, indent=2) + "\n")
        print(f"results: {out}")
    except OSError as exc:
        print(f"note: results not written ({exc})")
    print(f"{len(results) - len(failed)}/{len(results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
