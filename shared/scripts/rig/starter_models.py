"""First-run model discovery, verified downloads and standalone inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import shlex
import sys
import threading
import uuid

from filelock import FileLock

import lifecycle_api

CATALOG = Path(__file__).resolve().parents[2] / "model_library" / "starters.json"
DEFAULT_PROMPT = "What is 2 + 2? Reply with just the number."


def starters(rig):
    registry = rig.orchestration_model_library.load_registry()
    for mid, source in json.loads(CATALOG.read_text()).items():
        entry = registry["models"][mid]
        relative = Path(entry["gguf"])
        repo, rev = source["repository"], source["revision"]
        base = f"https://huggingface.co/{repo}/resolve/"
        if (relative.is_absolute() or ".." in relative.parts or not re.fullmatch("[0-9a-f]{40}", rev)
                or entry["source_url"] != base + "main/" + relative.name):
            raise ValueError(f"Review the starter source for {mid} against the model library")
        yield mid, dict(source, model=mid, path=relative, size=entry["model_size_bytes"],
                        url=base + rev + "/" + relative.name, profile=entry["profiles"]["default"],
                        image=registry["runtime_image"])


def model_root(rig, directory):
    if directory:
        return directory.expanduser().resolve()
    if rig.CONFIG_PATH.is_file():
        roots = json.loads(rig.CONFIG_PATH.read_text()).get("model_search_roots") or []
        if roots:
            return Path(roots[0]).expanduser().resolve()
    return Path.home() / ".local/share/llm-orchestration/models"


def checksum(row, target, session):
    if row.get("sha256"):
        return row["sha256"]
    receipt = target.with_suffix(".sha256")
    if receipt.exists():
        fields = receipt.read_text().split()
        if len(fields) == 2 and fields[0] == row["revision"] and re.fullmatch("[0-9a-f]{64}", fields[1]):
            return fields[1]
    if session is None:
        raise ValueError(f"Run rig models pull {row['model']} to verify the existing file.")
    with session.head(row["url"], allow_redirects=False, timeout=30) as response:
        response.raise_for_status()
        digest = response.headers.get("X-Linked-ETag", "").strip('"')
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Publisher did not provide a SHA-256 for this pinned GGUF")
    return digest


def verify(path, row, digest):
    with path.open("rb") as handle:
        if path.stat().st_size != row["size"] or handle.read(4) != b"GGUF":
            raise ValueError(f"Wrong GGUF format or size at {path}")
        handle.seek(0)
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch at {path}")


def download(session, row, part, digest):
    size = row["size"]
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        raise ValueError(f"Oversized partial file at {part}")
    if shutil.disk_usage(part.parent).free < size - offset:
        raise ValueError(f"Need {size - offset:,} free bytes in {part.parent}")
    if offset < size:
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with session.get(row["url"], headers=headers, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            if response.status_code == 206:
                if response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
                    raise ValueError("Publisher returned an unexpected byte range")
            elif response.status_code == 200:
                offset = 0
            else:
                raise ValueError("Unexpected download response")
            with part.open("ab" if offset else "wb") as handle:
                for block in response.iter_content(4 * 1024 * 1024):
                    offset += len(block)
                    if offset > size:
                        raise ValueError("Download exceeds the expected GGUF size")
                    handle.write(block)
                    print(f"\r{row['model']}  {offset / size:.1%}", end="", file=sys.stderr, flush=True)
            print(file=sys.stderr)
    if part.stat().st_size < size:
        raise ValueError("Incomplete download. Repeat pull to resume.")
    try:
        verify(part, row, digest)
    except ValueError:
        part.unlink()
        raise


def pull(row, target):
    import requests

    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock", timeout=1), requests.Session() as session:
        session.trust_env = False
        digest = checksum(row, target, session)
        if target.exists():
            verify(target, row, digest)
        else:
            part = target.with_suffix(".gguf.part")
            download(session, row, part, digest)
            # Publish only verified bytes and never overwrite a file installed elsewhere.
            os.link(part, target)
            part.unlink()
        if not row.get("sha256"):
            receipt = target.with_suffix(".sha256")
            temp = receipt.with_suffix(".sha256.tmp")
            temp.write_text(f"{row['revision']} {digest}\n")
            temp.replace(receipt)
    return digest


def gpu_ids(text):
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", text):
        raise argparse.ArgumentTypeError("use a GPU index or a comma-separated list, e.g. 0,1")
    ids = list(map(int, text.split(",")))
    if len(ids) != len(set(ids)):
        raise argparse.ArgumentTypeError("GPU indices must be distinct")
    return ids


def ask(port, model, prompt):
    import requests

    with requests.Session() as session:
        session.trust_env = False
        response = session.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                                json={"model": model, "messages": [{"role": "user", "content": prompt}],
                                      "max_tokens": 256, "temperature": 0},
                                timeout=(5, 180), allow_redirects=False)
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Runtime returned no answer")
        return answer.strip()


def run_once(rig, row, target, digest, args):
    api = lifecycle_api.API(rig)
    owner = "starter-" + uuid.uuid4().hex
    profile = row["profile"]
    spec = dict(model=row["model"], gguf_path=str(target), ctx_size=2048, parallel=1,
                batch_size=profile["runtime"]["batch_size"], extra_args=profile.get("extra_args", []),
                image=args.image or row["image"], sha256=digest)
    pid = "starter-" + hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]

    def call(operation, **fields):
        result = api.request(dict(schema=lifecycle_api.SCHEMA, operation=operation,
                                  controller=owner, request_id=uuid.uuid4().hex, **fields))
        if not result["ok"]:
            raise RuntimeError(f"{operation} failed. {result.get('message', result.get('kind'))}")
        return result

    if rig.open_plan().report().get("controller"):
        raise ValueError("A controller already owns this rig. Check rig controller show before standalone testing.")
    if pid in rig.read_state().get("profiles", {}):
        raise ValueError(f"{pid} is already loaded. Check rig status.")
    registered = call("profile.register", profile_id=pid, spec=spec)["profile"]
    if Path(registered["gguf_path"]).resolve() != target.resolve():
        raise ValueError("The rig resolved a different GGUF. Select its model directory explicitly.")
    finished = threading.Event()
    errors = []

    def heartbeat():
        while not finished.wait(30):
            try:
                call("controller.heartbeat")
            except RuntimeError as exc:
                errors.append(exc)
                return

    worker = threading.Thread(target=heartbeat, daemon=True)
    call("controller.claim")
    try:
        worker.start()
        print(f"Loading {row['model']} on GPU {args.gpus} as {pid}", file=sys.stderr)
        result = call("load", profile_id=pid, gpu_ids=args.gpus)
        if errors:
            raise errors[0]
        lease = result["lease"]
        live = rig.read_state()["profiles"][pid]
        if live["lease"] != lease["lease_id"] or live["state"] != "ready":
            raise RuntimeError("Runtime did not become ready under the requested lease")
        answer = ask(live["port"], live.get("upstream_model") or row["model"], args.prompt)
        if errors:
            raise errors[0]
        print(answer)
        if args.prompt == DEFAULT_PROMPT and answer != "4":
            raise ValueError("Expected exactly 4 for the first inference check")
    finally:
        finished.set()
        if worker.ident is not None:
            worker.join()
        # A failed load can leave a partial service. Only stop our own leased profile.
        live = rig.read_state().get("profiles", {}).get(pid)
        if live and any(item["lease_id"] == live.get("lease") and item["owner"] == owner
                        for item in rig.open_hw_state().leases()):
            call("stop", profile_id=pid)
        if any(item["owner"] == owner for item in rig.open_hw_state().leases()):
            raise RuntimeError(f"Lease retained for {owner}. Inspect rig observe before recovery.")
        call("controller.release")


def command(rig, args):
    try:
        import requests
    except ImportError:
        print("Install the CLI dependencies with .venv/bin/python -m pip install -r requirements.txt", file=sys.stderr)
        return 1
    try:
        rows = dict(starters(rig))
        root = model_root(rig, args.directory)
        cli = "./rig" if Path("rig").is_file() else "rig"
        directory = f" --directory {shlex.quote(str(root))}" if args.directory else ""
        if args.action == "list":
            print(f"Model directory  {root}")
            print(f"{'MODEL':<28} {'DOWNLOAD':>10}  {'FILE':<8}  FIRST TEST")
            for mid, row in rows.items():
                state = "present" if (root / row["path"]).is_file() else "missing"
                print(f"{mid:<28} {row['size'] / 1e9:7.2f} GB  {state:<8}  {row['purpose']}")
            print("Download size excludes runtime memory. First test on an idle rig with GPU 0")
            print(f"  {cli} models pull minicpm5:2b{directory}")
            print(f"  {cli} models run minicpm5:2b --gpus 0{directory}")
            return 0
        if args.model not in rows:
            raise ValueError("Unknown starter. See rig models list.")
        row = rows[args.model]
        target = root / row["path"]
        if args.action == "pull":
            print(f"Checking {row['model']} ({row['size'] / 1e9:.2f} GB) at {target}")
            print(f"Verified SHA-256 {pull(row, target)}")
        else:
            if not target.is_file():
                raise ValueError(f"Missing {target}. Run {cli} models pull {args.model}{directory} first.")
            digest = checksum(row, target, None)
            verify(target, row, digest)
            run_once(rig, row, target, digest, args)
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Check rig status and rig lease list before retrying.", file=sys.stderr)
        return 130
    except requests.RequestException as exc:
        status = f"HTTP {exc.response.status_code}" if exc.response is not None else type(exc).__name__
        source = "Publisher download" if args.action == "pull" else "Local inference"
        print(f"{source} failed ({status}). Check connectivity and retry.", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        print(f"Model command failed. {exc}", file=sys.stderr)
    return 1


def add_commands(sub, rig):
    parser = sub.add_parser("models", help="list, download or test the five starter models",
                            description="Pull a model once, then run a local prompt on an idle rig.")
    actions = parser.add_subparsers(dest="action", required=True)
    for name, help_text in (("list", "show model IDs, sizes and local files"),
                            ("pull", "download or verify a pinned GGUF, resuming partial transfers"),
                            ("run", "load, ask one question, then unload and release the GPUs")):
        cmd = actions.add_parser(name, help=help_text, description=help_text)
        cmd.add_argument("--directory", type=Path, help="model storage root (defaults to the first configured root)")
        if name != "list":
            cmd.add_argument("model", help="exact ID from rig models list")
        if name == "run":
            cmd.add_argument("--gpus", required=True, type=gpu_ids, help="physical GPU indices, e.g. 0 or 0,1")
            cmd.add_argument("--image", help="installed llama.cpp runtime image (defaults to the shipped library tag)")
            cmd.add_argument("--prompt", default=DEFAULT_PROMPT, help="custom question instead of the 2 + 2 check")
        cmd.set_defaults(fn=lambda args: command(rig, args))
