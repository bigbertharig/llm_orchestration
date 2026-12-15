"""Exercise the checkout CLI and standalone lifecycle without network or GPUs."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import requests

sys.path.insert(0, str(Path(__file__).parents[1]))
import starter_models as starters
import rig
from test_lifecycle_api import FakeRig

DATA = b"GGUFfixture"
SHA = hashlib.sha256(DATA).hexdigest()


def test_shipped_models_and_cli(tmp_path):
    rows = dict(starters.starters(rig))
    assert list(rows) == ["minicpm5:2b", "ministral-3:8b", "phi-4:14b",
                          "qwen4:35b-a3b", "nemotron-3.5-bolt:74b-a9b"]
    assert all(row["revision"] in row["url"] and row["size"] > 0 for row in rows.values())
    cli = [sys.executable, rig.__file__, "models"]
    listing = subprocess.run(cli + ["list", "--directory", str(tmp_path)], check=True,
                             capture_output=True, text=True)
    assert listing.stdout.count("missing") == 5
    missing = subprocess.run(cli + ["run", "minicpm5:2b", "--gpus", "0", "--directory", str(tmp_path)],
                             capture_output=True, text=True)
    assert missing.returncode == 1 and "pull minicpm5:2b" in missing.stderr
    assert not list(tmp_path.iterdir())


class Reply:
    def __init__(self, data, status=200, **headers):
        self.data, self.status_code, self.headers = data, status, headers

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        yield self.data


def test_verified_pull_resumes_and_rechecks_offline(tmp_path, monkeypatch):
    row = dict(url="fixture", size=len(DATA), model="fixture", revision="a" * 40)
    path = tmp_path / "model.gguf"
    path.with_suffix(".gguf.part").write_bytes(DATA[:4])

    def get(self, url, headers, **kwargs):
        assert headers == {"Range": "bytes=4-"}
        return Reply(DATA[4:], 206, **{"Content-Range": "bytes 4-10/11"})

    monkeypatch.setattr(requests.Session, "head",
                        lambda *a, **kw: Reply(b"", 302, **{"X-Linked-ETag": f'"{SHA}"'}))
    monkeypatch.setattr(requests.Session, "get", get)
    assert starters.pull(row, path) == SHA
    assert path.read_bytes() == DATA and starters.checksum(row, path, None) == SHA
    path.write_bytes(b"GGUFchanged")
    with pytest.raises(ValueError, match="mismatch"):
        starters.pull(row, path)
    assert path.read_bytes() == b"GGUFchanged"


def test_corrupt_download_never_published(tmp_path, monkeypatch):
    row = dict(url="fixture", size=len(DATA), model="fixture", sha256="0" * 64)
    monkeypatch.setattr(requests.Session, "get", lambda *a, **kw: Reply(DATA))
    path = tmp_path / "model.gguf"
    with pytest.raises(ValueError, match="mismatch"):
        starters.pull(row, path)
    assert not path.exists() and not path.with_suffix(".gguf.part").exists()


@pytest.mark.parametrize("ids", ["0,0", "-1", "0,", "a"])
def test_invalid_gpu_selection(ids):
    with pytest.raises(argparse.ArgumentTypeError):
        starters.gpu_ids(ids)


@pytest.mark.parametrize("outcome", ["4", "wrong", "load_failure", "busy", "interrupt"])
def test_one_prompt_lifecycle(tmp_path, monkeypatch, outcome):
    fake = FakeRig(tmp_path / "hw")
    monkeypatch.setenv("RIG_LOCAL_STATE", str(tmp_path / "api"))
    target = tmp_path / "mini.gguf"
    target.write_bytes(DATA)
    row = dict(starters.starters(rig))["minicpm5:2b"]
    args = SimpleNamespace(gpus=[0], image=None, prompt=starters.DEFAULT_PROMPT)
    if outcome == "busy":
        fake.open_plan().claim("existing", "other")
        with pytest.raises(ValueError, match="already owns"):
            starters.run_once(fake, row, target, SHA, args)
        assert fake.open_plan().report()["controller"]["id"] == "existing"
        return
    fake.fail = outcome == "load_failure"
    launch = fake.cmd_start_remote

    def start(request):
        result = launch(request)
        if not result:
            fake.loaded[request.profiles[0]]["port"] = request.port
        return result

    def ask(port, model, prompt):
        assert port == 11434 and model == row["model"] and prompt == args.prompt
        if outcome == "interrupt":
            raise KeyboardInterrupt
        return outcome

    monkeypatch.setattr(fake, "cmd_start_remote", start)
    monkeypatch.setattr(starters, "ask", ask)
    if outcome == "4":
        starters.run_once(fake, row, target, SHA, args)
    else:
        with pytest.raises({"wrong": ValueError, "load_failure": RuntimeError,
                            "interrupt": KeyboardInterrupt}[outcome]):
            starters.run_once(fake, row, target, SHA, args)
    assert not fake.loaded and not fake.hardware.leases()
    assert fake.open_plan().report()["controller"] is None
