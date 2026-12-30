"""Replay a Gateway rig report through two real client instances and a local controller.
Only the initial HTTPS GET reaches the live installation. Requires Gateway on PYTHONPATH.
"""

import argparse
import asyncio
import gc
import json
import os
import secrets
import tempfile
from urllib.request import urlopen
import httpx
from llm_gateway.orchestration_client import OrchestrationClient, ManagerError
from rig_control.service import create_app
from rig_control.manager.fifo import PREFIX


async def run(url):
    if not url.startswith("https://") or not url.endswith("/mobile/api/rig"):
        raise ValueError("Use the HTTPS Gateway rig report URL")
    with urlopen(url, timeout=12) as response:
        status = json.load(response)
    print(
        json.dumps(
            dict(
                observed_at=status["observed_at"],
                mode=status["mode"],
                summary=status["summary"],
                guard=status["guard"]["level"],
                leases=[l["run_id"] for l in status["leases"]],
            )
        )
    )
    os.environ["ORCHESTRATION_FIFO_PREVIEW"] = "1"
    secret = secrets.token_hex(32)
    with tempfile.TemporaryDirectory() as root:
        app = create_app(token=secret, state_root=root, node_id="replay", rig=object(), reconcile=False)

        async def observe(*, fresh):
            assert fresh
            return status

        app.state.manager.status = observe

        async def no_placement(*args):
            raise ManagerError(503, "Live rig placement is disabled in replay")

        app.state.manager.schedule_preview = no_placement

        def client():
            return OrchestrationClient(
                "http://replay", secret, node_id="replay", transport=httpx.ASGITransport(app=app)
            )

        a, b = client(), client()
        one = dict(gateway="laptop", job="freefall", model="qwen3.8:27b", ctx=16384, use="chat")
        two = dict(gateway="desktop", job="small-check", model="qwen3.8:27b", ctx=4096, use="chat")

        async def enter(c, body, key):
            return (await c.http("POST", PREFIX + "/submit", body, request_id=key))["body"]

        first = await enter(a, one, "laptop-1")
        second = await enter(b, two, "desktop-1")
        assert await enter(a, one, "laptop-1") == first
        assert first["ticket"] < second["ticket"]
        try:
            await enter(b, two, "laptop-1")
        except ManagerError as exc:
            assert exc.status == 409
        else:
            raise AssertionError("request ID collision")

        async def inspect(c):
            res = (await c.http("GET", PREFIX))["body"]
            assert res["authoritative"] is False
            print(json.dumps(res))
            return res["queue"]

        async def withdraw(c, row, key):
            await c.http(
                "POST", PREFIX + "/withdraw", {k: row[k] for k in ("ticket", "cancel_key")}, request_id=key
            )

        rows = await inspect(b)
        assert rows[1]["behind"] == first["ticket"]
        await withdraw(a, first, "laptop-end")
        rows = await inspect(a)
        assert len(rows) == 1 and rows[0]["ticket"] == second["ticket"]
        await withdraw(b, second, "desktop-end")
        assert await inspect(b) == []
        # Release cyclic SQLite handles before Windows removes the temporary database.
        gc.collect()
    print("PASS: two clients, FIFO, duplicate replay, collision refusal, withdrawal, empty queue")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    asyncio.run(run(parser.parse_args().url))
