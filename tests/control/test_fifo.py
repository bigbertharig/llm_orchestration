"""No-GPU FIFO tests. The production lock and rig connection are never started."""

import asyncio
import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from rig_control.manager import fifo
from rig_control.manager.errors import ManagerError

NOW = 1800000000
STAMP = datetime.fromtimestamp(NOW, timezone.utc).isoformat()


def intent(gateway="laptop", job="freefall"):
    return dict(gateway=gateway, job=job, model="qwen3.8:27b", ctx=16384, use="chat")


@pytest.fixture
def queue(tmp_path):
    return fifo.Queue(lambda: sqlite3.connect(tmp_path / "queue.db"), lambda: NOW)


def status():
    return dict(
        observed_at=STAMP,
        mode="remote",
        guard={"loads_admitted": True, "level": "ok"},
        controller={"in_control": True, "active": {"stale": False}},
        gpu_scan={"ok": True},
        rig={"reachable": True},
        plan={"hold": None},
        gpus=[{"gpu": 0, "verdict": "free"}],
    )


def manager(state, after=None):
    async def observe(*, fresh):
        assert fresh
        return state

    async def offer(workloads, limit):
        assert len(workloads) == 1
        if after:
            after()
        return dict(
            schema="rig-scheduling-preview/1",
            observed_at=STAMP,
            revision="r1",
            resources=dict(cards=[dict(index=0, total_mb=24576)], free_gpu_ids=[0]),
            constraints=dict(loads_admitted=True, rig_mode="remote"),
            workloads=[
                dict(
                    id="head",
                    alternatives=[dict(gpus=[0], currently_available=True, estimated_load_seconds=1)],
                )
            ],
        )

    return SimpleNamespace(status=observe, schedule_preview=offer)


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"guard": {"loads_admitted": False, "level": "critical"}}, "safety_hold"),
        ({"guard": None}, "safety_hold"),
        ({"mode": "bench"}, "mode_conflict"),
        ({"plan": {"hold": "reboot"}}, "plan_hold"),
        ({"from_copy": True}, "observation_unavailable"),
        ({"observed_at": "2020-01-01T00:00:00Z"}, "observation_unavailable"),
        ({"gpu_scan": {"ok": False}}, "observation_unavailable"),
        ({"controller": {"in_control": False}}, "controller_hold"),
        ({"gpus": [{"gpu": 0, "verdict": "claimed"}]}, "state_changed"),
    ],
)
def test_hold_never_skips_head(queue, changes, reason):
    first = queue.submit(intent())
    queue.submit(dict(intent("desktop", "tiny"), ctx=1024))
    result = asyncio.run(fifo.preview(queue, manager({**status(), **changes})))
    assert result["queue"][0]["reason"] == reason
    assert result["queue"][1]["behind"] == first["ticket"]
    assert not result["authoritative"] and "cancel_key" not in str(result)


def test_reopen_cancel_expiry(queue):
    a, b = queue.submit(intent()), queue.submit(intent("pi", "tiny"))
    reopened = fifo.Queue(queue.db, queue.now)
    assert [r["ticket"] for r in reopened.rows()] == [a["ticket"], b["ticket"]]
    with pytest.raises(ManagerError):
        reopened.withdraw(dict(ticket=a["ticket"], cancel_key=b["cancel_key"]))
    reopened.withdraw(dict(ticket=a["ticket"], cancel_key=a["cancel_key"]))
    (row,) = asyncio.run(fifo.preview(reopened, manager(status())))["queue"]
    assert row["ticket"] == b["ticket"] and row["state"] == "would_offer"
    reopened.now = lambda: NOW + fifo.MAX_WAIT_S
    assert not reopened.rows()


def test_reject_preferences_and_duplicates(queue):
    for extra in (dict(priority=99), dict(force=True), dict(gpus=[0]), dict(ctx=True)):
        with pytest.raises(ManagerError):
            queue.submit({**intent(), **extra})
    queue.submit(intent())
    with pytest.raises(ManagerError) as exc:
        queue.submit(intent())
    assert exc.value.status == 409


def test_withdraw_during_preview(queue):
    a = queue.submit(intent())

    def withdraw():
        queue.withdraw(dict(ticket=a["ticket"], cancel_key=a["cancel_key"]))

    with pytest.raises(ManagerError) as exc:
        asyncio.run(fifo.preview(queue, manager(status(), withdraw)))
    assert exc.value.status == 409


def test_concurrent_jobs_have_one_durable_order(queue):
    from concurrent.futures import ThreadPoolExecutor

    def submit(i):
        return queue.submit(intent("pi" if i % 2 else "desktop", f"run-{i}"))["ticket"]

    with ThreadPoolExecutor(4) as pool:
        tickets = list(pool.map(submit, range(16)))
    assert len(set(tickets)) == 16
    assert [row["ticket"] for row in queue.rows()] == sorted(tickets)


def test_safety_changed_during_fit(queue):
    queue.submit(intent())
    m = manager(status())
    ordinary = m.schedule_preview

    async def hot(*args):
        result = await ordinary(*args)
        result["constraints"]["loads_admitted"] = False
        return result

    m.schedule_preview = hot
    result = asyncio.run(fifo.preview(queue, m))
    assert result["queue"][0]["reason"] == "safety_hold"


@pytest.mark.parametrize("enabled", [False, True])
def test_control_envelope_and_restart(tmp_path, monkeypatch, enabled):
    import httpx
    import gc
    from rig_control.service import create_app

    monkeypatch.setitem(globals(), "STAMP", datetime.now(timezone.utc).isoformat())
    monkeypatch.setenv("ORCHESTRATION_FIFO_PREVIEW", "1" if enabled else "0")
    monkeypatch.delenv("ORCHESTRATION_FLEET_GATEWAY", raising=False)

    async def exercise():
        def connect():
            app = create_app(token="test", state_root=tmp_path, node_id="test", rig=object(), reconcile=False)
            fake = manager(status())
            app.state.manager.status = fake.status
            app.state.manager.schedule_preview = fake.schedule_preview
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                headers={"Authorization": "Bearer test"},
            )

        def envelope(rid, body=None):
            return dict(
                schema="orchestration-control/1",
                request_id=rid,
                operation="manager.http",
                arguments=dict(
                    method="POST" if body else "GET",
                    path=fifo.PREFIX + ("/submit" if body else ""),
                    body=body,
                ),
            )

        async with connect() as c:
            req = envelope("desktop-1", intent("desktop", "large"))
            assert (
                await c.post("/v1/control", json=req, headers={"Authorization": "Bearer wrong"})
            ).status_code == 401
            first = (await c.post("/v1/control", json=req)).json()
            if not enabled:
                assert first["error"]["status"] == 404
                return
            assert first["result"]["body"]["ticket"] == 1
            assert (await c.post("/v1/control", json=envelope("laptop-1", intent()))).json()["ok"]
        async with connect() as c:
            assert (await c.post("/v1/control", json=req)).json() == first
            collision = (await c.post("/v1/control", json=envelope("desktop-1", intent()))).json()
            assert collision["error"]["kind"] == "id_collision"
            rows = (await c.post("/v1/control", json=envelope("view"))).json()["result"]["body"]["queue"]
            assert [(r["gateway"], r["state"]) for r in rows] == [
                ("desktop", "would_offer"),
                ("laptop", "waiting"),
            ]

    asyncio.run(exercise())
    gc.collect()
