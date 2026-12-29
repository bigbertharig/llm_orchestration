import asyncio
import sqlite3
from types import SimpleNamespace
import pytest
from rig_control.manager.schedule import Schedule, starts
from rig_control.manager.errors import ManagerError
from test_fifo import status, NOW


def ticket(char, scope="campaign"):
    return dict(key=char * 64, scope=scope, job="demo", gateway=char, purpose="chat")


def start(t):
    return dict(key=t["key"], operation="chat.prepare", arguments={"profile": "demo"})


def test_campaign_restart_and_handoff(tmp_path):
    def db():
        return sqlite3.connect(tmp_path / "q.db")

    clock = [NOW]
    q = Schedule(db, lambda: clock[0])
    a, b = ticket("a"), ticket("b", "job")
    q.change("submit", a)
    q.change("submit", b)
    q = Schedule(db, lambda: clock[0])
    assert a["key"] not in str(q.rows())
    with pytest.raises(ManagerError):
        q.change("release", {"key": "c"*64})
    with pytest.raises(ManagerError):
        q.change("submit", a)
    state = status()
    calls = []

    async def report(fresh):
        assert fresh
        return state

    async def dispatch(op, args):
        calls.append(op)
        assert op == "chat.prepare"
        with pytest.raises(ManagerError):
            q.change("release", {"key": a["key"]})
        return "ok"

    def run(t):
        return asyncio.run(q.run("workload.start", start(t), SimpleNamespace(status=report), dispatch))

    with pytest.raises(ManagerError):
        run(b)
    with pytest.raises(ManagerError):
        q.head(None)
    state["guard"]["loads_admitted"] = False
    with pytest.raises(ManagerError, match="safety_hold"):
        run(a)
    assert not calls
    state["guard"]["loads_admitted"] = True
    assert run(a) == "ok"
    with pytest.raises(ManagerError):
        run(b)
    assert run(a) == "ok"
    q.change("release", {"key": a["key"]})
    assert run(b) == "ok"
    assert q.rows() == []
    with pytest.raises(ManagerError):
        run(b)
    assert len(calls) == 3
    q.change("submit", a)
    clock[0] += 3500
    q.change("renew", {"key": a["key"]})
    clock[0] += 200
    assert q.rows()
    clock[0] += 3600
    assert q.rows() == []


def test_concurrent_failure_and_cleanup(tmp_path):
    q = Schedule(lambda: sqlite3.connect(tmp_path / "q.db"), lambda: NOW)
    a = ticket("a", "job")
    q.change("submit", a)

    async def report(fresh):
        return status()

    async def run():
        manager = SimpleNamespace(status=report)
        async def dispatch(op, args):
            if op == "chat.release":
                return "released"
            with pytest.raises(ManagerError, match="progress"):
                await q.run("workload.start", start(a), manager, dispatch)
            assert await q.run("chat.release", {}, manager, dispatch) == "released"
            raise ManagerError(409, "no fit")
        with pytest.raises(ManagerError, match="no fit"):
            await q.run("workload.start", start(a), manager, dispatch)
        assert q.rows() and q.busy is None
    asyncio.run(run())


@pytest.mark.parametrize("path", ["models/load", "leases", "claims", "profiles/a/load", "runs",
                                  "runs/a/recover", "agent-routes/resolve", "claims/x/extend"])
def test_guarded_routes(path):
    assert starts("manager.http", dict(method="POST", path="/v1/manager/" + path))
    assert not starts("manager.http", dict(method="GET", path="/v1/manager/" + path))
