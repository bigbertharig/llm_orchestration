"""Opt-in FIFO rehearsal. Stores intents only, never reservations or leases."""

from __future__ import annotations

import json
import re
import secrets
import time
from contextlib import closing
from fastapi import APIRouter, Request

from . import campaigns
from .errors import ManagerError
from .status import parse_time

PREFIX = "/v1/manager/workload-preview"
MAX_WAIT_S = 3600
MAX_PENDING = 64


class Queue:
    def __init__(self, db, now=time.time):
        self.db, self.now = db, now
        with closing(db()) as con, con:
            con.execute("""CREATE TABLE IF NOT EXISTS preview_fifo (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, gateway TEXT, job TEXT,
                intent TEXT, expires REAL, cancel_key TEXT, UNIQUE(gateway,job))""")

    def submit(self, data):
        fields = {"gateway", "job", "model", "use", "ctx"}
        if not isinstance(data, dict) or set(data) != fields:
            raise ManagerError(400, "Expected gateway, job, model, use and ctx only")
        for field in ("gateway", "job", "model"):
            if not isinstance(data[field], str) or not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,128}", data[field]):
                raise ManagerError(400, "Invalid " + field)
        if (
            data["use"] not in ("benchmark", "chat", "worker")
            or type(data["ctx"]) is not int
            or not 1 <= data["ctx"] <= 2**31 - 1
        ):
            raise ManagerError(400, "Invalid use or context")
        with closing(self.db()) as con, con:
            con.execute("BEGIN IMMEDIATE")
            now = self.now()
            con.execute("DELETE FROM preview_fifo WHERE expires <= ?", (now,))
            if con.execute(
                "SELECT 1 FROM preview_fifo WHERE gateway=? AND job=?", (data["gateway"], data["job"])
            ).fetchone():
                raise ManagerError(409, "Duplicate active job; reconcile the original request ID")
            if con.execute("SELECT count(*) FROM preview_fifo").fetchone()[0] >= MAX_PENDING:
                raise ManagerError(429, "Preview queue full")
            key = secrets.token_urlsafe(24)
            expires = now + MAX_WAIT_S
            seq = con.execute(
                "INSERT INTO preview_fifo(gateway,job,intent,expires,cancel_key) VALUES(?,?,?,?,?)",
                (data["gateway"], data["job"], json.dumps(data), expires, key),
            ).lastrowid
            return dict(ticket=seq, expires=expires, cancel_key=key, authoritative=False)

    def withdraw(self, data):
        if (
            not isinstance(data, dict)
            or set(data) != {"ticket", "cancel_key"}
            or type(data["ticket"]) is not int
            or not 0 < data["ticket"] < 2**63
            or not isinstance(data["cancel_key"], str)
        ):
            raise ManagerError(400, "Expected ticket and cancellation key")
        with closing(self.db()) as con, con:
            removed = con.execute(
                "DELETE FROM preview_fifo WHERE seq=? AND cancel_key=? AND expires>?",
                (data["ticket"], data["cancel_key"], self.now()),
            ).rowcount
            if not removed:
                raise ManagerError(404, "No matching active preview")
        return {"withdrawn": data["ticket"], "authoritative": False}

    def rows(self):
        with closing(self.db()) as con:
            return [
                dict(ticket=n, expires=end, **json.loads(raw))
                for n, end, raw in con.execute(
                    "SELECT seq,expires,intent FROM preview_fifo WHERE expires>? ORDER BY seq", (self.now(),)
                )
            ]


def hold(status, use, now):
    stamp = parse_time(status.get("observed_at"))
    if (
        status.get("from_copy")
        or not stamp
        or not -5 <= now - stamp.timestamp() <= 30
        or (status.get("rig") or {}).get("reachable") is not True
        or status.get("state_error")
        or (status.get("gpu_scan") or {}).get("ok") is not True
    ):
        return "observation_unavailable"
    if (status.get("guard") or {}).get("loads_admitted") is not True:
        return "safety_hold"
    controller = status.get("controller") or {}
    if controller.get("in_control") is not True or (controller.get("active") or {}).get("stale") is not False:
        return "controller_hold"
    if not status.get("plan") or status["plan"].get("hold"):
        return "plan_hold"
    if status.get("mode") not in ("idle", "bench" if use == "benchmark" else "remote"):
        return "mode_conflict"
    return None


async def preview(queue, manager):
    rows = queue.rows()
    result = dict(
        schema="gateway-workload-preview/1",
        authoritative=False,
        admission_required_at_execution=True,
        queue=rows,
    )
    if not rows:
        return result
    head = rows[0]
    for row in rows[1:]:
        row.update(state="waiting", behind=head["ticket"])
    status = await manager.status(fresh=True)
    result.update(
        mode=status.get("mode"),
        observed_at=status.get("observed_at"),
        guard_level=(status.get("guard") or {}).get("level"),
    )
    reason = hold(status, head["use"], queue.now())
    if not reason:
        block = dict(id="head", model=head["model"], use=head["use"], ctx=head["ctx"])
        campaign, workloads = campaigns.compile_campaign(
            dict(name=head["job"], planning_mode="live", blocks=[block])
        )
        offer = await manager.schedule_preview(workloads, campaign["candidate_limit"])
        constraints = offer.get("constraints") or {}
        stamp = parse_time(offer.get("observed_at"))
        if not stamp or not -5 <= queue.now() - stamp.timestamp() <= 30 or not offer.get("revision"):
            reason = "observation_unavailable"
        elif constraints.get("loads_admitted") is not True:
            reason = "safety_hold"
        elif constraints.get("rig_mode") != status["mode"]:
            reason = "state_changed"
        else:
            forecast = campaigns.simulate(campaign, offer)
            if not forecast["feasible"]:
                reason = "no_live_placement"
            else:
                devices = forecast["timeline"][0]["gpus"]
                free = {g["gpu"] for g in status["gpus"] if g["verdict"] == "free"}
                if not set(devices) <= free.intersection(offer["resources"]["free_gpu_ids"]):
                    reason = "state_changed"
                else:
                    head.update(state="would_offer", gpus=devices, revision=offer["revision"])
    if reason:
        head.update(state="held", reason=reason)
    if [r["ticket"] for r in queue.rows()] != [r["ticket"] for r in rows]:
        raise ManagerError(409, "Queue changed during preview; refresh")
    return result


def router(manager, db):
    api = APIRouter(prefix=PREFIX)
    queue = Queue(db)

    @api.post("/submit")
    async def submit(request: Request):
        return queue.submit(await request.json())

    @api.post("/withdraw")
    async def withdraw(request: Request):
        return queue.withdraw(await request.json())

    @api.get("")
    async def inspect():
        return await preview(queue, manager)

    return api
