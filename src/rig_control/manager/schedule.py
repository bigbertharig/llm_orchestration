"""Single-controller FIFO for Gateway starts. Physical leases remain rig-owned."""
import hashlib
import sqlite3
import re
import time
from contextlib import closing

from .errors import ManagerError
from .fifo import hold


def starts(op, args):
    if op == "route.prepare":
        return args.get("ready_only") is not True
    if op == "manager.http":
        if args.get("method") != "POST":
            return False
        path = args.get("path", "")
        return bool(re.fullmatch(
            r"/v1/manager/(?:leases|claims|claims/[^/]+/extend|models/load|profiles/[^/]+/load|"
            r"runs|runs/[^/]+/recover|agent-routes/resolve|local-agent-model/swap)", path))
    return op in {"chat.prepare", "chat.switch", "manager.load_model", "manager.recover_run"}


def digest(key):
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
        raise ManagerError(400, "Supply a private random 32-byte workload key in lowercase hex")
    return hashlib.sha256(key.encode()).hexdigest()


class Schedule:
    def __init__(self, db, now=time.time):
        self.db, self.now = db, now
        self.busy = None
        with closing(db()) as con, con:
            con.execute("""CREATE TABLE IF NOT EXISTS workload_queue(
                ticket INTEGER PRIMARY KEY AUTOINCREMENT, gateway TEXT, job TEXT,
                scope TEXT, purpose TEXT, expires REAL, fingerprint TEXT UNIQUE,
                UNIQUE(gateway, job))""")

    def rows(self):
        with closing(self.db()) as con:
            con.row_factory = sqlite3.Row
            return [dict(row) for row in con.execute(
                "SELECT ticket,gateway,job,scope,purpose,expires FROM workload_queue "
                "WHERE expires>? ORDER BY ticket", (self.now(),))]

    def change(self, action, args):
        key = digest(args.get("key"))
        with closing(self.db()) as con, con:
            con.execute("BEGIN IMMEDIATE")
            now = self.now()
            con.execute("DELETE FROM workload_queue WHERE expires<=?", (now,))
            if action == "submit":
                if (set(args) != {"key", "gateway", "job", "scope", "purpose"}
                        or args["scope"] not in ("job", "campaign")
                        or args["purpose"] not in ("chat", "worker", "benchmark")
                        or any(not isinstance(args[k], str) or not re.fullmatch(
                            r"[A-Za-z0-9_.:-]{1,96}", args[k]) for k in ("gateway", "job"))):
                    raise ManagerError(400, "Invalid workload labels, scope or purpose")
                if con.execute("SELECT count(*) FROM workload_queue").fetchone()[0] >= 64:
                    raise ManagerError(429, "Workload queue full")
                try:
                    ticket = con.execute(
                        "INSERT INTO workload_queue(gateway,job,scope,purpose,expires,fingerprint)"
                        " VALUES(?,?,?,?,?,?)", (args["gateway"], args["job"], args["scope"],
                        args["purpose"], now + 3600, key)).lastrowid
                except sqlite3.IntegrityError:
                    raise ManagerError(409, "Duplicate workload or key") from None
                return dict(ticket=ticket, expires=now + 3600)
            if action not in ("release", "renew") or set(args) != {"key"}:
                raise ManagerError(400, "Invalid workload operation")
            row = con.execute("SELECT ticket FROM workload_queue WHERE fingerprint=?", (key,)).fetchone()
            if not row:
                raise ManagerError(404, "No matching live workload")
            if action == "release":
                if row[0] == self.busy:
                    raise ManagerError(409, "Start still in progress")
                con.execute("DELETE FROM workload_queue WHERE ticket=?", row)
                return dict(released=row[0])
            con.execute("UPDATE workload_queue SET expires=? WHERE ticket=?", (now + 3600, *row))
            return dict(ticket=row[0], expires=now + 3600)

    def head(self, key):
        with closing(self.db()) as con:
            row = con.execute("SELECT ticket,fingerprint,scope,purpose FROM workload_queue "
                              "WHERE expires>? ORDER BY ticket LIMIT 1", (self.now(),)).fetchone()
        if not row:
            if key is not None:
                raise ManagerError(409, "Ticket expired or released", kind="workload_expired")
            return None
        if key is None or row[1] != digest(key):
            raise ManagerError(409, "Earlier workload has priority", kind="workload_wait", head=row[0])
        return row

    async def run(self, op, args, manager, dispatch):
        if op == "workload.status":
            return dict(queue=self.rows(), starting=self.busy)
        if op in ("workload.submit", "workload.release", "workload.renew"):
            return self.change(op.split(".")[1], args)
        key = None
        if op == "workload.start":
            key = args["key"]
            digest(key)
            op, args = args["operation"], args["arguments"]
            if not isinstance(args, dict) or not starts(op, args):
                raise ManagerError(400, "Expected a workload start")
        elif not starts(op, args):
            return await dispatch(op, args)
        row = self.head(key)
        if self.busy is not None:
            raise ManagerError(409, "Another start is in progress", kind="workload_wait")
        # One service event loop. No await between head check and taking the slot.
        self.busy = row[0] if row else 0
        try:
            if row:
                options = args.get("body") or args.get("kwargs") or {}
                if options.get("force") or args.get("reset_loaded"):
                    raise ManagerError(409, "Scheduled work cannot force a takeover")
                reason = hold(await manager.status(fresh=True), row[3], self.now())
                if reason:
                    raise ManagerError(409, reason, kind="workload_hold")
                if self.head(key) != row:
                    raise ManagerError(409, "Workload changed during admission")
            result = await dispatch(op, args)
            if row and row[2] == "job":
                with closing(self.db()) as con, con:
                    con.execute("DELETE FROM workload_queue WHERE ticket=?", (row[0],))
            return result
        finally:
            self.busy = None

