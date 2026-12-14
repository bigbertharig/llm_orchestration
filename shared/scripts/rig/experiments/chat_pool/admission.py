"""Single-machine accounting experiment. No device access or native attach calls."""
import json
import sqlite3
from contextlib import closing, contextmanager


class Refused(Exception):
    pass


def check(condition, reason):
    if not condition:
        raise Refused(reason)


def amount(value):
    check(type(value) is int and value >= 0, "invalid amount")
    return value


@contextmanager
def locked(path):
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS reservations(
            request TEXT PRIMARY KEY, owner TEXT NOT NULL,
            plan TEXT NOT NULL, state TEXT NOT NULL)""")
        yield db


def reserve(path, owner, request, tokens, profile, observe):
    """Return True only to the caller responsible for initiating attach.

    profile is a trusted fixed placement and peak cost at max_tokens.
    observe runs under lock and returns per-domain budget, margin, free,
    exclusive flag and proven request bytes already reflected in free.
    """
    check(all(type(x) is str and x.strip() for x in (owner, request)), "identity")
    check(0 < amount(tokens) <= amount(profile["max_tokens"]), "context")
    costs = profile["cost"]
    check(costs and all(type(k) is str and k.strip() and amount(v) > 0
                        for k, v in costs.items()), "empty cost or device")
    plan = json.dumps([tokens, profile], sort_keys=True, allow_nan=False)
    with locked(path) as db:
        prior = db.execute("SELECT owner,plan,state FROM reservations WHERE request=?",
                           (request,)).fetchone()
        if prior:
            check(prior[:2] == (owner, plan) and prior[2] != "released", "request conflict")
            return False
        active = {key: json.loads(saved)[1]["cost"] for key, saved in db.execute(
            "SELECT request,plan FROM reservations WHERE state != 'released'")}
        snapshot = observe()
        for device, need in costs.items():
            check(device in snapshot, "device unavailable")
            budget, margin, free, exclusive, reflected = snapshot[device]
            check(exclusive is False, "exclusive lease")
            held = sum(row.get(device, 0) for row in active.values())
            unseen = held
            for key, value in reflected.items():
                check(key in active and amount(value) <= active[key].get(device, 0),
                      "inconsistent observation")
                unseen -= value
            available = min(amount(budget) - held, amount(free) - unseen)
            check(need + amount(margin) <= available, "capacity: " + device)
        db.execute("INSERT INTO reservations VALUES (?,?,?,'pending')", (request, owner, plan))
        return True


def reconcile(path, owner, request, outcome, *, verified=False, profile=None):
    """Trusted controller records native evidence for this owner and request."""
    with locked(path) as db:
        check(type(owner) is str and type(request) is str, "identity")
        row = db.execute("SELECT state,plan FROM reservations WHERE owner=? AND request=?",
                         (owner, request)).fetchone()
        check(row and row[0] != "released", "unknown or closed reservation")
        if outcome == "attached":
            check(verified is True and json.loads(row[1])[1] == profile, "placement")
        elif outcome == "released":
            check(verified is True, "detach or terminal absence required")
        else:
            check(outcome == "uncertain", "unknown outcome")
        db.execute("UPDATE reservations SET state=? WHERE owner=? AND request=?",
                   (outcome, owner, request))
