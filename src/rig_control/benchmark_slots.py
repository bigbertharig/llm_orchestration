"""Public local adapter for a dedicated Qwen4 benchmark lease on the Pi rig tunnel."""
from concurrent.futures import Future
from contextlib import contextmanager
from threading import Lock
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from urllib.request import Request, urlopen

BASE = 'http://127.0.0.1:11434'
MODEL = 'qwen4:35b-a3b'


def request(path, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(BASE + path, data, {'Content-Type': 'application/json'}),
                 timeout=timeout) as response:
        return json.load(response)


def ownership(owner, lease_id):
    with urlopen('http://127.0.0.1:8080/v1/manager/status?fresh=true', timeout=15) as response:
        status = json.load(response)
    if not owner or not lease_id or status.get('from_copy') or status['rig'].get('down_since'):
        raise RuntimeError('live lease identity required')
    for row in status['leases']:
        meta = row.get('metadata', {})
        if (row['lease_id'] == lease_id and row['lane'] == 'benchmarks'
                and row['ports'] == [11434] and meta.get('requested_by') == owner
                and meta.get('model') == MODEL and status['rig']['reachable']
                and datetime.fromisoformat(row['expires_at']) > datetime.now(timezone.utc)):
            return row['generation']
    raise RuntimeError('dedicated benchmark lease missing or expired')


def session_for(owner, lease):
    from rig_control.native_slots import NativeSlots
    # A fresh rig scan serializes at the controller. Share only an in-flight
    # observation among simultaneous calls. Never reuse a completed scan.
    lock = Lock()
    pending = None

    def observe():
        nonlocal pending
        with lock:
            leader = pending is None or pending.done()
            if leader:
                pending = Future()
            scan = pending
        if leader:
            try:
                scan.set_result(ownership(owner, lease))
            except BaseException as exc:
                scan.set_exception(exc)
        return scan.result()

    generation = observe()
    model = request('/v1/models')['data'][0]['id']
    if Path(model).name != 'Qwen4-35B-A3B-Q4_K_M.gguf':
        raise RuntimeError('unexpected model')
    session = NativeSlots(model, request, observe)
    if session.generation != generation or session.capacity != dict.fromkeys(range(4), 16384):
        raise RuntimeError('expected dedicated Qwen4 4x16K recipe')
    return session


@contextmanager
def exclusive():
    with (Path.home() / '.harness-qwen4.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
