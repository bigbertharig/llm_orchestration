import asyncio
import sqlite3
import pytest
from rig_control.chat_runtime import ChatRuntime
from rig_control.manager import models
from rig_control.manager.errors import ManagerError

class Rig:
    def __init__(self):
        self.instance = 'one'
        self.model = 'qwen3.6:35b-a3b-xl'
        self.chats = []
        self.calls = []
    async def status(self):
        if not self.chats:
            return {'shared_kv_service': None}
        return {'shared_kv_service': {'status': 'ready', 'model': self.model,
                'reservations': {r['chat_id']: r['reservation'] for r in self.chats if 'reservation' in r},
                'instance_id': self.instance, 'chats': self.chats}}
    async def shared_kv(self, action, **args):
        self.calls.append((action, args))
        if action == 'start':
            self.model = args['model']
            self.chats = [{'chat_id': 'main', 'gpu': 0, 'context_cap': 8192, 'used_tokens': 0,
                           'reservation': {'service_instance_id': self.instance,
                                           'reservation_id': 'parent', 'context_capacity': 8192,
                                           'placement': {'gpus': [0]}}}]
        elif action == 'attach':
            cap = args.get('context_tokens', 4096)
            self.chats.append({'chat_id': args['chat_id'], 'gpu': 1, 'context_cap': cap, 'used_tokens': 0,
                               'reservation': {'reservation_id': 'worker-1', 'service_instance_id': self.instance,
                                               'context_capacity': cap, 'reserved_mib': 128,
                                               'placement': {'gpus': [1]}}})
            return {**self.chats[-1], 'service_instance_id': self.instance}
        elif action == 'detach':
            worker = next(r for r in self.chats if r['chat_id'] == args['chat_id'])
            assert args['expected_reservation'] == worker['reservation']['reservation_id']
            self.chats = [r for r in self.chats if r['chat_id'] != args['chat_id']]
            return {'released_reservation': worker['reservation'], 'service_instance_id': self.instance}
        elif action == 'reset':
            row = next(r for r in self.chats if r['chat_id'] == args['chat_id'])
            assert row['used_tokens'] == args['expected_used_tokens']
            previous = row['used_tokens']
            row['used_tokens'] = 0
            return {'chat_id': args['chat_id'], 'used_tokens': 0,
                    'previous_used_tokens': previous, 'service_instance_id': self.instance}
        elif action == 'stop':
            self.chats = []

class Manager:
    def __init__(self):
        self.rig = Rig()
        self.controls = 0
    async def _require_control(self):
        self.controls += 1
    async def chat_availability(self):
        return {'ready_profiles': []}

    async def prepare_chat_profile(self, profile, spec, context_tokens=None):
        return {'profile': profile, 'context_length': context_tokens}

@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(models, 'catalog', lambda: {'models': {'qwen3.6:35b-a3b-xl': {'status': 'active'}}})
    manager = Manager()
    db = lambda: sqlite3.connect(tmp_path / 'state.sqlite3')
    return ChatRuntime(manager, lambda: {}, db), manager, db

def test_owner_assigns_main_once_and_persists_binding_across_restart(runtime):
    chat, manager, db = runtime
    async def run():
        first = await chat.prepare('shared-35b', 'conversation-a')
        second = await chat.prepare('shared-35b', 'conversation-b')
        assert first['chat_id'] == 'main' and second['gpu_ids'] == [1]
        restarted = ChatRuntime(manager, lambda: {}, db)
        assert (await restarted.prepare('shared-35b', 'conversation-b'))['chat_id'] == second['chat_id']
        assert [a for a, _ in manager.rig.calls] == ['start', 'attach']
        assert manager.controls == 2
    asyncio.run(run())

def test_stale_unload_and_main_park_are_owner_refusals(runtime):
    chat, manager, _ = runtime
    async def run():
        await chat.prepare('shared-35b', 'a')
        with pytest.raises(ManagerError, match='Parking requires'):
            await chat.release('a', park=True)
        with pytest.raises(ManagerError, match='pinned'):
            await chat.release('a', 'one', 'main')
        with pytest.raises(ManagerError, match='instance changed'):
            await chat.reset('shared-35b', ['shared-35b'], unload=True, expected_instance='old')
        assert manager.rig.chats
        result = await chat.reset('shared-35b', ['shared-35b'], unload=True, expected_instance='one')
        assert result['remaining'] == [] and manager.rig.chats == []
    asyncio.run(run())

def test_stale_offer_cannot_select_unapproved_runtime(runtime):
    chat, manager, _ = runtime
    with pytest.raises(ManagerError, match='Unknown local chat offer'):
        asyncio.run(chat.prepare('unreviewed', 'a'))
    with pytest.raises(ManagerError, match='Unknown local chat offer'):
        asyncio.run(chat.switch('unreviewed', 'a'))
    assert manager.rig.calls == []


def test_shared_context_refuses_job_admission_above_its_capacity(runtime):
    chat, manager, _ = runtime
    with pytest.raises(ManagerError, match='cannot satisfy'):
        asyncio.run(chat.prepare('shared-35b', 'a', context_tokens=16384))
    admitted = asyncio.run(chat.prepare('shared-35b', 'a', context_tokens=8192))
    assert admitted['context_length'] == 8192


def test_compact_resets_only_owned_context_without_releasing_placement(runtime):
    chat, manager, _ = runtime
    async def run():
        main = await chat.prepare('shared-35b', 'a')
        child = await chat.prepare('shared-35b', 'b')
        rows = {r['chat_id']: r for r in manager.rig.chats}
        rows['main']['used_tokens'] = 7000
        rows[child['chat_id']]['used_tokens'] = 3000
        with pytest.raises(ManagerError, match='placement changed'):
            await chat.compact('a', 'old', 'main', 7000)
        with pytest.raises(ManagerError, match='changed before compaction'):
            await chat.compact('a', 'one', 'main', 6999)
        cleared = await chat.compact('a', 'one', 'main', 7000)
        assert cleared['previous_used_tokens'] == 7000
        assert rows['main']['used_tokens'] == 0
        assert rows[child['chat_id']]['used_tokens'] == 3000
        assert (await chat.prepare('shared-35b', 'a'))['chat_id'] == main['chat_id']
        cleared_child = await chat.compact('b', 'one', child['chat_id'], 3000)
        assert cleared_child['used_tokens'] == 0
        assert len(manager.rig.chats) == 2
        assert [action for action, _ in manager.rig.calls].count('reset') == 2
    asyncio.run(run())


def test_explicit_context_is_reserved_before_binding(runtime):
    chat, manager, db = runtime
    async def run():
        await chat.prepare('shared-35b', 'main')
        attached = await chat.prepare('shared-35b', 'a', context_tokens=65536)
        assert attached['context_length'] == 65536
        assert manager.rig.calls[-1][1]['expected_instance'] == 'one'
        with pytest.raises(ManagerError, match='cannot satisfy'):
            await chat.prepare('shared-35b', 'a', context_tokens=131072)
        assert len(manager.rig.chats) == 2
        await chat.release('a', 'one', attached['chat_id'])
        assert manager.rig.calls[-1][1]['expected_reservation'] == 'worker-1'
        replacement = await chat.prepare('shared-35b', 'a', context_tokens=4096)
        assert replacement['chat_id'] != attached['chat_id']
        assert replacement['context_length'] == 16384
    asyncio.run(run())


def test_lost_attach_reply_is_recovered_once_across_restart(runtime):
    chat, manager, db = runtime
    async def run():
        await chat.prepare('shared-35b', 'main')
        actual = manager.rig.shared_kv
        async def interrupted(action, **kwargs):
            await actual(action, **kwargs)
            raise TimeoutError()
        manager.rig.shared_kv = interrupted
        with pytest.raises(TimeoutError):
            await chat.prepare('shared-35b', 'a', context_tokens=32768)
        manager.rig.shared_kv = actual
        restarted = ChatRuntime(manager, lambda: {}, db)
        attached = await restarted.prepare('shared-35b', 'a', context_tokens=32768)
        assert attached['chat_id'] == manager.rig.chats[-1]['chat_id']
        assert len(manager.rig.chats) == 2
        with db() as con:
            assert not con.execute('SELECT * FROM chat_intents').fetchall()
    asyncio.run(run())


def test_underallocated_worker_is_released_without_binding(runtime):
    chat, manager, db = runtime
    async def run():
        await chat.prepare('shared-35b', 'main')
        actual = manager.rig.shared_kv
        async def too_small(action, **kwargs):
            kwargs.pop('context_tokens', None)
            return await actual(action, **kwargs)
        manager.rig.shared_kv = too_small
        with pytest.raises(ManagerError, match='cannot satisfy'):
            await chat.prepare('shared-35b', 'a', context_tokens=65536)
        assert len(manager.rig.chats) == 1
        with db() as con:
            assert con.execute('SELECT owner FROM chat_bindings').fetchall() == [('main',)]
    asyncio.run(run())


def test_reused_chat_id_cannot_inherit_previous_reservation(runtime):
    chat, manager, db = runtime
    async def run():
        await chat.prepare('shared-35b', 'main')
        worker = await chat.prepare('shared-35b', 'a')
        manager.rig.chats[-1]['reservation']['reservation_id'] = 'replacement'
        restarted = ChatRuntime(manager, lambda: {}, db)
        with pytest.raises(ManagerError, match='reservation changed'):
            await restarted.prepare('shared-35b', 'a')
        with pytest.raises(ManagerError, match='reservation changed'):
            await restarted.compact('a', 'one', worker['chat_id'], 0)
        with pytest.raises(ManagerError, match='reservation changed'):
            await restarted.release('a')
        assert [action for action, _ in manager.rig.calls] == ['start', 'attach']
    asyncio.run(run())


def test_lost_detach_receipt_retains_binding_until_absence_confirmed(runtime):
    chat, manager, db = runtime
    async def run():
        await chat.prepare('shared-35b', 'main')
        await chat.prepare('shared-35b', 'a')
        actual = manager.rig.shared_kv
        async def lost_receipt(action, **kwargs):
            await actual(action, **kwargs)
            return {'service_instance_id': 'one', 'released_reservation': {'reservation_id': 'other'}}
        manager.rig.shared_kv = lost_receipt
        with pytest.raises(ManagerError, match='Unconfirmed worker release'):
            await chat.release('a')
        with db() as con:
            assert con.execute("SELECT reservation_id FROM chat_bindings WHERE owner='a'").fetchone() == ('worker-1',)
        restarted = ChatRuntime(manager, lambda: {}, db)
        assert await restarted.release('a') == {'state': 'cold'}
        assert [action for action, _ in manager.rig.calls] == ['start', 'attach', 'detach']
        with db() as con:
            assert con.execute('SELECT owner FROM chat_bindings').fetchall() == [('main',)]
    asyncio.run(run())


def test_ambiguous_status_cannot_replace_or_forget_a_worker(runtime):
    chat, manager, db = runtime
    async def run():
        await chat.prepare('shared-35b', 'main')
        await chat.prepare('shared-35b', 'a')
        report = await manager.rig.status()
        report['shared_kv_service']['chats'] = manager.rig.chats[:1]
        async def status():
            return report
        manager.rig.status = status
        for snapshot in (report, {}, {'shared_kv_service': {'status': 'down'}}):
            report = snapshot
            with pytest.raises(ManagerError) as error:
                await chat.prepare('shared-35b', 'a')
            assert error.value.status == 503
            with pytest.raises(ManagerError) as error:
                await chat.release('a')
            assert error.value.status == 503
        with db() as con:
            assert con.execute("SELECT reservation_id FROM chat_bindings WHERE owner='a'").fetchone() == ('worker-1',)
        report = {'shared_kv_service': None}
        assert await chat.release('a') == {'state': 'cold'}
        assert [action for action, _ in manager.rig.calls] == ['start', 'attach']
    asyncio.run(run())


def test_failed_underallocation_cleanup_cannot_detach_a_replacement(runtime):
    chat, manager, db = runtime
    async def run():
        await chat.prepare('shared-35b', 'main')
        actual = manager.rig.shared_kv
        async def interrupted(action, **kwargs):
            if action == 'detach':
                raise TimeoutError()
            kwargs.pop('context_tokens', None)
            return await actual(action, **kwargs)
        manager.rig.shared_kv = interrupted
        with pytest.raises(TimeoutError):
            await chat.prepare('shared-35b', 'a', context_tokens=65536)
        manager.rig.shared_kv = actual
        manager.rig.chats[-1]['reservation']['reservation_id'] = 'replacement'
        restarted = ChatRuntime(manager, lambda: {}, db)
        with pytest.raises(ManagerError, match='reservation changed'):
            await restarted.release('a')
        assert len(manager.rig.chats) == 2
        manager.rig.chats[-1]['reservation']['reservation_id'] = 'worker-1'
        assert await restarted.release('a') == {'state': 'cold'}
        with db() as con:
            assert not con.execute('SELECT * FROM chat_intents').fetchall()
    asyncio.run(run())


def test_legacy_binding_without_proof_cannot_adopt_a_worker(runtime):
    chat, manager, db = runtime
    async def run():
        await chat.prepare('shared-35b', 'main')
        await chat.prepare('shared-35b', 'a')
        with db() as con:
            con.execute('ALTER TABLE chat_bindings DROP COLUMN reservation_id')
            con.execute('ALTER TABLE chat_intents DROP COLUMN reservation_id')
        restarted = ChatRuntime(manager, lambda: {}, db)
        with pytest.raises(ManagerError, match='unverified'):
            await restarted.prepare('shared-35b', 'a')
        with pytest.raises(ManagerError, match='unverified'):
            await restarted.release('a')
        manager.rig.instance = 'two'
        assert await restarted.release('a') == {'state': 'cold'}
        assert [action for action, _ in manager.rig.calls] == ['start', 'attach']
    asyncio.run(run())


def test_parent_reset_requires_same_reservation(runtime):
    chat, manager, _ = runtime
    async def run():
        await chat.prepare('shared-35b', 'main')
        manager.rig.chats[0]['reservation']['reservation_id'] = 'other-parent'
        with pytest.raises(ManagerError, match='parent reservation changed'):
            await chat.compact('main', 'one', 'main', 0)
        assert [action for action, _ in manager.rig.calls] == ['start']
    asyncio.run(run())
