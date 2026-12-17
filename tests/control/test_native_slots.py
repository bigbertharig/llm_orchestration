import pytest

from rig_control.native_slots import NativeSlots


def fixture():
    slots = [dict(id=i, n_ctx=n, is_processing=False) for i, n in [(7, 8192), (2, 4096)]]
    state = dict(generation=1, erased=[], dispatched=[], bad=False)

    def request(path, body=None, timeout=None):
        if path == '/slots':
            return slots
        if path.startswith('/slots/'):
            index = int(path.split('/')[2].split('?')[0])
            state['erased'].append(index)
            return dict(id_slot=-1 if state['bad'] else index, n_erased=0)
        state['dispatched'].append(body['id_slot'])
        return dict(model='fixture')

    return NativeSlots('fixture', request, lambda: state['generation']), state


def test_fit_and_reuse():
    pool, state = fixture()
    with pool.claim(context=4096) as first:
        assert first.slot == 2
        with pool.claim(context=8192) as second:
            assert second.slot == 7
            second('', '', [], 32, 1)
            with pytest.raises(RuntimeError, match='unavailable'), pool.claim():
                pass
        with pool.claim() as replacement:
            assert replacement.slot == 7
            with pytest.raises(RuntimeError, match='expired'):
                second('', '', [], 32, 1)
        first('', '', [], 32, 1)
    assert state['dispatched'] == [7, 2]
    assert state['erased'] == [2, 7, 7, 7, 7, 2]
    assert not pool.claims


def test_capacity_cannot_be_summed():
    pool, _ = fixture()
    with pytest.raises(RuntimeError, match='unavailable'), pool.claim(context=9000):
        pass


def test_changed_owner_never_erases_replacement():
    pool, state = fixture()
    with pytest.raises(RuntimeError, match='generation changed'), pool.claim() as handle:
        state['generation'] += 1
        handle('', '', [], 1, 1)
    assert state['erased'] == [2] and not state['dispatched']
    assert pool.fenced == {2}


def test_failed_cleanup_fences_only_one_slot():
    pool, state = fixture()
    with pytest.raises(RuntimeError, match='cleanup'), pool.claim():
        state['bad'] = True
    state['bad'] = False
    with pool.claim() as handle:
        assert handle.slot == 7
    assert pool.fenced == {2}
