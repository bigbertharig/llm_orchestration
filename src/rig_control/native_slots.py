"""Subdivide a dedicated model lease. The runtime already allocated these KV slots."""
from contextlib import contextmanager
import threading


class NativeSlots:
    def __init__(self, model, request, observe):
        self.model, self.request, self.observe = model, request, observe
        self.generation = observe()
        slots = self.request('/slots')
        self.capacity = {s['id']: s['n_ctx'] for s in slots}
        if (not slots or len(self.capacity) != len(slots)
                or any(type(k) != int or k < 0 or type(v) != int or v < 1
                       for k, v in self.capacity.items())
                or any(s['is_processing'] for s in slots)):
            raise RuntimeError('invalid or busy native slot inventory')
        self.lock = threading.Lock()
        self.claims = {}
        self.fenced = set()
        self.erased = []

    def check(self):
        if self.observe() != self.generation:
            raise RuntimeError('lease generation changed')

    def clear(self, index):
        self.check()
        matches = [s for s in self.request('/slots') if s['id'] == index]
        if (len(matches) != 1 or matches[0]['is_processing']
                or matches[0]['n_ctx'] != self.capacity[index]):
            raise RuntimeError('slot busy or changed')
        result = self.request(f'/slots/{index}?action=erase', {})
        if result.get('id_slot') != index or result.get('n_erased', -1) < 0:
            raise RuntimeError('slot cleanup not acknowledged')
        self.erased.append(result)

    @contextmanager
    def claim(self, index=None, *, context=1):
        token = object()
        with self.lock:
            if type(context) != int or context < 1:
                raise ValueError('invalid context request')
            available = sorted((cap, key) for key, cap in self.capacity.items()
                               if cap >= context and key not in self.claims and key not in self.fenced)
            if index is None and available:
                index = available[0][1]
            if type(index) != int or (self.capacity.get(index), index) not in available:
                raise RuntimeError('slot unavailable')
            self.claims[index] = token
        dispatch = threading.Lock()

        def complete(gateway, route, messages, max_tokens, timeout, api_key=None, tools=None):
            with dispatch:
                if self.claims.get(index) is not token or index in self.fenced:
                    raise RuntimeError('expired slot handle')
                self.check()
                body = dict(model=self.model, messages=messages, max_tokens=max_tokens,
                            id_slot=index, cache_prompt=False, temperature=0)
                if tools:
                    body['tools'] = tools
                try:
                    packet = self.request('/v1/chat/completions', body, timeout)
                    if packet.get('model') != self.model:
                        raise RuntimeError('wrong model response')
                    return packet
                except BaseException:
                    self.fenced.add(index)
                    raise
        try:
            try:
                self.clear(index)
            except BaseException:
                self.fenced.add(index)
                raise
            complete.slot = index
            yield complete
        finally:
            with dispatch:
                try:
                    if index not in self.fenced:
                        self.clear(index)
                except BaseException:
                    self.fenced.add(index)
                    raise
                finally:
                    with self.lock:
                        del self.claims[index]
