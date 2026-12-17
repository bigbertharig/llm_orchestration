from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resident_replay import compare


def trials():
    return [dict(device=device, parent_used=i+5, prompt_tokens=9, ids=list(range(16)),
                 attach_ms=1, prefill_ms=1, decode_ms=3 if device == 'hot' else 15,
                 detach_ms=1, parent_step_ms=1)
            for i, device in enumerate(['hot', 'peer'] * 3)]


def test_measured_window_and_parity():
    rows = trials()
    assert compare(rows)['preference'] == 'hot'
    rows[0]['attach_ms'] = 30
    assert compare(rows)['reason'] == 'overlap'
    rows[2]['ids'][0] = 9
    assert compare(rows)['reason'] == 'token_mismatch'
    assert compare(rows)['authorized'] is False


@pytest.mark.parametrize('change', [dict(prompt_tokens=10), dict(parent_used=100),
                                    dict(ids=[]), dict(decode_ms=float('nan'))])
def test_incomplete_or_mismatched_window(change):
    rows = trials()
    rows[1].update(change)
    with pytest.raises(ValueError):
        compare(rows)
