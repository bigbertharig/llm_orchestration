from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tier_replay import recommend


def sample(name):
    return dict(profile="fixture", sample=name, parity=True, recall=True, cleanup=True,
                ram=dict(restore_ms=1, decode_ms=8, save_ms=1, park_ms=1),
                peer=dict(restore_ms=3, decode_ms=2, save_ms=8, park_ms=1))


def test_complete_work_changes_order():
    pairs = [sample("a"), sample("b")]
    for repark, expected in [(False, "peer"), (True, "ram")]:
        result = recommend(pairs, profile="fixture", repark=repark)
        assert result["preference"] == expected and result["authorized"] is False


@pytest.mark.parametrize("change", [
    dict(profile="different"), dict(sample="a"), dict(restore_ms=0),
    dict(parity=False), dict(cleanup=False), dict(recall=None), dict(peer=None),
    dict(decode_ms=float("nan")), dict(decode_ms=True), dict(save_ms=None),
    dict(save_ms=1), dict(save_ms=5),
])
def test_hold(change):
    a, b = sample("a"), sample("b")
    (b["peer"] if next(iter(change)).endswith("_ms") else b).update(change)
    result = recommend([a, b], profile="fixture", repark=True)
    assert result["preference"] is None and result["authorized"] is False


def test_one_sample_is_not_a_repeat():
    assert recommend([sample("a")], profile="fixture", repark=False)["preference"] is None
