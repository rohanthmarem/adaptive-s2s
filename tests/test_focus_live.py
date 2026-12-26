from pathlib import Path

import pytest


@pytest.fixture
def exposure(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_focus_live import exposure

    return exposure


def test_endpoint_projection_retains_misses_and_both_directions(exposure):
    hits = {"a": 1, "b": 1, "c": 0, "d": 1, "e": 1, "f": 1}
    pairs = {"a": "b", "b": "a", "c": "d", "d": "c", "e": "f", "f": "e"}
    result = exposure(hits, {"a", "b", "c", "d", "f"}, {"a", "c", "f"}, pairs)
    assert result["correct"] == 4
    assert result["added_correct"] == 2
    assert result["span_correct"] == 2
    assert result["pairs"] == 3
    assert result["span_both_correct"] == 0
    assert result["both_correct"] == 1
    assert result["both_exposed"] == 2


@pytest.mark.parametrize("covered, delivered, pairs", [
    ({"a"}, set(), None),
    (set(), {"x"}, None),
    (set(), set(), {"a": "b"}),
    (set(), set(), {"a": "a", "b": "b"}),
])
def test_endpoint_projection_rejects_missing_and_mispaired_turns(covered, delivered, pairs, exposure):
    with pytest.raises(ValueError):
        exposure({"a": 1, "b": 0}, delivered, covered, pairs)
