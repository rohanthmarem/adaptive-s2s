from pathlib import Path

import pytest


@pytest.fixture()
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_focus_gate
    return v6_focus_gate


def test_gap_only_uses_two_or_more_scored_occurrences(gate):
    assert gate.peak([0, 203, 0]) is None
    assert gate.peak([203, 20, 190, 203]) == (0, 0)
    assert gate.peak([0, 201, 222]) == (2, 21)
    assert gate.peak([0, 1, 255]) == (2, 254)
    for codes in [[256, 1], [.2, 90], [-2, 8]]:
        with pytest.raises(ValueError):
            gate.peak(codes)


def test_cutoff_uses_only_unmarked_clips_and_abstains_at_the_limit(gate):
    rows = [(d, False, False) for d in range(40)] + [(232, True, True)] * 12
    report = gate.calibrate(rows)
    assert report["min_gap_exclusive"] == 38
    assert report["baseline_fires"] == 1
    assert report["correct_calls"] == report["requested_calls"] == 12
    assert gate.calibrate(rows[:-10])["min_gap_exclusive"] == 38
    with pytest.raises(ValueError):
        gate.calibrate(rows[:2])
