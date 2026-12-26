from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_note_bench

    return v6_note_bench


def test_duration_and_speaker_split_before_selecting_first_meeting(bench):
    rows = [dict(source="ami_scenario", meeting=k, team=t, ticks=n, split=split)
            for k, t, n, split in [("a", "x", 7499, "validation"), ("b", "x", 8000, "validation"),
                                   ("c", "y", 10000, "test"), ("d", "x", 9000, "validation"),
                                   ("e", "z", 7500, "validation")]]
    assert [r["meeting"] for r in bench.select(rows[::-1], "validation", 7500)] == ["b", "e"]


def test_uses_target_timestamps_and_checks_no_future_pooling(bench):
    token = lambda i: dict(start_ms=80*i, end_ms=80*(i+1), available_ms=80*(i+3),
                           event_scores={k: (i % 2) for k in bench.EVENTS})
    rows = [token(i) for i in range(6)]
    word = {"start": 0.05, "end": 0.38, "affect": {"pool_end_ms": 320, "pool_start_ms": 0}}
    target = np.tile((np.arange(8) % 2)[:, None], (1, len(bench.EVENTS)))
    target[1, 2] = -1
    result = {"delay_ms": 160, "words": [word], "tokens": rows}
    assert bench.event_metrics(result, target)["laugh"]["ap"] == 1
    assert bench.event_metrics(result, target)["overlap"]["ticks"] == 5
    rows[2]["available_ms"] -= 80
    with pytest.raises(ValueError):
        bench.event_metrics(result, target)
    rows[2] = token(2)
    word["affect"]["pool_end_ms"] = 400
    with pytest.raises(ValueError):
        bench.event_metrics(result, target)
