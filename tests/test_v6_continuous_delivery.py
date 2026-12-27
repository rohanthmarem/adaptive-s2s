import numpy as np
import pytest

from adaptive_s2s.event_evidence import alerts
from scripts.v6_continuous_delivery import measure, select, summarize


def test_two_ticks_only_and_no_evidence_from_future():
    p = np.array([0, 0.61, 0.72, 0.81, 0.15, 0.8, 0.4, 0.7, 0.8])
    np.testing.assert_array_equal(alerts(p, 0.6), [2, 8])
    for end in range(1, len(p) + 1):
        np.testing.assert_array_equal(
            alerts(p[:end], 0.6), [i for i in [2, 8] if i < end]
        )
    assert not len(alerts(p, None))


def test_trigger_uses_second_tick_counts_duplicates_and_ignores_unknown():
    y = np.array([0, 0, 1, 1, 1, 1, 1, -1, 1, 0, 0, 1])
    p = np.array([0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1])
    row = measure(y, p, 0.5, lag=2)
    assert (row["matched"], row["predicted"], row["reference"], row["valid"]) == (
        3,
        4,
        3,
        11,
    )
    assert row["delay_ticks"] == [3, 3, 3]
    p = np.array([0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1])
    assert measure(y, p, 0.5, lag=2)["matched"] == 2
    assert measure(y, 1 - p, 0.5, lag=0)["predicted"] == 0
    assert measure(y, np.ones(len(y)), None, lag=0)["predicted"] == 0


def test_less_alerting_for_unsupported_speaker_groups():
    y = np.zeros(2000)
    y[20::10] = 1
    p = np.maximum(y, np.roll(y, -1)) * 0.8
    panel = [("a", y, p), ("b", y, p)]
    best = select(panel, 2)
    assert best["cut"] == 0.8
    assert best["metrics"]["precision"] == 1
    assert select([*panel, ("c", y * 0, p)], 2)["cut"] is None
    assert select([("a", y[:40], p[:40])], 2)["cut"] is None
    assert summarize(panel, None, 2)["false_per_minute"] == 0
    with pytest.raises(ValueError):
        alerts(np.array([1.0, np.nan]), 0.6)
