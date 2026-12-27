import numpy as np
import pytest

from scripts.v6_gap_replay import last_voiced, outcome, totals


def test_causal_clock_needs_a_real_start_and_counts_trailing_quiet():
    assert last_voiced([0.36, 0.5, 0.36, 0.4, 0.42] + [0.0] * 7) == 160
    with pytest.raises(ValueError):
        last_voiced([0.44] * 160)
    with pytest.raises(ValueError):
        last_voiced([0.91] * 7 + [0.0] * 2)
    with pytest.raises(ValueError):
        last_voiced([1.0] * 9 + [float("nan")] + [0.0] * 9)


def test_early_audio_is_charged_in_cost_and_can_still_have_later_pcm():
    x = np.zeros(5100)
    x[250:300] = 0.01
    x[4000:4500] = 0.5

    def score(**kw):
        return outcome(
            x, 1000, 500, **({"valid": True, "barge": 0, "endpoints": 1} | kw)
        )

    early = score()
    assert early["early"] and early["clean"] and early["after_ms"] == 3500
    assert early["cost_ms"] == 13000
    x[:500] = 0.001
    assert score()["cost_ms"] == 3500
    assert score(endpoints=2)["cost_ms"] == 13000
    assert not score(barge=1)["clean"]
    assert not score(valid=False)["clean"]
    x[:] = 0
    assert score(valid=False)["miss"]
    with pytest.raises(ValueError):
        score(valid=True)


def test_cost_denominator_retains_a_missed_clip():
    x = np.zeros(201, dtype=np.float32)
    x[120:] = 1
    clean = outcome(x, 1000, 100, valid=True, endpoints=1, barge=0)
    missing = outcome(np.zeros_like(x), 1000, 100, valid=False, endpoints=0, barge=0)
    stats = totals([clean, missing])
    assert stats["clean"] == 1 and stats["miss"] == 1
    assert stats["mean_capped_ms"] == 6510
