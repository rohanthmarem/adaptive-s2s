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


def test_clock_matches_the_minimum_speech_rule_across_internal_gaps():
    four_voiced = [0.6, 0.4, 0.05, 0.4, 0.6, 0.44]
    assert last_voiced(four_voiced + [0.0] * 7 + [0.99] * 3 + [0.0] * 7) == 192
    with pytest.raises(ValueError):
        last_voiced([0.7] * 3 + [0.0] * 7)
    with pytest.raises(ValueError):
        last_voiced([0.7] * 4 + [0.0] * 7 + [0.8] * 4 + [0.0] * 4)


def test_paired_clock_rejects_early_commit_and_missing_cancellation():
    from scripts.v6_gap_replay import verify_decisions

    scores = [0.9] * 5 + [0.01] * 10 + [0.8] * 4 + [0] * 20
    records = [
        (384, 160, 352, 512, None, None),
        (512, 512, None, None, 512, None),
        (832, 608, 352, 960, None, None),
        (960, 608, None, 960, None, 960),
    ]
    keys = (
        "time_ms",
        "voice_end_ms",
        "wait_ms",
        "deadline_ms",
        "cancelled_ms",
        "release_ms",
    )
    series = [dict(zip(keys, row, strict=True)) for row in records]
    assert verify_decisions(scores, series) == {960}
    with pytest.raises(ValueError):
        verify_decisions(scores, [series[0], *series[2:]])
    with pytest.raises(ValueError):
        verify_decisions(scores, [*series[:-1], dict(series[-1], time_ms=928)])
    with pytest.raises(ValueError):
        verify_decisions(scores, series + series[-1:])


def test_each_policy_compares_once_per_paired_turn():
    from scripts.v6_gap_replay import discordant

    a = [
        {"id": str(i), "clean": x, "cost_ms": 1000}
        for i, x in enumerate((True, True, False, False))
    ]
    b = [
        {"id": str(i), "clean": x, "cost_ms": 1100}
        for i, x in enumerate((True, False, True, True))
    ]
    assert discordant(a, b) == {
        "both": 1,
        "only_baseline": 1,
        "only_candidate": 2,
        "neither": 0,
        "delta_mean_cost_ms": 100,
    }
    with pytest.raises(ValueError):
        discordant(a, list(reversed(b)))
