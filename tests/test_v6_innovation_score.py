import numpy as np
import pytest

from scripts import v6_innovation_score as score


def example():
    return np.asarray([(0, 0, 0), (0, 0, 1), (0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)])


def test_matched_words_require_exact_same_actor_text_and_different_delivery():
    rows = example()
    a, b = score.pairs(rows)
    assert set(zip(a.tolist(), b.tolist(), strict=True)) == {(0, 1), (1, 2), (3, 4), (5, 6)}
    perfect = np.eye(2)[rows[:, 2]]
    result, individual = score.summary(rows, perfect)
    assert result["actor_macro_WA"] == result["same_words"]["assignment"] == 1.0
    assert result["same_words"]["pairs"] == 4
    assert np.array_equal(individual, [1.0, 1.0])
    equal, part = score.summary(rows, np.zeros_like(perfect))
    assert equal["WA"] == pytest.approx(4 / 7)
    assert equal["UA"] == 0.5
    assert equal["same_words"]["assignment"] == 0.5
    assert equal["same_words"]["both_correct"] == 0.0
    assert equal["actor_macro_WA"] == pytest.approx((2 / 3 + 0.5) / 2)
    np.testing.assert_allclose(part, [2 / 3, 0.5])
    flipped, _ = score.summary(rows, -perfect)
    assert flipped["same_words"]["assignment"] == 0.0
    logits = perfect + np.column_stack((np.zeros(len(rows)), np.full(len(rows), 100.0)))
    choice, _ = score.summary(rows, logits)
    assert choice["same_words"]["assignment"] == 1.0
    assert choice["same_words"]["both_correct"] == 0.0


def test_pairs_aggregate_within_speaker_before_averaging():
    rows = example()[:-2]
    logits = np.eye(2)[rows[:, 2]]
    logits[-2:] *= -1
    stats, _ = score.summary(rows, logits)
    assert stats["same_words"]["both_correct"] == stats["same_words"]["assignment"] == 0.5
    assert stats["same_words"]["both_count"] == 2
    with pytest.raises(ValueError):
        score.summary(rows, logits[:-1])
    with pytest.raises(ValueError):
        score.summary(rows, np.full_like(logits, np.nan))
    with pytest.raises(ValueError):
        score.pairs(np.array([[1, 0, 0], [1, 1, 1]]))


def test_one_paired_draw_and_exact_two_sided_sign_test():
    win = np.full(9, 0.65)
    base = np.full(9, 0.60)
    trials = np.random.default_rng(3).integers(9, size=(1000, 9))
    out = score.compare(win, base, trials)
    assert out["delta_pp"] == pytest.approx(5)
    assert out["p"] == 2 / 512
    assert out["actors_won"] == 9
    assert score.compare(win, win, trials)["p"] == 1.0
    np.testing.assert_allclose(out["interval_pp"], [5.0, 5.0])
    with pytest.raises(ValueError):
        score.compare(win, base, trials[:, :6])


def test_gate_requires_effect_size_and_evidence_for_each_comparison():
    comparisons = {
        k: {
            "delta_pp": 3.0,
            "interval_pp": [0.4, 6.0],
            "actors_won": 5,
            "actors_lost": 4,
            "actors_tied": 0,
        }
        for k in score.SPEC["contrast"]
    }
    comparisons["continued_delta"]["delta_pp"] = 1.5
    assert score.passes(comparisons)
    for arm, result in comparisons.items():
        for patch in ({"actors_won": 4, "actors_tied": 1}, {"interval_pp": [0.0, 5.0]}):
            assert not score.passes(comparisons | {arm: result | patch})
    for arm in ("guided_medium232", "continued_delta"):
        assert not score.passes(
            comparisons
            | {arm: comparisons[arm] | {"delta_pp": comparisons[arm]["delta_pp"] - 0.00001}}
        )
    with pytest.raises(ValueError):
        score.passes({})


def test_report_complete_speakers_alongside_unchanged_overall():
    x = np.arange(1, 10) / 10
    check = score.sensitivity(x)
    assert check["all_labels"]["n"] == 8 and check["dense"]["n"] == 7
    assert check["all_labels"]["actor_macro_WA"] == pytest.approx(np.delete(x, 4).mean())
    assert check["dense"]["actor_macro_WA"] == pytest.approx(np.delete(x, [4, 5]).mean())
    with pytest.raises(ValueError):
        score.sensitivity(x[1:])
