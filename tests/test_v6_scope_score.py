import numpy as np
import pytest

from scripts import v6_scope_score as score


def make():
    return [
        (tuple("abcde"), tuple("defg")),
        (tuple("abxyz"), tuple("defg")),
        (tuple("abcde"), tuple("defg")),
        (tuple("abxyz"), tuple("defg")),
        (tuple("abxyz"), tuple("ijklm")),
    ]


def test_key_uses_only_released_answer_and_confirms_word_case():
    item = {
        "S1": "Mila only sent NICO posters.",
        "S2": "Mila didn't send Alma posters.",
        "A": "A",
        "focus": 1,
        "logic": "NEG",
        "alternative": 1,
    }
    assert score.audit(item) == (0, 3, True)
    assert score.audit(item | {"A": "B"}) == (1, 3, False)
    other = item | {"S1": "Mila only sent Nico POSTERS.", "focus": 2, "A": "B"}
    assert score.audit(other) == (1, 4, True)
    assert score.audit(other | {"alternative": 2, "logic": "POS", "A": "C"}) == (2, 4, True)
    for patch in ({"A": "D"}, {"focus": 3}, {"focus": 2}, {"logic": "?"}, {"alternative": 0}):
        with pytest.raises(ValueError):
            score.audit(item | patch)


def test_oracle_is_centered_and_used_only_as_a_diagnostic():
    peaks = np.array([3, 4, 4, 3])
    values = score.oracle(peaks)
    assert values.shape == (4, 5) and values.dtype == np.float32
    assert np.allclose(values.sum(1), 0, atol=1e-6)
    assert np.allclose(np.ptp(values, axis=1), 3.25)
    assert np.array_equal(values.argmax(1), peaks)
    with pytest.raises(ValueError):
        score.oracle(np.array([1]))


def test_unrestricted_answer_credits_neither_invalid_audio_nor_an_outside_token():
    valid = np.array([True, True, True, False])
    gold = np.array([0, 0, 1, 2])
    logits = np.eye(3, dtype=np.float32)[gold]
    token = np.array([17, 32, 33, 34])
    ok, restricted = score.answers({"token": token, "abc": logits}, gold, valid, [32, 33, 34])
    assert ok.tolist() == [False, True, True, False]
    assert restricted.tolist() == [True, True, True, False]


def test_changed_and_equal_answer_repetitions_remain_separate():
    gold = np.array([0, 1, 2, 1, 2])
    pairs = score.pairs(make())
    assert pairs.tolist() == [[0, 2], [1, 3]]
    scores = np.eye(3, dtype=np.float32)[gold]
    valid = np.ones(5, bool)
    facts = score.matched(pairs, valid, valid, gold, scores)
    assert (facts["pairs"], facts["changed"], facts["both"], facts["equal_both"]) == (2, 1, 2, 1)
    assert facts["assignment"] == 1
    assert score.matched(pairs, valid, valid, gold, -scores)["assignment"] == 0
    assert score.matched(pairs, valid, valid, gold, scores * 0)["assignment"] == 0.5
    valid[2] = False
    incomplete = score.matched(pairs, valid, valid, gold, scores)
    assert incomplete["invalid"] == 1 and incomplete["assignment"] == 0 and incomplete["both"] == 1
    assert score.matched(score.pairs(make()[:2]), valid, valid, gold, scores)["assignment"] is None
    with pytest.raises(ValueError):
        score.pairs(make() + make()[:1])


def test_paired_intervals_resample_whole_first_sentences_and_weight_every_recording():
    words = make()
    cfg = {"n": 10000, "seed": 4174, "interval": [0.025, 0.975]}
    weight = score.resamples(words, cfg)
    assert weight.shape == (10000, 5)
    assert np.array_equal(weight, score.resamples(words, cfg))
    assert np.allclose(weight.sum(1), 1)
    assert np.allclose(weight[:, 0], weight[:, 2])
    assert np.allclose(weight[:, 1], weight[:, 3]) and np.allclose(weight[:, 1], weight[:, 4])
    values = np.array([1, 0, 1, 0, 0])
    stats = score.interval(values, weight, cfg)
    assert stats["mean"] == 0.4 and stats["lo"] == 0 and stats["hi"] == 1
    assert score.interval(values - values, weight, cfg) == {"mean": 0, "lo": 0, "hi": 0}


def test_primary_gate_and_separate_width_claim():
    template = {"mean": 0.09, "lo": 0.01, "hi": 0.17}
    limits = {
        "min_gain": 0.08,
        "lower_bound_gt": 0,
        "gain_vs_each": ["text", "muted", "shuffled"],
        "minimum_both": 8,
    }
    diff = {
        k: template.copy()
        for k in ("text", "muted", "shuffled", "guided_medium232", "wide", "signal", "wide_static")
    }
    assert score.decision(diff, 8, limits) == {"primary": True, "larger": True}
    diff["wide_static"]["lo"] = 0
    assert score.decision(diff, 8, limits) == {"primary": True, "larger": False}
    diff["wide_static"]["lo"] = 0.01
    assert score.decision(diff, 7, limits) == {"primary": False, "larger": False}
    diff["shuffled"]["mean"] = 0.07
    assert score.decision(diff, 9, limits) == {"primary": False, "larger": False}


def test_end_to_end_counts_and_cluster_contrast_with_shared_prompts(monkeypatch):
    primary = "wide_delta"
    words = make()
    y = np.array([0, 1, 2, 1, 2])
    peaks = np.array([3, 4, 4, 4, 3])
    sample = score.oracle(peaks)
    cfg = {"n": 200, "seed": 4174, "interval": [0.025, 0.975]}
    plan = {
        "frozen": {"choices": [32, 33, 34]},
        "evaluation": {"primary": primary, "uncertainty": cfg},
    }
    monkeypatch.setattr(score.source, "COHORTS", {"tiny": {"repeated_both": 2}})
    monkeypatch.setattr(score.lock, "arms", lambda plan: [primary, "shuffled", "text"])
    archive = {}
    cues = {
        primary: sample,
        "shuffled": sample[[2, 4, 0, 1, 3]],
        "text": np.zeros_like(sample),
        "valid": np.ones(5, bool),
    }
    for arm in [primary, "shuffled", "text", "oracle"]:
        result = y if arm in (primary, "oracle") else np.zeros_like(y)
        archive[arm, "tiny"] = {"token": 32 + result, "abc": np.eye(3)[result].astype(np.float32)}
    stats = score.report("tiny", plan, archive, cues, words, (y, peaks, 0))
    assert stats["n"] == 5 and stats["premises"] == 2
    assert stats["rows"][primary]["matched"]["changed_both"] == 1
    assert stats["rows"]["shuffled"]["this_only"] == 0
    assert stats["rows"]["text"]["primary_only"] == 4
    assert stats["delta"]["shuffled"]["mean"] == 0.8
    assert stats["delta"]["oracle"]["hi"] == 0
    assert stats["unchanged_after_shuffle"] == 1 and stats["unchanged_groups"] == 0
