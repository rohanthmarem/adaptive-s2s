import copy

import numpy as np
import pytest

from adaptive_s2s.speaker_history import SpeakerHistory, profile
from scripts import v6_history_score as stats
from scripts import v6_speaker_history as study


def fixture():
    names = [f"clip-{i}" for i in range(40)]
    who = [str(i % 3) for i in range(40)]
    return names, who, np.random.default_rng(8).normal(size=(40, 8))


def test_previous_turns_only_and_same_domain_foreign_histories():
    names, who, _x = fixture()
    past = study.timeline("ravdess", names, who, 18)
    assert past.shape == (40, 8)
    counts = (past >= 0).sum(1)
    assert (counts == 0).sum() == 3 and (counts == 8).sum() == 16
    for i, row in enumerate(past):
        used = row[row >= 0].tolist()
        assert len(set(used)) == len(used) and i not in used
        assert all(who[j] == who[i] for j in used)
    alt = study.timeline("ravdess", names, who, 18, foreign=True)
    np.testing.assert_array_equal(past >= 0, alt >= 0)
    for i, row in enumerate(alt):
        assert all(who[j] != who[i] for j in row if j >= 0)
        assert len({who[j] for j in row if j >= 0}) <= 1
    p = np.random.default_rng(9).permutation(40)
    random_order = study.timeline("ravdess", np.asarray(names)[p], np.asarray(who)[p], 18)
    np.testing.assert_array_equal(np.where(random_order == -1, -1, p[random_order]), past[p])


def test_online_and_vectorized_transforms_agree_without_future_information():
    names, who, x = fixture()
    past = study.timeline("cremad", names, who, 401)
    centers = profile(x, np.ones(len(x)), conditional=True)
    corrected = study.adjust(x, centers, 0.75, past)
    sample = next(i for i, row in enumerate(past) if (row >= 0).sum() == 8)
    live = SpeakerHistory(centers, strength=0.75)
    for idx in past[sample]:
        live.step(x[idx])
    np.testing.assert_allclose(live.step(x[sample]), corrected[sample])
    alternate = x.copy()
    alternate[~np.isin(np.arange(len(x)), np.r_[past[sample], sample])] = 500.0
    np.testing.assert_array_equal(
        study.adjust(alternate, centers, 0.75, past)[sample], corrected[sample]
    )
    np.testing.assert_array_equal(study.adjust(x, centers, 0, past), x)
    live.reset()
    for _ in range(8):
        retry = live.step(x[sample])
    np.testing.assert_allclose(study.stress(x, centers, 0.75)[sample], retry)


def test_incomplete_speakers_and_invalid_history_entries():
    names, who, x = fixture()
    for ids, speakers in (
        (names * 2, who * 2),
        (names, who[:-1]),
        (names, ["A"] * len(who)),
        ([], []),
    ):
        with pytest.raises(ValueError):
            study.timeline("cremad", ids, speakers, 1, foreign=True)
    past = study.timeline("cremad", names, who, 1)
    for bad in (-2, 40, 3):
        edited = past.copy()
        edited[3, 0] = bad
        with pytest.raises(ValueError):
            study.adjust(x, np.eye(8), 0.5, edited)


def test_nll_sets_weights_equal_by_corpus_and_merges_calm():
    x = np.zeros((4, 8))
    target = np.eye(8)[[0, 1, 4, 4]]
    x[0, 0] = 3.0
    x[2, 6] = 1.0
    pred = study.nll(x, target)
    assert pred.mean() > pred[0]
    np.testing.assert_allclose(
        study.nll(x, target, merge=True)[2:], [-np.log((1 + np.e) / (7 + np.e)), np.log(4)]
    )
    same = study.nll(np.stack([x, x]), target)
    np.testing.assert_allclose(same, [pred, pred])
    assert study.choose(np.array([[0.1, 0.1, 0.2], [0.2, 0.2, 0.19]]), [0, 0.5, 1.0]) == 0.0
    with pytest.raises(ValueError):
        study.choose(np.array([[0.3, np.nan, 0.2]]), [0, 0.5, 1.0])


def test_gate_requires_a_benefit_over_a_smaller_encoder_and_sustained_speech():
    main = study.ANALYSIS["main"]
    compare = {
        key: {
            d: {
                "listener_ce": {"delta": -0.025, "ci": [-0.047, -0.002]},
                "majority_accuracy": {"delta": -0.002, "ci": [-0.005, 0.003]},
            }
            for d in (*study.DOMAINS, "equal_domain")
        }
        for key in study.ANALYSIS["compare"]
    }
    penalty = {d: 0.025 for d in study.DOMAINS}
    assert all(stats.gate(compare, penalty).values())
    for k in ("continued.shared.12.conditional", "wide.shared.12.foreign", "wide.shared.12.none"):
        changed = copy.deepcopy(compare)
        changed[k]["equal_domain"]["listener_ce"]["ci"][1] = 0
        assert not all(stats.gate(changed, penalty).values())
    assert not all(stats.gate(compare, penalty | {"italian": 0.05}).values())
    assert main == "wide.shared.12.conditional"
