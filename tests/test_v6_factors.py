from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def factors(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_factors

    return v6_factors


def test_factor_effects_are_averaged_over_the_other_axis(factors):
    rows = [{"corpus": "cremad", "speaker": "a"}, {"corpus": "cremad", "speaker": "b"},
            {"corpus": "ravdess", "speaker": "c"}, {"corpus": "ravdess", "speaker": "d"}]
    scores = {(6, .6): np.zeros(4), (3, .6): np.full(4, .1), (6, 1.): np.full(4, .2), (3, 1.): np.full(4, .5)}
    results = factors.contrasts(rows, scores)
    for key, delta in {"depth": .2, "listener": .3, "interaction": .2, "both": .5}.items():
        assert results[key]["mean"]["delta"] == pytest.approx(delta)
        assert results[key]["mean"]["paired95"] == pytest.approx([delta, delta])
    with pytest.raises(ValueError):
        factors.contrasts(rows, {(3, .6): np.ones(4)})


def test_listener_check_is_restricted_to_majorities_and_full_vocabulary(factors):
    data = [{"corpus": "cremad", "soft_target": [1., 0.]}, {"corpus": "cremad", "soft_target": [.5, .5]},
            {"corpus": "ravdess", "soft_target": [1., 0.]}]
    logits = np.zeros((3, 3, 8))
    logits[1:, 0, 7] = 5.
    kept, scores = factors.majority(data, logits)
    assert kept == data[:1]
    assert scores == pytest.approx([1 / 3])
