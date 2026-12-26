from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def scale(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_capacity

    return v6_capacity


def test_averages_the_same_seeds_on_each_utterance_and_resamples_whole_actors(scale):
    rows = [{"speaker": s, "corpus": c, "label_idx": 0} for c in ("cremad", "ravdess")
            for s in ("a", "b") for _ in range(50 if s == "a" else 1)]
    scores = np.zeros((3, len(rows), 8))
    scores[:, :, 0] = 1
    scores[:, :, 7] = 2
    hits = scale.hit_rates(rows, scores)
    assert np.array_equal(hits, [1] * 51 + [0] * 51)
    x = np.array([float(item["speaker"] == "a") for item in rows])
    result = scale.paired(rows, x, x - .5, 0)
    assert result["cremad"]["speakers"] == 2
    assert result["ravdess"]["paired95"] == pytest.approx([-.5, -.5])
    shift = scale.paired(rows, np.zeros_like(x), x, 3)
    assert shift["cremad"]["paired95"] == pytest.approx([0, 1])
    assert shift["mean"]["delta"] == pytest.approx(50 / 51)
    with pytest.raises(ValueError):
        scale.hit_rates(rows, scores[:2])


def test_capacity_is_the_only_allowed_pretraining_change(scale):
    left = {"index_sha": "a", "seed": 17, "config": {"layers": 9, "width": 320, "heads": 4},
                "elapsed": 50, "codebooks": {"speech": {}}, "loss": [[2.0], [1.0]], "windows": 30, "lag_ticks": 2}
    right = left | {"config": {"layers": 12, "width": 384, "heads": 4}, "elapsed": 180, "loss": [[1.4], [1.2]]}
    assert scale.match(left, right)
    for bad in ({"index_sha": "wrong"}, {"lag_ticks": 1}, {"loss": [[1.4]]},
                {"config": {"layers": 12, "width": 384, "heads": 8}}):
        with pytest.raises(ValueError):
            scale.match(left, right | bad)


def test_capacity_does_not_hide_training_augmentation_changes(scale):
    a = {"name": "partial232", "frozen_layers": 6, "lr": .002, "job": "first", "seeds": [17, 29, 43]}
    b = a | {"name": "scale_partial232", "frozen_layers": 8, "job": "second"}
    assert scale.finetune_settings(a) == scale.finetune_settings(b)
    assert scale.finetune_settings(a) != scale.finetune_settings(b | {"gain_probability": .7})


def test_capacity_predeclares_both_training_depths_and_weights(scale):
    assert scale.design(False) == (["partial232", "scale_partial232"], [6, 8], .6)
    assert scale.design(True) == (["medium232", "scale_medium232"], [3, 4], 1.0)
    with pytest.raises(ValueError):
        scale.design(True, {"scale_protocol": "unregistered"})
