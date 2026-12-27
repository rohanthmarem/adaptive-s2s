import numpy as np
import pytest
from scipy.special import softmax

from scripts import v6_italian_predict as predict


def test_neutral_and_calm_share_mass_surprise_remains_distinct():
    x = np.log(np.arange(1, 9, dtype=np.float32))[None]
    out = predict.seven(x)
    np.testing.assert_allclose(
        softmax(out, axis=-1), np.array([[1, 2, 3, 4, 12, 6, 8]], float) / 36, rtol=1e-6
    )


def test_merge_uses_stable_logaddexp_even_at_large_magnitudes():
    x = np.full((2, 8), 1e3)
    x[1] *= -1
    np.testing.assert_allclose(predict.seven(x)[:, 4], x[:, 4] + np.log(2))


@pytest.mark.parametrize(
    "x", [np.full((3, 8), np.nan), np.ones((8,)), np.ones((1, 9)), np.ones((0, 8))]
)
def test_bad_outputs_fail(x):
    with pytest.raises(ValueError):
        predict.seven(x)


def test_stage_is_symmetric_and_has_no_implicit_default():
    assert predict.names("capacity") == ["continued", "wide"]
    assert predict.names("initial") == [
        "v5",
        "guided_medium232_29",
        "guided_medium232",
        "joint",
    ]
    assert {k.split(".")[2] for k in predict.names("adaptation")} == {"32677", "51701"}
    with pytest.raises(ValueError):
        predict.names("unknown")


def test_compact_all_hidden_states_in_chronological_order():
    x = [np.arange(i * 4).reshape(i, 4) for i in (1, 3, 7)]
    results = predict.collate(x, [1, 3, 7])
    np.testing.assert_array_equal(results, np.vstack(x))
    with pytest.raises(ValueError):
        predict.collate(x, [1, 7, 3])


def test_seal_provenance_detects_wrong_arm_order_duplicates_and_arrays():
    arms = predict.names("initial")
    files = ["a.wav", "b.wav"]
    shard = {
        "actor": np.zeros((2, 7)),
        "listener": np.ones((2, 7)),
        "ticks": np.array([1, 2]),
    }
    assert predict.validate(shard, files, False) == 2
    assert len(set(arms)) == 4
    for bad in [
        {"actor": np.zeros((2, 6))},
        {"listener": np.full((2, 7), np.inf)},
        {"ticks": np.zeros(2, int)},
    ]:
        with pytest.raises(ValueError):
            predict.validate(shard | bad, files, False)
    with pytest.raises(ValueError):
        predict.validate(shard, files, True)
