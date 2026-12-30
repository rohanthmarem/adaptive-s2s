import numpy as np
import pytest

from scripts import v6_factor_choice as choice


def toy():
    return {
        "text": np.tile(np.repeat(np.arange(4), 2), 2),
        "audio": np.repeat(np.arange(2), 8) * 4 + np.tile(np.arange(4), 4),
        "slots": np.arange(16).reshape(2, 1, 2, 2, 2),
        "target": np.tile(np.array([0, 0, 0, 1, 1, 1, 1, 0], bool), 2),
    }


def test_only_observed_pairs_count_and_labels_are_consistent():
    table = toy()
    table["slots"][1, 0, :, 1] = -1
    ids = table["slots"][table["slots"] >= 0]
    for key in ("text", "target", "audio"):
        table[key] = table[key][ids]
    table["slots"][table["slots"] >= 0] = np.arange(len(ids))
    y, counts, cells = choice.observations(table, 4)
    np.testing.assert_array_equal(y, [[0, 0], [0, 1], [1, 1], [1, 0]])
    np.testing.assert_array_equal(counts, [2, 1, 2, 1])
    np.testing.assert_array_equal(cells, [0, 1, 0, 1])


@pytest.mark.parametrize("key,index,value", [
    ("text", 1, 2), ("text", 1, -1), ("target", 8, True),
    ("audio", 0, 1), ("slots", 0, -1), ("slots", 0, 2),
])
def test_rejects_partial_or_misaligned_train_twins(key, index, value):
    table = toy()
    table[key].flat[index] = value
    with pytest.raises(ValueError):
        choice.observations(table, 4)


def test_pair_multiplicity_matches_repeated_primal_ridge():
    x = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    features = np.column_stack((
        np.sqrt(0.75) * x,
        0.5 * (x[:, None] * x[:, :, None]).reshape(len(x), -1),
    ))
    counts = np.array([2, 1, 3])
    y = np.array([1.0, -1.0, 1.0])
    repeated = np.repeat(features, counts, axis=0)
    w = np.linalg.solve(
        repeated.T @ repeated + 0.03125 * counts.mean() * np.eye(repeated.shape[1]),
        repeated.T @ np.repeat(y, counts),
    )
    gram = choice._kernel(x, x)
    np.testing.assert_allclose(gram @ choice._ridge(gram, counts, y), features @ w, atol=1e-12)


def test_four_distinct_action_pairs_without_ids_or_training_companions():
    y, counts, groups = choice.observations(toy(), 4)
    hidden = np.eye(4, dtype=np.float16)
    state = choice.fit(hidden, y, counts, groups)
    result = choice.predict(state, hidden)
    for key in ("matched", "direct"):
        np.testing.assert_array_equal(result[key] > 0, y)
    for key in choice.MODELS:
        singles = np.vstack([choice.predict(state, row[None])[key] for row in hidden])
        np.testing.assert_array_equal(singles, result[key])
        np.testing.assert_array_equal(choice.predict(state, hidden[::-1])[key], result[key][::-1])
    for name, array in choice.fit(hidden, y, counts, groups).items():
        np.testing.assert_array_equal(array, state[name])
    y[0, 1] = True
    with pytest.raises(ValueError, match="Unbalanced"):
        choice.fit(hidden, y, counts, groups)


def test_gating_preserves_shared_actions_and_signed_reversals():
    raw = np.array([[-1, 3, -8], [0, -3, 8], [2, 5, -8]], np.float64)
    ends = choice._endpoints(raw)
    np.testing.assert_array_equal(ends, [[3, 3], [0, 0], [8, -8]])
    for p in (0, 0.25, 0.5, 1):
        out = choice.mix(ends, np.full(3, p, np.float32))
        assert out.dtype == np.float32
        np.testing.assert_array_equal(out, [3, 0, 8 - p * 16])
    for p in (np.zeros(2), np.ones(3, int), np.full(3, np.nan), np.full(3, 1.01)):
        with pytest.raises(ValueError):
            choice.mix(ends, p)


def test_flat_inputs_and_tampered_readout_fail_closed():
    train = choice.observations(toy(), 4)
    with pytest.raises(ValueError, match="Constant"):
        choice.fit(np.ones((4, 4), np.float16), *train)
    x = np.eye(4, dtype=np.float16)
    state = choice.fit(x, *train)
    with pytest.raises(ValueError):
        choice.predict(state, x.astype(np.float32))
    with pytest.raises(ValueError):
        choice.predict(state | {"rule": np.zeros(1)}, x)
    state["weights"][0, 0] = np.nan
    with pytest.raises(ValueError):
        choice.predict(state, x)
