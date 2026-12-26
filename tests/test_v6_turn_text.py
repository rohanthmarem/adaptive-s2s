import numpy as np
import pytest

from scripts import v6_turn_text as turn


def test_masked_normalized_pooling_ignores_unused_positions():
    h = np.array([[[0., 0.], [6., 8.], [11., 40.]]], dtype=np.float32)
    out = turn.pool(h, np.array([[1, 1, 0]]))
    assert out.shape == (2,)
    np.testing.assert_allclose(out, [.6, .8])
    for bad in (np.zeros((1, 3)), np.ones((2, 3))):
        with pytest.raises(ValueError):
            turn.pool(h, bad)


def test_role_and_history_inputs_do_not_read_targets_or_identity():
    record = {"role": "g", "text": "okay", "speaker": "hidden", "target": 1}
    history = {"self": {"silence": 3, "text": "the north"},
               "partner": {"silence": 1, "text": "right"}, "act": "excluded"}
    first, second = turn.prompts(record, history)
    assert first.endswith("okay") and "north" not in first
    assert second.index("north") < second.index("right") < second.index("okay")
    assert turn.prompts(record | {"target": None, "speaker": "other"}, history) == (first, second)
    assert turn.prompts(record | {"role": "f"}, history) != (first, second)
    assert first == turn.prompts(record, history | {"partner": {"text": "changed", "silence": 1}})[0]


def test_wrong_split_and_changed_subject_order_are_rejected():
    with pytest.raises(ValueError):
        turn.inventory("test")
    with pytest.raises(ValueError):
        turn.check_rows([{"id": "a"}, {"id": "b"}], {"ids": ["b", "a"], "histories": [{}, {}]}, 2)


def test_computation_reuses_identical_text_only():
    seen = []

    def embed(text):
        seen.append(text)
        return np.full(384, len(seen))

    encoded = turn.embed_batch([("a", "b"), ("a", "c"), ("b", "c")], embed)
    assert len(seen) == 3
    assert encoded.shape == (3, 2, 384)
    np.testing.assert_array_equal(encoded[:, :, 0], [[1, 2], [1, 3], [2, 3]])
