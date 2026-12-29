import numpy as np
import pytest

from scripts import v6_native_code_map as maps


def test_open_and_restricted_use_global_tie_order():
    z = np.zeros((3, 8, 8), np.float32)
    for i in range(8):
        z[:, i, i] = 8
    z[:, 1, 3] = 1
    z[:, 6, 2] = 1
    z[:, 7, 5] = 1
    assert maps.classify(z).tolist() == [3, 0, 4, 1, 0, 2, 0, 0]
    assert maps.classify(z, True).tolist() == [3, 1, 4, 1, 0, 2, 4, 2]
    z.fill(0)
    assert maps.classify(z, True).tolist() == [3] * 8
    assert maps.classify(z).tolist() == [3] * 8


def test_three_logits_averaged_before_class_decision():
    z = np.zeros((3, 1, 8), np.float32)
    z[:2, 0, 3] = 1
    z[2, 0, 4] = 4
    assert maps.classify(z).tolist() == [0]


@pytest.mark.parametrize("shape", [(0, 1, 8), (2, 8, 8), (3, 0, 8), (3, 2, 5), (3, 8)])
def test_missing_axes_rejected(shape):
    with pytest.raises(ValueError):
        maps.classify(np.zeros(shape, np.float32))


def test_no_history_receipt_requires_four_identical_empty_slices_only():
    z = np.zeros((3, 4, 4, 12, 8), np.float32)
    z[1, 1, 2, 4, 3] = 1
    names = ["self", "foreign", "empty", "repeated_current"]
    selected = maps.empty_logits(z, names, 12)
    assert selected.shape == (3, 12, 8)
    assert not selected.any()
    for value in [1, np.nan, np.inf]:
        z[0, 2, 2, 1, 0] = value
        with pytest.raises(ValueError):
            maps.empty_logits(z, names, 12)


def test_donors_wrap_within_script_in_anonymous_order():
    assert maps.permutation(np.array([2, 1, 2, 2, 1])).tolist() == [2, 4, 3, 0, 1]
    with pytest.raises(ValueError):
        maps.permutation(np.array([1, 1, 2]))


def test_join_uses_original_path_identity_and_order_digest():
    items = [{"path": p, "id": "id" + p, "speaker": "s" + p} for p in ["a", "b", "c"]]
    identity = maps.population(items)
    assert maps.match(items, ["c", "a"], identity).tolist() == [2, 0]
    for urls in (["d", "b"], ["c", "c"], []):
        with pytest.raises(ValueError):
            maps.match(items, urls, identity)
    with pytest.raises(ValueError):
        maps.match(items[::-1], ["c", "a"], identity)
