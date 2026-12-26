import numpy as np
import pytest

from scripts.v6_dialogue_pack import make_inputs, move_prompt


def context(text):
    return {"partner": {"text": text + " back", "silence": 11}, "self": {"text": text, "silence": 8}}


def render(text, count):
    return [2, len(text), *([248076] * count), 5]


def dataset():
    rows = [{"id": str(i), "role": "f", "speaker": "c", "text": "right", "frames": 1120 + i}
            for i in range(3)]
    prior = [context("first"), context("middle"), context("ending")]
    x = np.arange(6 * 324, dtype=np.float32).reshape(6, 324)
    return rows, prior, x, np.array([1, 2, 3])


def test_development_swaps_the_audio_not_the_instruction_or_context():
    rows, prior, x, lengths = dataset()
    pack = make_inputs("dev", rows, prior, x, lengths, render, np.array([1, 2, 0]))
    assert set(pack) == {"values", "lengths", "text_ids", "audio_ids", "no_prior", "swapped", "donor"}
    np.testing.assert_array_equal(pack["audio_ids"][:, :2], pack["swapped"][:, :2])
    np.testing.assert_array_equal((pack["swapped"] == 248076).sum(1), [2, 3, 1])
    assert len(np.unique(pack["no_prior"][:, 1])) == 1
    assert "first" in move_prompt(rows[0], prior[0])
    assert "first" not in move_prompt(rows[0], None)


def test_open_training_retains_other_only_as_the_third_choice():
    rows, prior, x, lengths = dataset()
    for r, label in zip(rows, (1, 0, None), strict=True):
        r["target"] = label
    pack = make_inputs("train", rows, prior, x, lengths, render)
    assert pack["classes"].tolist() == [0, 1, 2]
    assert pack["pairs"].tolist() == [[0, 1]]
    with pytest.raises(ValueError):
        make_inputs("dev", rows, prior, x, lengths, render, np.array([1, 2, 0]))


def test_no_test_or_malformed_permutation_is_permitted():
    rows, prior, x, lengths = dataset()
    with pytest.raises(ValueError):
        make_inputs("test", rows, prior, x, lengths, render)
    with pytest.raises(ValueError):
        make_inputs("dev", rows, prior, x, lengths, render, np.array([2, 2, 0]))
    rows[1]["text"] = "no"
    with pytest.raises(ValueError):
        make_inputs("dev", rows, prior, x, lengths, render, np.array([1, 2, 0]))
