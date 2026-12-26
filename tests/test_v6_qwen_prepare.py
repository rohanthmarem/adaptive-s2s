import numpy as np
import pytest

from scripts.v6_qwen_prepare import encode_rows


def row(key, target=...):
    fields = {
        "id": key,
        "role": "g",
        "speaker": "hidden",
        "text": "right",
        "frames": 2300,
    }
    if target is not ...:
        fields["target"] = target
    return fields


def render(message, slots):
    assert message == "Giver\nright"
    return [4] + ([248070] + [248076] * slots + [248071] if slots else []) + [8]


def test_only_scorable_training_inputs_have_labels_and_paired_offsets():
    values = np.arange(6 * 324, dtype="f").reshape(6, 324)
    data = encode_rows(
        "train",
        [row("a", 0), row("b", None), row("c", 1)],
        values,
        np.array([2, 3, 1]),
        render,
    )
    np.testing.assert_array_equal(data["values"], values[[0, 1, 5]])
    np.testing.assert_array_equal(data["pairs"], [[1, 0]])
    np.testing.assert_array_equal(data["labels"], [0, 1])
    np.testing.assert_array_equal(data["lengths"], [2, 1])
    np.testing.assert_array_equal(data["audio_ids"][0], render("Giver\nright", 2))
    assert data["audio_ids"][1, -1] == 248044
    assert set(data) == {
        "values",
        "lengths",
        "pairs",
        "labels",
        "audio_ids",
        "text_ids",
    }


@pytest.mark.parametrize("part", ["dev", "test"])
def test_all_blinded_inputs_retained_without_identifiers_or_outcomes(part):
    x = np.zeros((3, 324), dtype="f")
    lengths = np.array([2, 1])
    data = encode_rows(part, [row("b"), row("c")], x, lengths, render)
    assert set(data) == {"values", "lengths", "audio_ids", "text_ids"}
    np.testing.assert_array_equal(data["text_ids"], [[4, 8], [4, 8]])
    for key in ("target", "next_reply", "act"):
        with pytest.raises(ValueError, match="blinded"):
            encode_rows(part, [row("a"), {**row("x"), key: None}], x, lengths, render)
    with pytest.raises(ValueError, match="chunks"):
        encode_rows(part, [row("a"), row("b")], x[:-1], lengths, render)
    with pytest.raises(ValueError, match="slots"):
        encode_rows(part, [row("a"), row("b")], x, lengths, lambda text, n: [9])
