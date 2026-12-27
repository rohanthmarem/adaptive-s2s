import numpy as np
import pytest

from scripts import v6_slue_eval as scoring


def panel():
    names = [
        "id1_x_002",
        "id1_x_001",
        "id1_y_003",
        "id1_y_004",
        "id2_a_001",
        "id2_b_002",
        "id3_c_001",
    ]
    texts = ["this!", "This", "", "next", "same", "same", "", ""][:7]
    labels = [
        "positive",
        "negative",
        "neutral",
        "mixed",
        "negative",
        "neutral",
        "disagreement",
    ]
    words = np.array([1, 1, 1, 2, 1, 1, 1], float)
    voice = np.array([3, 1, 2, -2, 2, 1, 1], float)
    return names, texts, labels, words, voice


def test_voice_swap_uses_id_order_before_any_mixed_label_exclusion():
    names, _, _, _, x = panel()
    np.testing.assert_array_equal(scoring.roll(names, x), [1, -2, 3, 2, 1, 2, 1])
    order = np.array([4, 5, 6, 3, 1, 0, 2])
    np.testing.assert_array_equal(
        scoring.roll([names[i] for i in order], x[order]), scoring.roll(names, x)[order]
    )


def test_pair_ties_half_vote_and_each_speaker_has_equal_weight():
    names, texts, labels, words, voice = panel()
    result = scoring.study(
        names,
        texts,
        labels,
        {"selected": voice, "words": words},
        [("selected", "words")],
        draws=256,
    )
    assert result["all"]["speakers"] == 2
    assert result["all"]["pairs"] == 4
    assert result["all"]["arms"]["selected"]["score"] == 0.5
    assert result["all"]["arms"]["words"]["score"] == 0.5
    assert result["all"]["comparisons"]["selected-words"]["delta"] == 0
    assert result["all"]["comparisons"]["selected-words"]["paired95"] == [-0.5, 0.5]
    assert result["opposite_labels"]["pairs"] == result["same_recording"]["pairs"] == 1
    assert result["same_recording"]["arms"]["selected"]["score"] == 1
    assert result["equal_ASR_words"]["pairs"] == 2
    assert result["positive_vs_neutral"]["pairs"] == 1
    assert result["negative_vs_neutral"]["pairs"] == 2
    assert result["adjacent_labels"]["pairs"] == 3
    assert result["words_score_gap_at_most_025"]["pairs"] == 4


def test_no_equal_words_from_empty_transcripts_and_fail_closed():
    names, texts, labels, words, voice = panel()
    raw = {"selected": voice, "words": words}
    score = scoring.study(names, [""] * len(texts), labels, raw, [], draws=40)
    assert score["equal_ASR_words"] == {"pairs": 0, "speakers": 0}
    with pytest.raises(ValueError):
        scoring.study(names, texts, ["other", *labels[1:]], raw, [])
    with pytest.raises(ValueError):
        scoring.study(names, texts, labels[:-1], raw, [])
    with pytest.raises(ValueError):
        scoring.study(
            names, texts, labels, raw | {"words": np.full(len(names), np.nan)}, []
        )


def test_forecasts_immutable_on_program_change(tmp_path):
    path = tmp_path / "seal.json"
    plan = {"x": "a"}
    scoring.ensure_sealed(path, plan, True)
    scoring.ensure_sealed(path, plan, False)
    with pytest.raises(ValueError):
        scoring.ensure_sealed(path, {"x": "b"}, False)
    with pytest.raises(ValueError):
        scoring.ensure_sealed(path, {"x": "b"}, True)
