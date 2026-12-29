import numpy as np
import pytest

from scripts import v6_native_code_data as source


def training():
    clips = [
        {"speaker": k, "delivery": d, "script_id": s}
        for k, s, d in [
            ("a", "z", "sad"),
            ("a", "z", "neutral"),
            ("b", "z", "neutral"),
            ("b", "z", "angry"),
            ("c", "y", "fearful"),
            ("c", "y", "neutral"),
        ]
    ]
    lang = {
        "text": np.array([[9], [9], [9], [9], [4], [4]], np.int32),
        "fixed_audio": np.array([[2], [2], [2], [2], [1], [1]], np.int32),
        "target": np.array([[9], [6], [6], [7], [3], [5]], np.int32),
        "pairs": np.array([[1, 0], [2, 3], [5, 4]], np.int64),
        "audio": np.ones((6, 16), np.int32),
    }
    return clips, lang


def test_distinct_cue_language_combinations_use_all_unordered_crossings():
    clips, lang = training()
    result = source.unique_pairs(clips, lang)
    assert set(result) == {"audio", "codes", "target", "pairs"}
    assert result["audio"].ravel().tolist() == [1, 1, 2, 2, 2]
    assert result["codes"].tolist() == [0, 4, 0, 2, 3]
    assert result["target"].ravel().tolist() == [5, 3, 6, 9, 7]
    assert result["pairs"].tolist() == [[0, 1], [2, 3], [2, 4], [3, 4]]
    for v in lang:
        lang[v] = lang[v][::-1]
    rev = source.unique_pairs(clips[::-1], lang)
    for k in result:
        np.testing.assert_array_equal(rev[k], result[k])


@pytest.mark.parametrize("field", ["target", "fixed_audio", "text"])
def test_inconsistent_prompts_or_targets_rejected(field):
    clips, lang = training()
    lang[field][2, 0] = 72
    with pytest.raises(ValueError):
        source.unique_pairs(clips, lang)


def test_different_cues_require_distinct_targets():
    clips, lang = training()
    lang["target"][0, 0] = 6
    with pytest.raises(ValueError):
        source.unique_pairs(clips, lang)


def test_single_code_or_missing_neutral_does_not_make_a_pair():
    clips, lang = training()
    clips[1]["delivery"] = clips[2]["delivery"] = "happy"
    with pytest.raises(ValueError):
        source.unique_pairs(clips, lang)


def held():
    _, lang = training()
    del lang["target"], lang["pairs"]
    lang["candidates"] = np.array(
        [[[21], [22], [23], [24], [25]]] * 4 + [[[31], [32], [33], [34], [35]]] * 2, np.int32
    )
    return lang


def test_held_inventory_has_no_clip_assignments_and_uses_constant_size():
    batch = held()
    bank, rows = source.unique_prompts(batch)
    assert set(bank) == {"audio", "text", "candidates"}
    assert rows.tolist() == [1, 1, 1, 1, 0, 0]
    assert bank["candidates"].shape == (2, 5, 1)
    np.testing.assert_array_equal(bank["audio"][rows], batch["fixed_audio"])
    np.testing.assert_array_equal(bank["candidates"][rows], batch["candidates"])
    other, _ = source.unique_prompts({k: v[[4, 0, 5]] for k, v in batch.items()})
    for k in bank:
        np.testing.assert_array_equal(other[k], bank[k])


@pytest.mark.parametrize("field", ["fixed_audio", "text", "candidates"])
def test_same_script_needs_consistent_prompt_and_reference_order(field):
    batch = held()
    batch[field][0, 0] = 99
    with pytest.raises(ValueError):
        source.unique_prompts(batch)


@pytest.mark.parametrize("field", ["target", "delivery", "pairs", "code", "id", "scores"])
def test_unapproved_held_fields_must_fail_closed(field):
    batch = held()
    with pytest.raises(ValueError):
        source.unique_prompts(batch | {field: np.zeros(6)})


def test_exact_plan_and_native_code_positions():
    cfg = source.protocol()
    assert cfg["training"]["parameters"] == 5 * 8 * 1024
    assert cfg["condition"]["markers"] == [248070, 248076, 248071]
