import copy
import json

import numpy as np
import pytest

from scripts import v6_action_seed_data as data


def example():
    clips = []
    for who, script, code in [(1, 9, 4), (1, 9, 0), (2, 3, 0), (3, 3, 1), (2, 3, 1)]:
        clips.append(
            {
                "script_id": str(script),
                "delivery": data.seeds.AFFECTS[code],
                "audio_path": f"{who}_{script}_{code}",
                "speaker": str(who),
                "split": "val",
            }
        )
    rows = [
        {
            "corpus": "cremad",
            "path": c["audio_path"],
            "speaker": c["speaker"],
            "fold": 4,
            "id": f"key_{i}",
        }
        for i, c in enumerate(reversed(clips))
    ]
    return clips, rows, [r["id"] for r in rows]


def test_matches_on_audio_identity_and_preserves_anonymous_source_order():
    clips, rows, ids = example()
    selected = data.select(clips, rows, ids)
    assert selected.tolist() == [4, 3, 2, 1, 0]
    assert np.array_equal(data.select(clips, rows[::-1], ids), selected)
    assert np.array_equal(data.select(clips, rows, ids[::-1]), np.arange(5))
    assert selected.dtype == np.int64


@pytest.mark.parametrize(
    "bad",
    ["split", "empty", "clip", "actor", "channel", "repeat", "id", "fold", "missing", "foreign"],
)
def test_bad_join_rejected(bad):
    clips, rows, ids = example()
    if bad == "split":
        clips[1]["split"] = "test"
    if bad == "empty":
        clips = []
    if bad == "clip":
        clips[1] = clips[0]
    if bad == "actor":
        rows[0]["speaker"] = "train"
    if bad == "channel":
        rows[0]["corpus"] = "other"
    if bad == "repeat":
        rows.append(copy.deepcopy(rows[0]))
    if bad == "id":
        ids[-1] = ids[0]
    if bad == "fold":
        rows[0]["fold"] = 0
    if bad == "missing":
        rows.pop()
    if bad == "foreign":
        ids[1] = "different"
    with pytest.raises(ValueError):
        data.select(clips, rows, ids)


def test_sorted_prompt_rows_and_rolled_codes_preserve_script():
    clips, _, _ = example()
    scripts, codes = data.keys(clips)
    assert scripts.tolist() == [1, 1, 0, 0, 0]
    assert codes.tolist() == [4, 0, 0, 1, 1]
    order = data.roll(scripts)
    assert order.tolist() == [1, 0, 3, 4, 2]
    np.testing.assert_array_equal(scripts[order], scripts)
    assert sorted(order.tolist()) == list(range(len(order)))


@pytest.mark.parametrize(
    "wrong", [[], [0], [0, 1, 1], [0, 0, 2, 2], [1, 1, -1, -1], [[0], [0]], [0.0, 0.0]]
)
def test_reject_bad_donor_groups(wrong):
    with pytest.raises(ValueError):
        data.roll(np.asarray(wrong))


def test_tokens_derived_locally_but_only_numbers_travel():
    keys = data.initializers(lambda text: [3, 4] if text != "." else [1])
    assert keys.shape == (2, 5, 3, 8, 2) and keys.dtype == np.int64
    assert not set(keys[1].ravel()) & {1, 3, 4}
    public = data.settings()
    assert set(public) == {"study", "labels", "training", "backbone", "decoding", "rotate"}
    assert public["rotate"] == [1, 2, 3, 4, 0]
    assert public["labels"] == list(data.seeds.AFFECTS)
    for forbidden in ("units", "test_code", "test_bank", "target_reply", "Respond", "speaker"):
        assert forbidden not in json.dumps(public)


def test_two_splits_only(monkeypatch):
    seen = []
    monkeypatch.setattr(data.source, "source_language", lambda stamp, split: seen.append(split))
    with pytest.raises(ValueError):
        data.anonymous("test", {}, None, {})
    assert not seen


def test_perception_rejects_missing_language_rows_before_reading_data(monkeypatch):
    monkeypatch.setattr(
        data.source, "source_language", lambda *_: pytest.fail("read before inventory")
    )
    with pytest.raises(ValueError):
        data.anonymous("val", {"inputs": {"val": {"order": "wrong"}}}, {"clips": []}, {})
