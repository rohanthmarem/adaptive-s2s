import io
import zipfile

import numpy as np
import pytest

from scripts import v6_lego as lego
from scripts import v6_lego_score as evaluation


def test_metadata_blinds_ratings_preserves_turn_and_normalizes_the_logged_result():
    row = [""] * 60
    row[0], row[2], row[3], row[16], row[20], row[47], row[54] = (
        "12",
        "SAME… Phrase!",
        "complete",
        "0",
        ".37",
        "18",
        "20061122/002/000.wav",
    )
    row[55] = "neutral"
    blank = lego.metadata(row)
    assert "neutral" not in repr(blank)
    row[55] = "angry"
    assert lego.metadata(row) == blank
    assert blank["turn"] == 18 and blank["asr"] == lego.hash_text("same phrase")
    row[3] = "no match"
    assert not lego.metadata(row)["asr"]
    with pytest.raises(ValueError):
        lego.metadata(row[:-1])


def test_empty_entries_are_not_ranked_or_used_as_audio_matches():
    target = [0, 1, 2, -1, 4]
    ids = np.arange(5)
    i, j = evaluation.ordered(ids, np.array(target))
    assert len(i) == 6 and 3 not in i and 3 not in j
    assert np.all(np.array(target)[i] < np.array(target)[j])


def metadata(call, turn, text="same", duration=1.0):
    return {
        "call": call,
        "turn": turn,
        "asr": text,
        "length": duration,
        "rms": 0.1,
        "low_asr_confidence": 0.0,
        "barge_in": 0.0,
    }


def test_equal_call_weighting_preserves_garbage_in_shift_but_never_in_scoring():
    meta = [
        metadata(1, 0),
        metadata(1, 1),
        metadata(1, 2),
        metadata(2, 0),
        metadata(2, 1),
        metadata(2, 2),
    ]
    ratings = ["neutral", "garbage", "angry", "neutral", "slightlyAngry", "angry"]
    true = np.array([1.0, 2.0, 3.0, 3.0, 2.0, 1.0])
    assert evaluation.shift(meta, true).tolist() == [3, 1, 2, 1, 3, 2]
    panels = evaluation.measure(
        meta, ratings, {"joint": true, "v5": np.ones(6)}, [("joint", "v5")], draws=100
    )
    assert panels["all"]["pairs"] == 4
    assert panels["all"]["calls"] == 2
    assert panels["all"]["arms"]["joint"]["score"] == 0.5
    assert panels["all"]["arms"]["v5"]["score"] == 0.5
    assert panels["adjacent_turns"]["pairs"] == 2
    assert panels["all"]["comparisons"]["joint-v5"]["wins"] == 1
    with pytest.raises(ValueError):
        evaluation.measure(
            meta, ratings[:-1], {"joint": true, "v5": np.ones(6)}, [("joint", "v5")]
        )


def test_asr_matching_requires_recognized_text_and_symmetric_lengths():
    meta = [
        metadata(1, 1, "", 0.8),
        metadata(1, 2, "", 1),
        metadata(1, 3, "same", 1),
        metadata(1, 4, "same", 1.25),
        metadata(1, 5, "same", 2),
    ]
    truth = ["neutral", "angry", "neutral", "angry", "angry"]
    curves = {"joint": np.arange(5, dtype=float), "v5": np.zeros(5)}
    result = evaluation.measure(meta, truth, curves, [("joint", "v5")], draws=100)
    assert result["equal_asr"]["pairs"] == 2
    assert result["equal_asr_within_25pct_duration"]["pairs"] == 1


def test_out_of_order_calls_or_duplicate_records_fail():
    with pytest.raises(ValueError):
        evaluation.shift([metadata(1, 1), metadata(1, 1)], np.array([3, 4]))


def test_bad_release_is_rejected_without_accessing_unverified_audio(tmp_path):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, mode="w") as archive:
        archive.writestr(lego.CSV, "arbitrary")
        with pytest.raises(ValueError):
            lego.interactions(archive, False)
