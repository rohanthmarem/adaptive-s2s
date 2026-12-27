import io
import wave
from collections import Counter

import pytest

from scripts import v6_rav_ratings_data as data


def test_filename_and_response_have_independent_category_maps():
    meta = {
        "voice": "a06",
        "intensity": "strong",
        "emotion": "disgusted",
        "sentence": 0,
        "repetition": "2",
    }
    assert data.filename(meta) == "03-01-07-02-01-02-06.wav"
    assert (
        data.filename(meta | {"emotion": "surprised", "sentence": 1})
        == "03-01-08-02-02-02-06.wav"
    )
    with pytest.raises(ValueError):
        data.filename(meta | {"sentence": 2})


def test_select_from_accuracy_without_held_ratings():
    records = [
        (7, [7, 8, 1, 9], [1, 0, 0, 0]),
        (1, [8, 7, 8, 8], [1, 0, 1, 1]),
        (4, [1, 2, 3, 9], [1, 1, 0, 0]),
    ]
    chosen = data.coding(records)
    assert chosen["order"] == "supplementary_caption"
    assert chosen["rule"] == "exact_or_neutral_calm"
    assert chosen["mismatches"] == 0
    assert data.encode([1, 2, 3, 4, 5, 6, 7, 8, 9], chosen) == [
        4,
        6,
        3,
        5,
        0,
        2,
        7,
        1,
        None,
    ]
    assert data.errors(chosen, [(7, [7, 8], [0, 1])]) == 2
    with pytest.raises(ValueError, match="ambiguous"):
        data.coding([records[-1]])


def test_legacy_names_cannot_bias_choice():
    records = [
        (7, [7, 8, 1, 9], [0, 1, 0, 0]),
        (1, [8, 7, 8, 8], [0, 1, 0, 0]),
        (4, [1, 2, 3, 9], [1, 0, 0, 0]),
    ]
    chosen = data.coding(records)
    assert chosen["order"] == "filename" and chosen["rule"] == "exact"
    assert data.errors(chosen, records) == 0
    with pytest.raises(ValueError, match="response"):
        data.encode([10], chosen)


def test_named_votes_exclude_none_without_fabricating_observations():
    value = data.mass([None, 6, None, 4, 4])
    assert value == pytest.approx([0, 0, 0, 0, 2 / 3, 0, 1 / 3, 0])
    assert data.mass([None] * 2) is None


def test_assessment_rejects_duplicate_rows_and_bad_scalar():
    with pytest.raises(ValueError, match="Duplicate"):
        data.unique([("same", 1), ("same", 1)])
    with pytest.raises(ValueError, match="rating"):
        data.ordinal("1.5", 1, 9)
    assert data.ordinal("2.0", 1, 9) == 2
    assert Counter(data.unique([("a", 2), ("b", 1)]).values()) == Counter([2, 1])


def test_pcm_compares_samples_instead_of_container():
    original = b"\x11\x00\x20\x01" * 512
    target = io.BytesIO()
    with wave.open(target, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(48000)
        f.writeframes(original)
    assert data.pcm(target.getvalue()) == original
    with pytest.raises(ValueError):
        data.pcm(target.getvalue()[:-8])


@pytest.mark.parametrize("different", [False, True])
def test_stereo_requires_duplicate_pcm_channels(different):
    target = io.BytesIO()
    with wave.open(target, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(48000)
        f.writeframes(b"\xff\x80\xff\x80\x11\x00\x11" + bytes([int(different)]))
    if different:
        with pytest.raises(ValueError, match="channels"):
            data.pcm(target.getvalue())
    else:
        assert data.pcm(target.getvalue()) == b"\xff\x80\x11\x00"
