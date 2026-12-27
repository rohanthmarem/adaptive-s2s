import pytest

from scripts import v6_note_delivery as study


def fixture():
    rows = [
        {"start": 0, "end": 0.40, "text": "What", "focus_id": 100},
        {"start": 0.4, "end": 0.70, "text": "is", "focus_id": 20},
        {"start": 0.70, "end": 0.87, "text": "it", "focus_id": 180},
        {"start": 1.7, "end": 1.90, "text": "again", "focus_id": 77},
    ]
    return {
        "audio_ms": 2240,
        "delay_ms": 160,
        "focus": {"available_ms": 2240},
        "words": rows,
    }


def test_picks_one_in_the_called_phrase_and_keeps_the_same_controls():
    plan = study.select(fixture(), [2, 10, 20, 255], 79)
    assert plan == [{"acoustic": 2, "timing": 2, "length": 0, "rotated": 0}]
    assert not study.select(fixture(), [2, 10, 20, 255], 80)
    with pytest.raises(ValueError):
        study.select(fixture(), [255], 79)


def test_mark_at_end_belongs_to_next_word_and_extra_marks_count_toward_recall():
    spans = [(0, 0.4), (0.40, 0.70), (0.70, 0.87), (1.7, 1.9)]
    table = study.coverage(spans, [0, 2], [0.15, 0.40, 0.69, 0.70, 0.71, 0.87, 2.0])
    assert table == {"hits": 2, "near": 2, "covered": 3}
    assert study.coverage(spans, [1], [0.7, 0.72]) == {
        "hits": 0,
        "near": 1,
        "covered": 0,
    }
    assert study.coverage(spans, [], [0.7]) == {"hits": 0, "near": 0, "covered": 0}


def test_overlaps_never_count_one_mark_twice_toward_recall():
    assert study.coverage([(0, 0.4), (0.35, 0.7)], [0, 1], [0.37])["covered"] == 1


def test_rotation_is_local_and_preserves_singletons():
    assert study.rotate(fixture()) == [20, 180, 100, 77]
