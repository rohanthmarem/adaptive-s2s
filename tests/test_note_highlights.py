import pytest

from adaptive_s2s.note_highlights import collect, positions


def trace():
    codes = [154, 120, 179, 150, 222, 180, 180, 241]
    starts = [0, 0.4, 0.8, 2.0, 2.4, 3.9, 4.25, 7.0]
    words = [
        {"text": word, "start": start, "end": start + 0.28, "focus_id": code}
        for word, start, code in zip(
            ["a", "quick", "check,", "really", "now.", "next", "step", "one"],
            starts,
            codes,
            strict=True,
        )
    ]
    return {
        "words": words,
        "audio_ms": 7600,
        "delay_ms": 160,
        "focus": {"available_ms": 7600},
    }


def test_local_peaks_remember_positions_and_abstain_on_tie_or_isolated_word():
    data = trace()
    choices = list(positions(data, 20))
    assert [row.index for row in choices] == [2, 4]
    assert choices[0].members == (0, 1, 2)
    assert [row.gap for row in choices] == [25, 72]
    output = collect(data, 20)
    assert output[0] == {
        "word": 3,
        "text": "check,",
        "start": 0.8,
        "end": 1.08,
        "gap": 25,
        "span": [1, 3],
        "available_ms": 7600,
    }
    assert collect(data, 25) == output[1:]
    assert collect(data, 72) == []


def test_exclude_single_score_and_last_unreleased_tick():
    data = trace()
    data["words"][1].pop("focus_id")
    data["words"][0].pop("focus_id")
    data["words"][-1]["start"] = 7.45
    data["words"][-1]["end"] = 7.55
    assert [v["word"] for v in collect(data, 0)] == [5]
    data["words"][4]["focus_id"] = 310
    with pytest.raises(ValueError):
        collect(data, 0)


def test_online_or_partial_scores_are_never_released_as_finished():
    data = trace()
    data["focus"]["available_ms"] = 1599
    with pytest.raises(ValueError):
        collect(data, 0)
    data = trace()
    for value in (True, -1, 1.2, 255):
        with pytest.raises(ValueError):
            collect(data, value)
