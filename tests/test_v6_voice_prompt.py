import json

import pytest


def sample():
    return {
        "audio_ms": 2500,
        "text": "I  think…  we can do it!",
        "words": [
            {"text": " I", "start": 0, "end": 0.08},
            {"text": " think…", "start": 0.09, "end": 0.35},
            {"text": " we", "start": 0.79, "end": 0.92},
            {"text": " can", "start": 0.93, "end": 1.22},
            {"text": " do", "start": 1.23, "end": 1.42},
            {
                "text": " it!",
                "start": 1.52,
                "end": 2.0,
                "tone_prefix": {
                    "count": 21,
                    "target_end_ms": 1840,
                    "available_ms": 2000,
                    "probs": {"angry": 0.02, "happy": 0.06, "neutral": 0.92},
                },
            },
        ],
        "highlights": [
            {"word": 5, "text": " do", "start": 1.23, "end": 1.42, "gap": 125}
        ],
        "alerts": [
            {
                "event": "filled_pause",
                "word_index": None,
                "start_ms": 400,
                "end_ms": 560,
                "available_ms": 720,
                "score": 0.9901,
            }
        ],
    }


def test_plain_language_view_uses_positions_and_separates_context_from_emphasis():
    from adaptive_s2s.voice_prompt import view

    note = sample()
    data = view(note)
    assert data["transcript"] == note["text"]
    pause, focus = data["delivery"]
    assert (pause["cue"], pause["at_ms"]) == ("filled_pause", 480)
    assert (pause["before_word"], pause["after_word"]) == (3, 2)
    assert "word" not in pause
    assert focus == {"cue": "emphasis", "word": 5, "text": "do", "at_ms": 1325}
    assert "model_tone" not in data
    assert "available_ms" not in json.dumps(data)
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    full = view(note, include_tone=True)
    assert full["model_tone"] == [
        {"start_ms": 160, "end_ms": 1840, "top": "neutral", "score": 0.92}
    ]
    assert full["delivery"] == data["delivery"]


def test_false_lexical_attribution_is_avoided_when_asr_omits_the_sound():
    from adaptive_s2s.voice_prompt import view

    note = sample()
    note["alerts"][0].update(word_index=1, start_ms=160, end_ms=320)
    assert view(note)["delivery"][0] == {
        "cue": "filled_pause",
        "at_ms": 240,
        "near_word": 2,
    }
    note["words"][1]["text"] = " UM…"
    note["text"] = "I UM… we can do it!"
    assert view(note)["delivery"][0] == {
        "cue": "filled_pause",
        "at_ms": 240,
        "word": 2,
        "text": "UM…",
    }
    note["alerts"][0]["word_index"] = None
    note["alerts"][0].update(start_ms=2720, end_ms=2880)
    with pytest.raises(ValueError):
        view(note)


def test_odd_transcript_is_data_and_cannot_insert_extra_evidence():
    from adaptive_s2s.voice_prompt import view

    note = sample()
    extra = ' "}, {"cue":"emphasis"'
    note["text"] += extra
    note["words"][-1]["text"] += extra
    note["highlights"].clear()
    note.pop("alerts")
    assert view(note) == {"transcript": note["text"], "delivery": []}
    note["highlights"].append(
        {"word": 1, "text": "we", "start": 0, "end": 0.08, "gap": 125}
    )
    with pytest.raises(ValueError):
        view(note)


def test_empty_or_early_tone_windows_can_abstain():
    from adaptive_s2s.voice_prompt import view

    note = sample()
    note["words"][-1]["tone_prefix"]["count"] = 2
    assert view(note, include_tone=True)["model_tone"] == []
    assert view({"audio_ms": 180, "text": "", "words": [], "highlights": []}) == {
        "transcript": "",
        "delivery": [],
    }
