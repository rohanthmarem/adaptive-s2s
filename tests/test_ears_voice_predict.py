import json
from dataclasses import replace

import numpy as np
import pytest

from scripts import ears_protocol as ep
from scripts import ears_voice_predict as p
from scripts.ears_voice_data import STYLES
from scripts.ears_voice_features import Cues
from scripts.ears_voice_fit import MOODS
from scripts.ears_voice_questions import Query


def one(style="default", mood="happy", **options):
    signal = p.Signal(
        style=np.eye(len(STYLES))[STYLES.index(style)],
        mood=np.eye(len(MOODS))[MOODS.index(mood)],
        loud=0.1,
        filler=0.02,
        cues=Cues(4, 5, 0, 0.92, 3),
    )
    return replace(signal, **options)


def test_paired_decision_propagates_tie_without_a_preferred_side():
    prompt = Query("confused", ("same", "second", "first"))
    a, b = one("confused"), one()
    assert p.decide("style_clip", prompt, [a, b]) == 2
    assert p.decide("style_clip", prompt, [b, a]) == 1
    assert p.decide("style_clip", prompt, [a, a]) == 0
    with pytest.raises(ValueError):
        p.decide("style_clip", prompt, [a])


@pytest.mark.parametrize(
    "kind,field,clip,expected",
    [
        ("whispering", "whisper", one("whisper"), "yes"),
        ("whispering", "whisper", one(cues=Cues(3, 1, 0.1, 0.07, 2)), "yes"),
        ("whispering", "whisper", one(), "no"),
        ("sounds_emotion", "sad", one(mood="happy"), "no"),
        ("sounds_emotion", "surprised", one(mood="surprised"), "yes"),
        ("hesitant", "hesitant", one(filler=0.9), "yes"),
        ("hesitant", "hesitant", one(cues=Cues(3, 4, 0.38, 0.9, 2)), "yes"),
        ("hesitant", "hesitant", one(filler=0.4), "no"),
        ("sarcastic", "sarcastic", one(cues=Cues(2, 3, 0.2, 0.7, 3)), "yes"),
        ("sarcastic", "sarcastic", one(), "no"),
    ],
)
def test_binary_decisions_follow_the_requested_property(kind, field, clip, expected):
    choices = ("no", "yes")
    assert choices[p.decide(kind, Query(field, choices), [clip])] == expected


@pytest.mark.parametrize(
    "kind,options,signal,target",
    [
        ("vocal_effort", ("loud", "normal"), one(loud=0.58), "loud"),
        ("speaking_rate", ("fast", "normal", "slow"), one(), "normal"),
        (
            "speaking_rate",
            ("fast", "normal", "slow"),
            one(cues=Cues(1.5, 5, 0, 0.8, 3)),
            "slow",
        ),
        (
            "speaking_rate",
            ("fast", "normal", "slow"),
            one(cues=Cues(6.1, 5, 0, 0.8, 3)),
            "fast",
        ),
        ("emotion", tuple(reversed(MOODS)), one(mood="disgusted"), "disgusted"),
        (
            "sarcasm",
            ("sarcastic", "sincere", "deadpan"),
            one(cues=Cues(4, 2, 0.2, 0.8, 2)),
            "deadpan",
        ),
        (
            "sarcasm",
            ("sarcastic", "sincere", "deadpan"),
            one(cues=Cues(3, 9, 0.2, 0.8, 2)),
            "sarcastic",
        ),
    ],
)
def test_direct_decisions_respect_option_permutation(kind, options, signal, target):
    assert options[p.decide(kind, Query(kind, options), [signal])] == target


def test_audio_derangement_keeps_query_and_positions_together(tmp_path):
    questions = [
        ep.Trial(
            "set",
            i,
            "style_clip",
            "Which is happier?",
            ("Same", "First", "Second"),
            (str(i),),
        )
        for i in range(2)
    ]
    pieces = [
        {"set": "set", "row": r, "position": j} for r in range(2) for j in range(2)
    ]
    bundles = p.bundle(questions, pieces, [one("happy"), one(), one(), one("happy")])
    predictions = p.predict(questions, bundles, [1, 0])
    path = tmp_path / "test.jsonl"
    p.write(path, questions, predictions)
    assert ep.parse(path.read_text().splitlines(), questions) == [2, 1]
    p.write(path, questions, predictions)
    with pytest.raises(ValueError):
        p.write(path, questions, [0, 0])
    with pytest.raises(ValueError):
        p.bundle(questions, pieces[::-1], [one()] * 4)
    with pytest.raises(ValueError):
        p.bundle(questions, pieces, [one()] * 3)
    assert all(
        set(json.loads(line)) == {"set", "row", "choice"}
        for line in path.read_text().splitlines()
    )


def test_stack_uses_only_available_event_heads_and_equal_style_weights():
    a = one("confused", filler=0.9)
    b = one("happy", filler=None)
    c = p.combine([a, b])
    assert c.filler == pytest.approx(0.9)
    np.testing.assert_allclose(c.style, (a.style + b.style) / 2)
    with pytest.raises(ValueError):
        p.combine([a, replace(b, cues=Cues(4, 1, 0.1, 0.9, 4))])
    with pytest.raises(ValueError):
        p.combine([replace(b, loud=float("nan"))])
