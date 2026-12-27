from dataclasses import replace

import pytest

from scripts.ears_protocol import Trial
from scripts.ears_voice_questions import ask, reorder


def trial(prompt, task="style_clip", row=0):
    opts = ("Neither", "The second clip", "The first clip")
    if task != "style_clip":
        opts = ("No.", "Yes.")
    return Trial("", row, task, prompt, opts, (str(row),))


@pytest.mark.parametrize(
    "prompt,feature,reverse",
    [
        ("Which sounds more unhappy?", "sad", False),
        ("Which is less happy?", "happy", True),
        ("The reading further from a plain voice?", "default", True),
        ("More of their normal voice, less of a whisper?", "whisper", True),
        ("The speaker is laughing more?", "laughing", False),
        ("Which sounds more puzzled?", "confused", False),
        ("Which part is more precisely pronounced?", "enunciated", False),
    ],
)
def test_compare_tracks_direction_without_reversing_a_tie(prompt, feature, reverse):
    question = ask(trial(prompt))
    assert question.feature == feature
    assert question.choice("same") == 0
    assert question.choice("first") == 2 - reverse
    assert question.choice("second") == 1 + reverse


@pytest.mark.parametrize(
    "prompt,kind,feature,reverse",
    [
        (
            "Sounds anything other than frightened or anxious?",
            "sounds_emotion",
            "fearful",
            True,
        ),
        (
            "Would it be wrong to describe the speaker as calm?",
            "sounds_emotion",
            "neutral",
            True,
        ),
        ("Would you describe the speaker as sad?", "sounds_emotion", "sad", False),
        (
            "Does the speaker talk fluently, without hesitating?",
            "hesitant",
            "hesitant",
            True,
        ),
        ("Do they sincerely mean it?", "sarcastic", "sarcastic", True),
        ("Is it ordinary speech, not a whisper?", "whispering", "whisper", True),
    ],
)
def test_binary_prompt_scope_and_inverted_order(prompt, kind, feature, reverse):
    question = ask(trial(prompt, kind))
    assert question.feature == feature
    assert question.choice("yes") == int(not reverse)
    assert question.choice("no") == int(reverse)


def test_unknown_prompt_or_option_rejected():
    q = trial("Unknown")
    with pytest.raises(ValueError):
        ask(q)
    with pytest.raises(ValueError):
        ask(replace(q, question="Which is sadder?", options=("First", "Unknown")))


def test_control_is_deranged_and_task_preserving():
    rows = [trial("happy", row=i) for i in range(12)] + [
        trial("sad", "sounds_emotion", i) for i in range(12)
    ]
    index = reorder(rows, 31)
    assert index == reorder(rows, 31)
    assert sorted(index) == list(range(24))
    for i, j in enumerate(index):
        assert rows[i].task == rows[j].task and rows[i].clips != rows[j].clips
    with pytest.raises(ValueError):
        reorder([rows[0]], 31)
