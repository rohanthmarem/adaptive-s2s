import pytest

from inkling_duplex.turns import TurnTaker, TurnSettings


def reject(*args):
    raise AssertionError("Fixed or smart endpoint overrode the learned deadline")


def timeline(words, deadline, *, voice="", playing=False, speculate=True):
    taker = TurnTaker(
        TurnSettings(end_silence_s=0.224, max_silence_s=3.04, speculate=speculate),
        lambda *_: voice,
        reject,
        deadline=deadline,
    )
    events = []
    for i, p in enumerate(words, 1):
        events.extend((i, e.kind) for e in taker.step(i * 0.032, p, 0.032, playing))
    return events


def test_prepares_once_cancels_on_return_and_releases_at_exact_deadline():
    words = [1] * 12 + [0] * 10 + [1] * 8 + [0] * 94

    def callback(voice_end, now):
        return round(voice_end + 0.608, 3)

    assert timeline(words, callback) == [
        (19, "candidate"),
        (37, "candidate"),
        (49, "endpoint"),
    ]
    assert timeline(words, callback, speculate=False) == [(49, "endpoint")]
    assert timeline(words, lambda t, u: round(t + 0.224, 3)) == [
        (19, "endpoint"),
        (37, "endpoint"),
    ]


def test_ignores_brief_barge_and_does_not_wait_forever_after_tiny_resumption():
    assert timeline(
        [1] * 4 + [0] * 31, lambda t, u: t + 0.352, voice="yeah", playing=True
    ) == [(11, "candidate"), (15, "turn_ignored")]
    assert timeline([1] * 4 + [0] * 9 + [1] + [0] * 97, lambda t, u: None) == [
        (109, "endpoint")
    ]


def test_invalid_clock_and_conflicting_authorities_rejected():
    candidates = [1] * 8 + [0] * 97
    for value in [float("nan"), float("inf"), -0.5]:
        with pytest.raises(ValueError):
            timeline(candidates, lambda t, u: value)
    with pytest.raises(ValueError):
        TurnTaker(TurnSettings(), reject, reject, deadline=reject, floor=reject)
