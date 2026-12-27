from dataclasses import asdict

import pytest

from scripts.ears_focus_data import Prompt
from scripts.ears_focus_decode import Decoder, ROLES
from scripts.ears_locator.replay import alternatives, binding
from scripts.ears_locator.scoring import complete, evaluate
from scripts.ears_locator.search import ARMS


def model():
    rule = {"intercept": -5., "coefficients": [0., 0., 0., 9.]}
    return {"models": dict.fromkeys(("text", "duration", "checked"), rule),
            "thresholds": dict.fromkeys(("phones", "text", "duration", "checked"), .80)}


def clip(words):
    return {"words": words, "samples": 16000, "spans": [(0., .15), (.2, .5), (.5, .9)],
            "trace": [[i / 100 for i in range(100)], [80.] * 100, [-20.] * 100],
            "gamma": [43, 65, 80], "acoustic": {"acoustic": [.1, .5, .6], "energy": [1., .1, .1]}}


def pronunciation(word):
    return tuple({"sew": "so", "sow": "so"}.get(word, word))


def test_preserves_original_fallback_and_all_donor_roles():
    q = Prompt("x", 1, "emphasis_clip", 'Was "sew" stressed?', ("First", "Second", "Neither"))
    pair = [clip(("he", "can", "sew")), clip(("he", "can", "sow"))]
    donors = [clip(("we", "can", "go"))] * 2
    current = {r: asdict(Decoder(q, donors if r == "shuffled" else pair).predict(r)) for r in ROLES}
    result = alternatives(q, pair, donors, current, model(), pronunciation)
    assert all(result["decisions"]["current"][r] == current[r] for r in ROLES)
    assert not all(result["intervals_ms"]["exact"])
    assert all(result["intervals_ms"]["phones"])
    assert result["intervals_ms"]["expand"] == result["intervals_ms"]["current"]
    assert all(result["decisions"][a]["shuffled"]["fallback"] for a in ARMS)
    with pytest.raises(ValueError, match="original role"):
        alternatives(q, pair, donors, {}, model(), pronunciation)


def test_overlapping_stress_options_are_not_claimed_as_complete():
    q = Prompt("x", 1, "stressed_word", "Which word?", ('"sew"', '"sow"'))
    parts = [clip(("he", "can", "sew"))]
    current = {r: asdict(Decoder(q, parts).predict(r)) for r in ROLES}
    variants = alternatives(q, parts, parts, current, model(), pronunciation)
    row = {"task": q.task, "options": 2, "truth": 0, "cluster": 0, **variants}
    assert not complete(row, "phones")
    results = evaluate([row, row | {"cluster": 1, "truth": 1}])
    for arm in ARMS:
        assert results["arms"][arm]["roles"]["primary"]["correct"] == 1
        assert results["arms"][arm]["coverage"]["named"] == 2
    assert results["arms"]["phones"]["coverage"]["overlapping_options"] == 2
    assert results["paired"]["checked_vs_current"]["delta_correct"] == 0


def test_absent_trace_prevents_checked_binding_and_missing_clip_keeps_all_arms():
    q = Prompt("x", 1, "stressed_word", "Which word?", ('"can"', '"sow"'))
    evidence = clip(("he", "can", "sew"))
    del evidence["trace"]
    choices = binding(q, [evidence], model(), pronunciation)
    assert not any(choices["checked"]) and all(choices["text"])
    assert all(spans == [None, None] for spans in binding(q, [], model(), pronunciation).values())
