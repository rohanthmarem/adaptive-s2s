import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from inkling_duplex.policy import plan_reply
from inkling_duplex.policy_planner import LinearScore, ReplyPlanner

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from policy_ami import block_templates, owner_sets
from policy_cases import controls


def planner():
    return ReplyPlanner(
        text=LinearScore(-1.0, {"word:possibly": 1.25}),
        voice=LinearScore(0.0, {"terminal:rise": 2.0, "terminal:fall": -2.0}),
        threshold=0.0,
        strength=1.0,
    )


def cue(text, terminal="rise"):
    return json.dumps(text) + f" w1 terminal={terminal} length=usual rate=stable evidence=good"


def test_the_same_words_can_gain_or_lose_a_soft_hint_but_never_a_direct_response():
    m = planner()
    for text in ("Possibly next week", "We should see"):
        up = m.plan(text, cue(text))
        down = m.plan(text, cue(text, "fall"))
        assert up.action == "tentative"
        assert down.action == "plain"
        assert not up.direct_reply and not down.direct_reply
        assert down.rendered_text == text
        assert up.rendered_text.startswith(text + " [")
        assert m.plan(text, cue(text), mode="none") == down
        assert m.plan(text, cue(text), mode="text") == m.plan(text)
    assert m.plan("Possibly next week").action == "tentative"
    assert m.plan("We should see").action == "plain"
    assert replace(m, strength=0).plan("Maybe", cue("Maybe")) == m.plan("Maybe")


@pytest.mark.parametrize("evidence", ["missing", "overlap", "noisy"])
def test_bad_or_unbound_acoustics_reuse_the_text_score_exactly(evidence):
    m = planner()
    text = "We should see"
    baseline = m.plan(text)
    assert m.plan(text, cue(text).replace("good", evidence)) == baseline
    assert m.plan(text, cue("Someone else")) == baseline
    assert m.plan(text, cue(text), span=SimpleNamespace(evidence=evidence)) == baseline
    assert m.plan(text, cue(text).replace("usual", "unrecognized")) == baseline
    assert m.plan(text, cue(text).replace("rate=stable", "")) == baseline
    assert m.plan(text, cue(text) + " terminal=fall") == baseline


def test_arbitrarily_strong_evidence_cannot_override_a_content_guard():
    m = replace(planner(), threshold=-999)
    for case in controls():
        history = [msg for _, msg in case.history]
        expected = plan_reply(case.text, history=history)
        assert expected.action != "plain"
        for mode in ("fused", "text", "none"):
            assert m.plan(case.text, cue(case.text), history=history, mode=mode) == expected
    for text in ("", "I'm not angry.", "I am really excited!", "I feel relieved."):
        assert m.plan(text, cue(text)) == plan_reply(text)
    with pytest.raises(ValueError):
        m.plan("hello", mode="unsupported")


def test_templates_hold_out_both_sides_of_an_exchange_and_lexical_variants():
    train = [
        {"text": "Yeah, I will take Monday", "source": "Would you prefer Tuesday?"},
        {"text": "I do not mind", "source": "Next Thursday?"},
        {"text": "I had a chance to read it", "source": "How does that seem?"},
    ]
    rows = [
        {"text": "Oh yes, we will take Friday!", "source": "Which day?"},
        {"text": "I don't mind", "source": "Some other proposal."},
        {"text": "Interesting", "source": "Would you prefer Friday?"},
        {"text": "Between us we had a chance to practice", "source": "The test?"},
        {"text": "Something else", "source": ""},
        {"text": "Possibly next week", "source": "When is best?"},
    ]
    assert block_templates(train, rows) == rows[-1:]


def test_speaker_and_team_leaks_are_rejected():
    a = {"team": "t1", "meeting": "m1", "speakers": {"A": "same"}, "split": "train"}
    b = {"team": "t2", "meeting": "m2", "speakers": {"B": "same"}, "split": "test"}
    with pytest.raises(ValueError, match="speaker"):
        owner_sets([a, b])
    with pytest.raises(ValueError, match="team"):
        owner_sets([a, b | {"team": "t1"}])


def test_artifact_rejects_impossible_operating_points(tmp_path):
    from dataclasses import asdict

    path = tmp_path / "weights.json"
    fixture = asdict(planner())
    path.write_text(json.dumps(fixture))
    assert ReplyPlanner.from_file(path) == planner()
    for patch in [
        {"strength": -0.1},
        {"threshold": float("nan")},
        {"text": {"weights": {}, "bias": float("inf")}},
    ]:
        path.write_text(json.dumps(fixture | patch))
        with pytest.raises(ValueError):
            ReplyPlanner.from_file(path)


def test_missing_unknown_and_non_delivery_tags_cannot_move_the_model():
    text = "We should see"
    m = planner()
    unknown = cue(text, "unknown")
    assert m.score(text, unknown) == m.score(text)
    tags = " tone=neutral hesitation=high urgency=high uncertain=likely"
    assert m.score(text, cue(text) + tags) == m.score(text, cue(text))


def test_tied_observations_at_the_false_positive_budget_stay_silent():
    import numpy as np
    from train_policy_planner import operating_point, train

    y = np.array([0, 0, 0, 0, 0, 1])
    z = np.array([1, 1, 0, -1, -2, 8])
    assert list(z >= operating_point(y, z, budget=0.2)) == [False] * 5 + [True]
    with pytest.raises(ValueError, match="train"):
        train([{"split": "test"}])


def test_compact_model_agrees_with_known_fixed_probe_scores():
    from inkling_duplex.policy_planner import text_features, voice_features

    text = "Possibly next week"
    m = planner()
    assert m.text(text_features(text)) == 0.25
    assert m.voice(voice_features(text, cue(text))) == 2.0
    assert m.score(text, cue(text)) == 2.25
    assert m.score(text, cue(text, "fall")) == -1.75
