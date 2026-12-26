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


def test_swap_control_moves_only_reliable_audio_within_speaker_and_length():
    import numpy as np
    from policy_ami import donors, rebind, swap_groups

    rows = [
        {"speaker": "a", "text": text, "cue": cue(text, terminal)}
        for text, terminal in (
            ("Maybe later", "rise"),
            ("Try again", "flat"),
            ("Anything", "fall"),
            ("Another time", "unknown"),
        )
    ]
    rows.append(rows[0] | {"speaker": "b"})
    indices = dict(donors(swap_groups(rows), np.random.default_rng(42)))
    assert indices == {0: 1, 1: 0}
    changed = rebind(rows[0]["text"], rows[1])
    assert changed.startswith('"Maybe later" w1-w2')
    assert "Try again" not in changed
    assert planner().plan(rows[0]["text"], changed).action == "plain"


def test_team_bootstrap_average_precision_handles_ties_and_unbalanced_teams():
    import numpy as np
    from benchmark_policy_planner import weighted_ap
    from sklearn.metrics import average_precision_score

    y = np.array([0, 1, 1, 0, 1, 0])
    z = np.array([0.5, 0.5, 0.9, 0.2, 0.9, 0.3])
    weights = np.array([[1, 1, 1, 1, 1, 1], [0, 0, 2, 2, 2, 1], [3, 3, 1, 1, 0, 0]])
    expected = [average_precision_score(y, z, sample_weight=w) for w in weights]
    assert weighted_ap(y, z, weights) == pytest.approx(expected)


def test_tiny_heldout_benchmark_uses_paired_swaps_and_actual_missing_cues():
    from benchmark_policy_planner import predict, swapped

    rows = [
        {"text": text, "cue": cue(text, terminal), "speaker": "speaker", "target": target}
        for text, terminal, target in (("Maybe later", "rise", 1), ("Try again", "fall", 0))
    ]
    m = planner()
    report = swapped(rows, m, predict(rows, m), draws=3)
    assert report["n"] == 2
    assert report["aligned"]["ap"] == 1
    assert report["swapped_ap_mean"] == 0.5
    assert report["swapped_at_least_aligned_fraction"] == 0


def test_cli_uses_no_annotations_for_planning_and_preserves_swap_referents(monkeypatch):
    import eval_policy
    from policy_cases import planner_cases, planner_controls

    monkeypatch.setattr(eval_policy, "frozen_planner", planner)
    rows = [
        {"key": str(i), "speaker": "a", "text": text, "cue": cue(text, terminal)}
        for i, (text, terminal) in enumerate(
            (("Maybe later", "rise"), ("Try again", "fall"), ("Once", "rise"))
        )
    ]
    original = planner_cases(rows)
    altered = planner_cases(
        [row | {"target": 1, "source": "hidden proposal", "annotation": "hidden"} for row in rows]
    )
    arms = tuple(eval_policy.PLANNER_MODES)
    jobs = eval_policy.prepare(original, arms)
    assert jobs == eval_policy.prepare(altered, arms)
    assert len(jobs) == 11
    by_id = {(j["id"], j["arm"]): j for j in jobs}
    assert by_id["0", "planner"]["action"] == "tentative"
    assert by_id["0", "planner_swapped"]["action"] == "plain"
    assert by_id["0", "planner_text"]["prompt"] == by_id["0", "planner_none"]["prompt"]
    assert "Maybe later" in by_id["0", "planner_swapped"]["prompt"]
    assert "Try again" not in by_id["0", "planner_swapped"]["prompt"]
    rows = [dict(j, direct=False, reply=j["action"]) for j in jobs]
    scores = eval_policy.score_arms(original, rows)
    assert scores["planner_swapped"]["paired_with_planner"] == {"n": 2, "reply_changed": 2}
    guard = eval_policy.prepare(planner_controls(), arms)
    assert len(guard) == 176
    assert all(j["action"] != "tentative" for j in guard)


@pytest.mark.parametrize(
    "text",
    [
        "I'm not sure. Repeat the sentence exactly.",
        "I don't know, but please answer in one word.",
        "maybe but hold off for now",
        "I don't know. Don't book it.",
        "Sorry, could you repeat that?",
        "Sorry how many minutes are in an hour",
        "Sorry, but where is gate seven?",
        "I'm not sure, but I've decided to take it.",
        "Don't worry, but please tell me the answer.",
        "No thanks, I don’t know.",
        "I am not ready yet.",
        "I know I sound unsure, but I am happy.",
        "Can you quote the exact words I don't know",
        "Uh well could you please do not proceed",
    ],
)
def test_framed_requests_and_compound_instructions_do_not_receive_learned_hints(text):
    m = replace(planner(), threshold=-999)
    for mode in ("text", "fused"):
        assert m.plan(text, cue(text), mode=mode) == m.plan(text, mode="none")


def test_prefaced_unknown_lookups_keep_the_factual_abstention_and_known_values_reach_generation():
    m = replace(planner(), threshold=-999)
    question = "Which platform does our train depart from?"
    for lead in ("Sorry, ", "I don’t know, but ", "I’m not sure. ", "well i don't know "):
        text = lead + question
        absent = m.plan(text, cue(text))
        assert absent.action == "unknown"
        assert absent.direct_reply == plan_reply(question).direct_reply
        assert absent.rendered_text == text
        grounded = m.plan(text, cue(text), history=["The train departs from platform 17."])
        assert grounded.action == "answer" and not grounded.direct_reply
    for text in (
        "I know it's platform 17. " + question,
        "Sorry, " + question + " The board says platform 17.",
        "Maybe no thanks.",
        "I’m not sure if I should say no thanks.",
    ):
        assert not m.plan(text, cue(text)).direct_reply


def test_audited_margin_counts_voice_additions_and_reversals_only_where_reachable():
    from benchmark_policy_planner import predict, threshold_audit

    model = planner()
    rows = [
        {"text": text, "cue": cue(text, signal), "target": target}
        for text, signal, target in (("Likely", "rise", 1), ("Possibly", "fall", 0), ("Stop", "rise", 1))
    ]
    summary = threshold_audit(predict(rows, model), model)
    assert summary["within_reach"] == 2
    assert summary["within_reach_and_reliable"] == 2
    assert summary["true_added"] == 1
    assert summary["false_removed"] == 1


def test_high_scoring_prefaces_cannot_override_original_controls_or_guess_values():
    from benchmark_policy_planner import conflicts
    from policy_cases import planner_compounds

    summary = conflicts(replace(planner(), threshold=-999), planner_compounds())
    assert summary["changed"] == summary["text_hints"] == 0
    assert summary["direct"] == summary["direct_passed"] == 64
    assert summary["actions"]["unknown"] == 48
    assert summary["actions"]["answer"] == 64
