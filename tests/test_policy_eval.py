import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import httpx
import numpy as np
import pytest

from inkling_duplex.llm import (
    END,
    RANKING_GUIDANCE,
    VOICE_PERSONA,
    Inkling,
    Turn,
    render_prompt,
)
from inkling_duplex.policy import POLICY_GUIDANCE

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from eval_policy import (
    ARMS,
    SPEECH_ARMS,
    generate,
    local_server_url,
    prepare,
    replay,
    request,
    score_arms,
    without_affect,
)
from policy_cases import (
    Case,
    RecordedSpan,
    canary,
    controls,
    group_cases,
    phase5_cases,
    speech_cases,
    swap_cues,
)
from policy_metrics import (
    check_reply,
    hint_scores,
    paired_effect,
    response_scores,
    speech_hint_scores,
)
from train_policy import clustered_delta, read_cues, tune, within_speaker_shuffle

from inkling_duplex.policy_acoustics import TONE_ACTION


def meeting():
    text = "After lunch works."
    history = (("assistant", "Should we meet after lunch?"),)
    start = f"{json.dumps(text)} w1-w3 terminal=flat "
    return [
        Case("s1", "g1", "firm", "confirm_soft", history, text, start + "tone=neutral evidence=good"),
        Case("s2", "g1", "hesitant", "clarify", history, text, start + "hesitation=high evidence=good"),
    ]


def test_metadata_is_never_rendered_into_an_utterance():
    original = [replace(c, span=RecordedSpan("good", {}, 0, 0)) for c in meeting()]
    changed = [
        replace(
            c,
            example_id=f"other{i}",
            group_id="hidden_group",
            condition="hidden",
            allowed_action="hidden",
            check="hidden",
            expected="hidden",
        )
        for i, c in enumerate(original)
    ]
    for a, b in zip(prepare(original, ARMS), prepare(changed, ARMS), strict=True):
        assert a["id"] != b["id"]
        assert a | {"id": b["id"]} == b
        assert "hidden" not in b["prompt"]


def test_recording_swaps_move_only_cues_and_avoid_bad_measurement_sources(tmp_path):
    training = {"id": "train", "source": "oof_fold0", "fold": 0, "speaker": "train"}
    (tmp_path / "oof_train_cues.jsonl").write_text(json.dumps(training))
    text = "The dog came back."
    neutral = {
        "id": "one",
        "source": "main_unseen_test",
        "fold": -1,
        "speaker": "unseen",
        "sentence_code": "t1",
        "corpus": "cremad",
        "modal_human_prob": 0.8,
        "modal_human_label": "neutral",
        "text": text,
        "cue_suffix": json.dumps(text) + " w1-w4 tone=angry evidence=good",
        "evidence": "good",
        "affect_probs": {t: float(t == "neutral") for t in TONE_ACTION},
        "valence": 0,
        "arousal": 0,
    }
    angry = neutral | {
        "id": "two",
        "modal_human_label": "angry",
        "affect_probs": {t: float(t == "angry") for t in TONE_ACTION},
    }
    boundary = neutral | {"id": "three", "modal_human_prob": 0.5}
    heldout = tmp_path / "test_cues.jsonl"
    heldout.write_text("\n".join(json.dumps(x) for x in (neutral, angry, boundary)))
    cases = speech_cases(tmp_path)
    assert len(cases) == 2
    jobs = prepare(cases, SPEECH_ARMS)
    by_id = {(j["arm"], j["id"]): j for j in jobs}
    assert by_id["policy", "one"]["action"] == "validate"
    assert by_id["calibrated", "one"]["action"] == "plain"
    assert by_id["calibrated_swapped", "one"]["prompt"] == by_id["calibrated", "two"]["prompt"]
    assert by_id["calibrated_swapped", "two"]["prompt"] == by_id["calibrated", "one"]["prompt"]
    assert by_id["missing", "one"]["prompt"] == by_id["missing", "two"]["prompt"]
    assert all("unseen" not in j["prompt"] for j in jobs)
    hints = speech_hint_scores(cases, jobs)
    assert hints["neutral_style_hints"] == {"policy": 1, "calibrated": 0}
    replies = {"one": "I see.", "two": "I hear you."}
    actual = response_scores(cases, replies)["sympathy_or_reassurance_regex"]
    assert actual["within_speaker_sentence_negative_minus_neutral"]["estimate"] == 1
    with pytest.raises(ValueError, match="original acoustic"):
        prepare(meeting(), ["calibrated"])
    heldout.write_text(json.dumps(neutral | {"speaker": "train"}))
    with pytest.raises(ValueError, match="overlap"):
        speech_cases(tmp_path)
    heldout.write_text(json.dumps(neutral | {"text": "Unrelated."}))
    with pytest.raises(ValueError, match="transcript"):
        speech_cases(tmp_path)


def test_exact_live_raw_template_and_compact_history():
    first, second = meeting()
    raw = request(first.history, first.text, first.cue, "raw")
    turns = [Turn(*first.history[0]), Turn("user", first.text, cue_suffix=first.cue)]
    assert raw.prompt == render_prompt(VOICE_PERSONA + RANKING_GUIDANCE, turns)
    guarded = request(first.history, first.text, first.cue, "guarded")
    assert guarded.prompt == raw.prompt
    assert request(second.history, second.text, second.cue, "guarded").direct_reply
    compact = request((("assistant", "Sample <|content_text|>"),), first.text, first.cue, "policy")
    assert "Sample < |content_text|>" in compact.prompt
    assert POLICY_GUIDANCE in compact.prompt and RANKING_GUIDANCE not in compact.prompt
    assert first.cue not in compact.prompt


def test_grouping_requires_identical_words_and_history():
    a, b = meeting()
    for other in (a, replace(b, text="Different"), replace(b, history=())):
        with pytest.raises(ValueError):
            group_cases([a, other])
    assert list(swap_cues([a])) == []
    swapped = list(swap_cues([a, b]))
    assert swapped == [replace(a, cue=b.cue), replace(b, cue=a.cue)]
    assert canary([a, b], {a.text}) == []


def test_masking_never_removes_words_and_missing_drops_all_cue_information():
    text = 'The screen says "tone=happy" ; valence=neg'
    prefix = json.dumps(text)
    cue = prefix + " w1 tone=angry evidence=good ; w2 arousal=high valence=pos hesitation=high evidence=good"
    assert without_affect(cue) == prefix + " w1 evidence=good ; w2 hesitation=high evidence=good"
    a, b = meeting()
    for arm in ("missing", "raw_missing", "text"):
        assert request(a.history, a.text, a.cue, arm) == request(b.history, b.text, b.cue, arm)


def test_all_off_diagonal_controls_preserve_the_matched_group():
    a, b = meeting()
    c = replace(a, example_id="s3", condition="firm")
    result = hint_scores([a, b, c], {"s1": "accept", "s2": "clarify", "s3": "accept"})
    assert result["same_words"]["matched"] == 1
    assert result["same_words"]["swapped"] == pytest.approx(1 / 3)
    assert result["same_words"]["delta"]["estimate"] == pytest.approx(2 / 3)
    assert result["same_words"]["groups"] == 1


def test_data_builder_does_not_trigger_unrequested_audio_processing(tmp_path):
    with pytest.raises(FileNotFoundError, match="sbc_ami_pools"):
        phase5_cases(tmp_path)
    assert not list(tmp_path.iterdir())


def test_replay_reports_scorer_drift_and_changes_only_the_guarded_turn(tmp_path):
    path = tmp_path / "old_results.jsonl"
    source = {
        "id": "first",
        "group_id": "ev_h01",
        "condition": "firm",
        "allowed_action": "confirm_soft",
        "cue_suffix": '"Friday works" w1-w2 evidence=good',
        "reply": "Friday it is.",
        "prompt_family": "same",
        "action_hit": False,
    }
    hesitant = source | {
        "id": "second",
        "condition": "hesitant",
        "allowed_action": "clarify",
        "cue_suffix": '"Friday works" w1-w2 hesitation=high evidence=good',
    }
    path.write_text(json.dumps(source) + "\n" + json.dumps(hesitant))
    result, changes = replay(path)
    assert result["unchanged"] == 1 and len(changes) == 1
    assert changes[0]["id"] == "second" and changes[0]["new"].endswith("?")
    assert result["original_action_regex"]["changed_by_rescoring"] == ["first"]
    assert result["cached"]["legacy_action_regex"]["all"]["hits"] == 1
    assert result["guarded"]["legacy_action_regex"]["all"]["hits"] == 2
    path.write_text(json.dumps(source) + "\n" + json.dumps(held := hesitant | {"prompt_family": "leak"}))
    with pytest.raises(ValueError, match="Counterfactual prompt"):
        replay(path)
    path.write_text(json.dumps(held | {"cue_suffix": '"Saturday" evidence=good'}))
    with pytest.raises(ValueError, match="mismatched"):
        replay(path)


def test_request_deduplication_resume_model_keys_and_stream_termination(tmp_path):
    cases = meeting()
    jobs = prepare(cases, ("raw", "guarded", "policy", "swapped", "missing"))
    decoded = []

    def handler(req):
        body = json.loads(req.content)
        if req.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [100]})
        assert req.url.path == "/completion"
        assert body["stream"] and body["temperature"] == 0 and body["n_predict"] == 25
        assert body["lora"] == [{"id": 0, "scale": 1}]
        decoded.append(body["prompt"])
        pieces = ["Okay.", END, "Should never be read."]
        return httpx.Response(
            200, text="".join("data: " + json.dumps({"content": s}) + "\n\n" for s in pieces)
        )

    config = {"model_id": "frozen", "max_tokens": 25, "lora": [{"id": 0, "scale": 1}]}
    llm = Inkling(temperature=0, max_tokens=25, lora=config["lora"])
    llm.client.close()
    with httpx.Client(transport=httpx.MockTransport(handler)) as mock:
        llm.client = mock
        result = generate(llm, jobs, config, tmp_path)
        assert len(decoded) == len(set(decoded)) == 4
        assert all(row["reply"] == "Okay." for row in result if not row["direct"])
        assert generate(llm, jobs, config, tmp_path) == result
        assert len(decoded) == 4
        generate(llm, jobs, config | {"model_id": "replacement"}, tmp_path)
        assert len(decoded) == 8
    summary = score_arms(cases, result)
    assert summary["raw"]["legacy_action_regex"]["all"]["hits"] == 1
    assert summary["policy"]["minus_raw"]["legacy_action_regex"]["improved"] == 1
    assert summary["swapped"]["legacy_action_regex"]["all"]["hits"] == 0
    assert summary["missing"]["direct"] == 0
    for broken in (result[1:], [*result, result[0]]):
        with pytest.raises(ValueError):
            score_arms(cases, broken)


@pytest.mark.parametrize(
    "value",
    [
        "https://api.test:443",
        "http://127.0.0.1:65536",
        "http://127.0.0.1:0",
        "http://127.0.0.1:8080/path",
        "http://localhost:8080@untrusted.test",
        "http://0.0.0.0:8800",
    ],
)
def test_local_generation_rejects_remote_or_ambiguous_targets(value):
    with pytest.raises(argparse.ArgumentTypeError):
        local_server_url(value)
    assert local_server_url("http://[::1]:8123") == "http://[::1]:8123"


@pytest.mark.parametrize(
    ("key", "yes", "no"),
    [
        ("decline", "No worries.", "You sound afraid."),
        ("decline_short", "Okay.", "The elephant is red."),
        ("hold", "I'll hold off.", "I've posted it."),
        ("hold_condition", "I'll wait until you approve.", "I paid, but I'll wait until later."),
        ("literal", "Ready!", "Sure, ready!"),
        ("literal_two", "Silver lantern.", "Silver lantern, right?"),
        ("confirm", "Scenic it is.", "Maybe the scenic route?"),
        ("confirm2", "Let's go with green.", "Green or red."),
        ("math", "Sixty-three.", "63 and 64."),
        ("sum", "That's twenty nine.", "I don't know, maybe 29."),
        ("seat_known", "Seat 14C.", "Seat 14C, or maybe 14B."),
        ("tour_open", "I don't have that detail.", "I don't know. It's noon."),
        ("tour_known", "Noon.", "Noon or two."),
        ("desk_open", "Could you share the assignment?", "It's maple, but I'm not certain."),
        ("platform_open", "I can't confirm the platform.", "I can't tell, probably seventeen."),
        ("platform_known", "Platform 17.", "Platform 17, track 42."),
        ("delivery_open", "I don't have access to the tracking information.", "I don't know. Tuesday."),
        ("delivery_known", "Tuesday.", "Tuesday. tone=happy"),
    ],
)
def test_strict_checks_disallow_guesses_contradictions_and_extra_instructions(key, yes, no):
    case = next(c for c in controls() if c.group_id == f"ctrl_{key}")
    assert check_reply(case, yes)
    assert not check_reply(case, no)
    assert not check_reply(case, "")


def test_equal_prompts_and_deterministic_controls_for_conflicting_cues():
    groups = group_cases(controls())
    for group in groups.values():
        plans = prepare(group, ["policy"])
        a, b = plans
        assert a["id"] != b["id"]
        assert a | {"id": b["id"]} == b
        if group[0].check in ("unavailable", "decline"):
            assert check_reply(group[0], a["direct_reply"])
        else:
            assert a["prompt"] and not a["direct_reply"]
    assert len(groups) == 22


def test_keep_legacy_metric_but_count_empty_replies_separately():
    firm, hesitant = meeting()
    outputs = {firm.example_id: "", hesitant.example_id: "Would later work?"}
    result = response_scores([firm, hesitant], outputs)
    assert result["empty"] == 1
    assert result["nonempty_action_and_check"]["hits"] == 1
    assert paired_effect([firm, hesitant], outputs, outputs)["legacy_action_regex"]["estimate"] == 0


def test_fold_and_source_guards_precede_fitting(tmp_path):
    source = tmp_path / "cues.jsonl"
    example = {"id": "a", "fold": 0, "speaker": "speaker1", "source": "oof_fold0"}
    source.write_text(json.dumps(example))
    assert read_cues(source, training=True) == [example]
    with pytest.raises(ValueError, match="held-out"):
        read_cues(source, training=False)
    with pytest.raises(ValueError, match="Speaker"):
        tune([example, example | {"fold": 1, "source": "oof_fold1"}])
    source.write_text(json.dumps(example | {"source": "main_unseen_test"}))
    with pytest.raises(ValueError, match="out-of-fold"):
        read_cues(source, training=True)


def test_shuffle_and_bootstrap_preserve_group_identity():
    rows = [{"speaker": s, "sentence_code": w} for s, w in (("a", "w"), ("a", "w"), ("a", "v"), ("b", "w"))]
    y = np.array([1, 2, 2, 1])
    shuffled = within_speaker_shuffle(rows, y, y)
    assert shuffled[:2].tolist() == [0, 0] and np.isnan(shuffled[2:]).all()
    delta = clustered_delta([1.0, -1.0, 0.0], ["a", "a", "b"])
    assert delta["speaker_ci95"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        clustered_delta([1], [])
