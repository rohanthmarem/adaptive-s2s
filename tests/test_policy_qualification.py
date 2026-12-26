import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from inkling_duplex.policy_planner import LinearScore
from inkling_duplex.policy_qualification import (
    QualificationPlanner,
    qualification_voice,
    qualification_words,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from policy_cases import planner_compounds, planner_controls
from train_policy_qualification import ami_clips, train


@pytest.fixture
def planner():
    return QualificationPlanner.from_file(ROOT / "experiments/policy/qualification.json")


def sound(direction=1):
    x = np.zeros((40, 42))
    x[:, 36] = 1
    x[:, 37] = 0.65
    x[:, 41] = 0.55
    x[:, 33] = x[:, 34] = np.linspace(-0.65, 0.65, len(x)) * direction
    return x


def test_single_transcript_decisions_use_valid_audio_without_corpus_fields(planner):
    rising = planner.plan("well", sound(), evidence="good")
    falling = planner.plan("well", sound(-1), evidence="good")
    assert rising.action == "tentative" and rising.rendered_text.startswith("well [")
    assert falling.action == "plain" and falling.rendered_text == "well"
    assert not rising.direct_reply and not falling.direct_reply
    assert qualification_words("Yeah, but.") == qualification_words("yeah but?")
    assert qualification_words("") == {}
    with pytest.raises(ValueError, match="Unknown"):
        planner.plan("well", mode="oracle")


def test_zero_weak_or_invalid_frames_cannot_override_text(planner):
    damaged = sound()
    damaged[3, 35] = np.nan
    for text in ("well", "yeah", "I guess", "not entirely"):
        base = planner.plan(text, mode="text")
        for label in ("overlap", "noisy", "weak", "missing", ""):
            assert planner.plan(text, sound(-1), evidence=label) == base
        for invalid in (None, damaged, sound()[:4], np.zeros_like(sound()), sound() * 100):
            assert planner.plan(text, invalid, evidence="good") == base
        assert planner.plan(text, sound(-1)) == base
        assert planner.score(text, sound(), before=damaged, evidence="good") == planner.score(
            text, sound(), evidence="good"
        )


def test_pre_turn_window_is_bounded_and_optional(planner):
    before = np.zeros((200, 42))
    before[-40:] = sound()
    before[-40:, 32] = 0.5
    first = qualification_voice("I think", sound(), before=before, evidence="good")
    before[:-100] = np.nan
    assert first == qualification_voice("I think", sound(), before=before, evidence="good")
    assert first["prior_gap"] == 0.0
    assert "prior_gap" not in qualification_voice("I think", sound(), evidence="good")
    assert planner.adjustment({}) == 0


def test_qualification_never_overrides_protected_requests(planner):
    strong = replace(planner, uncertain=LinearScore(1e6, {}))
    for case in planner_controls() + planner_compounds():
        history = [message for _, message in case.history]
        expected = planner.plan(case.text, mode="none", history=history)
        assert strong.plan(case.text, sound(), before=sound(), evidence="good", history=history) == expected
        assert expected.action != "tentative"


def test_training_and_replay_reject_bad_provenance(tmp_path):
    with pytest.raises(ValueError, match="training examples"):
        train([{"split": "validation"}], [], None)
    (tmp_path / "turns").mkdir()
    (tmp_path / "causal").mkdir()
    np.save(tmp_path / "causal/m.npy", sound())
    source = [{"da_id": "s", "words": [["okay", 1.0, 1.5]]}]
    (tmp_path / "turns/m.jsonl").write_text(json.dumps(source[0]) + "\n")
    row = {"meeting": "m", "key": "s", "text": "okay"}
    [(frames, previous)] = ami_clips([row], tmp_path)
    assert not len(frames) and not len(previous)
    with pytest.raises(ValueError, match="transcript"):
        list(ami_clips([row | {"text": "other"}], tmp_path))


def test_permutations_recompute_all_lexical_normalizers_for_recipient(planner):
    from benchmark_policy_qualification import swap_score

    body = sound()
    body[18:26, 36] = -1
    donor = {"speaker": "a", "text": "probably yes"}
    donor["voice"] = qualification_voice(donor["text"], body, evidence="good")
    for text in ("well maybe", "I guess so"):
        recipient = {"speaker": "a", "text": text}
        swapped = swap_score(planner, recipient, donor, exact_count=False)
        true = planner.adjustment(qualification_voice(text, body, evidence="good"))
        assert swapped == pytest.approx(true, abs=1e-12)
    with pytest.raises(ValueError, match="group"):
        swap_score(planner, {"speaker": "a", "text": "maybe"}, donor)
    with pytest.raises(ValueError, match="group"):
        swap_score(planner, {"speaker": "b", "text": "yeah but"}, donor)


def test_exported_threshold_runs_through_existing_engine_without_replacing_default(tmp_path):
    from train_policy_qualification import export_reference

    from inkling_duplex.engine import Settings, plan_turn
    from inkling_duplex.llm import Turn
    from inkling_duplex.policy_planner import ReplyPlanner

    source = ROOT / "experiments/policy/planner.json"
    metadata = json.loads((ROOT / "experiments/policy/qualification.json").read_text())["selection"]
    destination = tmp_path / "recalibrated.json"
    original = ReplyPlanner.from_file(source)
    export_reference(source, metadata, destination)
    candidate = Settings(reply_policy="planner-text", planner_checkpoint=str(destination))
    assert candidate.planner == replace(original, threshold=metadata["cutoffs"]["recalibrated"])
    history = [Turn("user", "maybe")]
    before, _ = plan_turn(Settings(reply_policy="planner-text", planner_checkpoint=str(source)), history)
    after, _ = plan_turn(candidate, history)
    assert before[-1].text == "maybe"
    assert after[-1].text == candidate.planner.plan("maybe", mode="text").rendered_text
    assert after[-1].text.startswith("maybe [")
    with pytest.raises(ValueError, match="unchanged"):
        export_reference(destination, metadata, destination)
    with pytest.raises(ValueError, match="unchanged"):
        export_reference(destination, metadata, tmp_path / "other.json")
