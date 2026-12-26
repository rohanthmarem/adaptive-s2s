import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from inkling_duplex.policy_check import CheckPlanner, check_words, contour
from inkling_duplex.policy_planner import LinearScore

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from policy_cases import planner_compounds, planner_controls
from policy_check_data import components, frame_range, read_split
from train_policy_check import train


@pytest.fixture
def planner():
    return CheckPlanner.from_file(ROOT / "experiments/policy/check.json")


def frames(direction=1):
    x = np.zeros((28, 42), dtype=np.float32)
    x[:, 33] = np.linspace(-0.4, 0.4, len(x)) * direction
    x[:, 34] = x[:, 33]
    x[:, 36] = 1
    x[:, 37] = 0.6
    x[:, 41] = 0.7
    return x


def test_check_switches_only_the_private_hint(planner):
    high = planner.plan("okay", frames())
    low = planner.plan("okay", frames(-1))
    assert high.action == "answer_check" and high.rendered_text.startswith("okay [")
    assert low.action == "plain" and low.rendered_text == "okay"
    assert not high.direct_reply and not low.direct_reply
    assert low == planner.plan("okay", frames(), mode="none")
    assert planner.plan("okay?", frames()).rendered_text == "okay?"
    assert check_words("Okay?") == check_words("okay.")
    with pytest.raises(ValueError):
        planner.plan("okay", mode="oracle")


def test_untrusted_frames_reduce_to_identical_text_scores_and_actions(planner):
    corrupt = frames()
    corrupt[-1, 33] = np.nan
    silence = np.zeros((24, 42))
    weak = frames()
    weak[:, 41] = -0.99
    for text in ("okay", "really", "right"):
        baseline = planner.plan(text, frames(), mode="text")
        for bad in (None, silence, weak, corrupt, frames()[:3], frames() * 50):
            assert planner.score(text, bad) == planner.score(text)
            assert planner.plan(text, bad) == baseline
        for label in ("weak", "missing", "overlap", ""):
            assert planner.plan(text, frames(), evidence=label) == baseline
            assert planner.score(text, frames(), evidence=label) == planner.score(text)
    with pytest.raises(ValueError, match="42 channels"):
        contour(frames()[:, :9])


def test_protected_instructions_survive_maximal_audio_and_lexical_confidence(planner):
    aggressive = replace(planner, text=LinearScore(1e6, {}))
    for case in planner_controls() + planner_compounds():
        history = [message for _, message in case.history]
        plain = planner.plan(case.text, history=history, mode="none")
        assert aggressive.plan(case.text, frames(), history=history) == plain
        assert aggressive.plan(case.text, frames(-1), history=history) == plain
        assert plain.action != "answer_check"


def test_segment_uses_only_complete_causal_frames():
    start, end = frame_range(0.039, 0.559)
    assert (start, end) == (2, 27)
    x = frames()
    original = contour(x[start:end])
    x[end:] = np.nan
    x[:start] = np.nan
    assert original and contour(x[start:end]) == original
    assert frame_range(0.14, 0.58) == (7, 29)


def test_components_block_indirect_speaker_overlap_and_training_checks_split(tmp_path):
    groups = components(
        [
            {"meeting": "a", "speakers": ["x"]},
            {"meeting": "b", "speakers": ["z", "y"]},
            {"meeting": "c", "speakers": ["x", "z"]},
            {"meeting": "d", "speakers": ["w"]},
        ]
    )
    assert groups == {"a": "a", "b": "a", "c": "a", "d": "d"}
    with pytest.raises(ValueError, match="training partition"):
        train([{"split": "other"}])
    (tmp_path / "train.jsonl").write_text("{}\n")
    (tmp_path / "train_inputs.json").write_text(json.dumps({"sha256": "stale"}))
    with pytest.raises(ValueError, match="Modified"):
        read_split(tmp_path, "train")


def test_matched_pairs_require_identical_words_and_local_speaker_without_reusing_turns(planner):
    from benchmark_policy_check import (
        cluster_effect,
        evaluate,
        pair_report,
        same_words,
        shuffle_report,
    )

    def example(text, speaker, target, voice):
        return {"text": text, "speaker": speaker, "team": speaker[:1], "target": target, "voice": voice}

    high, low = contour(frames()), contour(frames(-1))
    rows = [
        example("okay", "a1", 0, low),
        example("okay", "a1", 1, high),
        example("okay", "a1", 1, high),
        example("okay", "b1", 0, low),
        example("okay then", "a1", 0, low),
        example("okay then", "a1", 1, {}),
    ]
    assert same_words(rows, require_voice=False) == [(1, 0), (5, 4)]
    assert same_words(rows, require_voice=True) == [(1, 0)]
    evaluation = evaluate(rows, planner, planner.threshold)
    matched = pair_report(evaluation, require_voice=True)
    assert matched["fused_rank_accuracy"] == 1
    assert matched["swapped_rank_accuracy"] == 0
    assert matched["right_action_only_on_marked"] == 1
    report = shuffle_report(evaluation, draws=8)
    assert report["n"] == 3
    assert report["aligned"]["ap"] > report["shuffled_mean"]["ap"]
    assert cluster_effect(evaluation, draws=64)["groups"] == 2
    one_group = cluster_effect(evaluation.subset(np.arange(len(rows)) < 3), draws=64)
    assert one_group["bootstrap_draws"] == 0 and one_group["group_ci95"] is None


def test_mrda_transfer_excludes_prior_qualification_acts_and_compound_dialogue_acts():
    from benchmark_policy_check_mrda import intent
    from policy_icsi import TAGS

    assert intent("s") == "statement"
    assert intent("qy^d^rt") == "declarative"
    assert intent("qw") == "question"
    assert intent("s|qy") is None and intent("qw.%--") is None
    assert all(intent(tag) is None for tag in TAGS)


def test_requests_hide_targets_and_keep_turn_context_identical(planner):
    from policy_check_prompts import requests, score

    prior = (("assistant", "We can use the new slot."),)
    jobs = requests(planner, "case", prior, "okay", frames(), frames(-1))
    prompts = {job["arm"]: job["prompt"] for job in jobs}
    assert prompts["fused"] != prompts["swapped"]
    assert prompts["text"] == prompts["weak"] == prompts["none"] == prompts["swapped"]
    assert all("We can use the new slot." in prompt and "SBC" not in prompt for prompt in prompts.values())
    replies = [job | {"reply": job["action"]} for job in jobs]
    summary, blind, lookup = score(
        replies, [{"id": "case", "history": prior, "text": "okay", "target": 1}], {}
    )
    assert summary["different_from_fused"]["swapped"] == 1
    assert len(lookup) == 2
    assert all(set(item) == {"id", "history", "text", "a", "b"} for item in blind)
    with pytest.raises(ValueError, match="Incomplete"):
        score(replies[:-1], [], {})


def test_actual_next_speaker_skips_unknown_overlap_ties_and_right_censoring():
    from benchmark_policy_listener import next_speaker

    def response(following, duration=5):
        return next_speaker([(1.0, 2.0, "A", "okay"), *following], duration)[1.0, 2.0, "okay"]

    assert response([(2.02, 2.43, "B", "yes")]) == 1
    assert response([(2.02, 2.43, "A", "so")]) == 0
    assert response([(4.0, 4.43, "B", "yes")]) == 0
    assert response([(2.1, 2.4, None, "yes")]) is None
    assert response([(1.9, 2.4, "B", "yes")]) is None
    assert response([(2.1, 2.4, "A", "yes"), (2.11, 2.44, "B", "no")]) is None
    assert response([], duration=2.7) is None


def test_replay_intervention_reverses_only_the_measured_pitch_track(planner):
    from benchmark_policy_check_stream import reverse_pitch, vary_pitch_features

    actual = frames()
    actual[4:8, 36] = -1
    flipped = reverse_pitch(actual)
    changed = np.flatnonzero(np.any(flipped != actual, axis=0))
    assert changed.tolist() == [33, 34]
    np.testing.assert_array_equal(flipped[4:8], actual[4:8])
    np.testing.assert_array_equal(reverse_pitch(flipped), actual)
    first, second = contour(actual), contour(flipped)
    assert vary_pitch_features(planner, first, keep=False) == vary_pitch_features(planner, second, keep=False)
    assert vary_pitch_features(planner, first, keep=True) > vary_pitch_features(planner, second, keep=True)


def test_pcm_replay_reads_only_the_aligned_prefix_and_rejects_short_audio(tmp_path, planner):
    import soundfile as sf
    from benchmark_policy_check_stream import replay

    t = np.arange(16000) / 16000
    speech = 0.1 * np.sin(2 * np.pi * (140 * t + 60 * t**2))
    row = {"key": "clip", "start": 4, "end": 31, "text": "okay"}
    path = tmp_path / "speech.wav"
    sf.write(path, speech, 16000, subtype="PCM_16")
    timings = []
    [(before, usable)] = list(replay(path, [row], planner, timings))
    assert "pcm_fresh" in usable and len(timings) == 1
    speech[31 * 320 :] = 0
    sf.write(path, speech, 16000, subtype="PCM_16")
    [(after, _)] = list(replay(path, [row], planner, timings))
    assert before == after
    with pytest.raises(ValueError, match="Truncated"):
        list(replay(path, [row | {"end": 51}], planner, []))


def test_v5_confidence_can_only_remove_the_independent_contour():
    from types import SimpleNamespace

    from benchmark_policy_check_v5 import screened

    sample = {"text": "yeah", "target": 0}
    real = contour(frames())
    good = SimpleNamespace(evidence="good", appeal_likely=False, unit_probs={"appeal": 0.0})
    assert screened(sample, real, good)["voice"] == real
    weak = SimpleNamespace(evidence="noisy", appeal_likely=True, unit_probs={"appeal": 1.0})
    assert screened(sample, real, weak)["voice"] == {}
    assert "voice" not in sample


def test_local_ctc_collapses_repeats_before_dropping_blanks(monkeypatch):
    import benchmark_policy_check_asr as asr

    class Session:
        def run(self, output, inputs):
            assert output is None and set(inputs) == {"input_values"}
            assert inputs["input_values"].shape == (1, 1600)
            ids = [1, 1, 0, 2, 0, 2, 3, 3, 4, 2, 1]
            return [np.eye(5)[ids][None]]

    monkeypatch.setattr(asr, "recognizer", lambda: (Session(), {1: "A", 2: "L", 3: "|", 4: "B"}))
    assert asr.recognize(np.arange(1600, dtype=np.float32)) == "all bla"
    assert asr.recognize(np.zeros(1600, np.float32)) == ""
    assert asr.recognize(np.ones(399, np.float32)) == ""


def test_asr_protects_decoded_instructions_and_accounts_for_empty_audio(planner):
    from benchmark_policy_check import evaluate
    from benchmark_policy_check_asr import condition, restore_abstentions

    rows = [
        {"key": "a", "text": "hold on", "target": 0, "voice": contour(frames())},
        {"key": "b", "text": "okay", "target": 1, "voice": contour(frames())},
        {"key": "c", "text": "right", "target": 1, "voice": contour(frames())},
        {"key": "d", "text": "okay", "target": 1, "voice": contour(frames())},
    ]
    decoded = {"a": "okay", "b": "hold on", "c": "", "d": "okay"}
    conditioned, info = condition(rows, decoded)
    assert [row["active"] for row in conditioned] == [True, False, False, True]
    assert conditioned[0]["protected_reference"]
    assert not any(row["voice"] for row in conditioned)
    assert info == {"reference_words": 5, "word_errors": 5, "wer": 1.0, "exact": 1, "blank": 1, "blocked": 1}
    active = [r | {"voice": contour(frames())} for r in conditioned if r["active"]]
    ev = evaluate(active, planner, planner.threshold)
    all_rows = restore_abstentions(conditioned, ev)
    assert (all_rows.fused >= planner.threshold).tolist() == [True, False, False, True]
    assert all_rows.metrics()["fused"]["fn"] == 2
    with pytest.raises(ValueError, match="order"):
        restore_abstentions(conditioned, evaluate(active[::-1], planner, planner.threshold))
    with pytest.raises(ValueError, match="keys"):
        condition(rows[1:], decoded)


def test_cached_asr_rejects_new_audio_and_boundary_mismatches(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import benchmark_policy_check_asr as asr
    import soundfile as sf

    monkeypatch.setattr(asr, "recognize", lambda pcm: str(len(pcm)))
    (tmp_path / "audio").mkdir()
    path = tmp_path / "audio/a.wav"
    sf.write(path, np.ones(16000), 16000)
    args = SimpleNamespace(data=tmp_path, sbc=tmp_path)
    row = {"key": "sample", "meeting": "a", "start": 1, "end": 21}
    current, sha = asr.transcripts(args, [row])
    assert current == {"sample": "6400"} and sha.keys() == {"a"}
    assert asr.transcripts(args, [row | {"text": "unused", "target": 1}]) == (current, sha)
    with pytest.raises(ValueError, match="Incompatible"):
        asr.transcripts(args, [row | {"end": 23}])
    sf.write(path, np.zeros(16000), 16000)
    with pytest.raises(ValueError, match="Incompatible"):
        asr.transcripts(args, [row])


def test_whisper_quarter_uses_only_keys_and_includes_recognizer_punctuation_as_baseline(planner):
    from benchmark_policy_check import evaluate
    from benchmark_policy_check_asr import condition
    from benchmark_policy_check_whisper import evaluate_coverage, sample

    rows = [
        {
            "key": str(i),
            "team": str(i),
            "speaker": str(i),
            "text": "okay",
            "target": int(i % 2 == 0),
            "voice": {},
        }
        for i in range(100)
    ]
    selected = [r["key"] for r in sample(rows)]
    assert selected and selected == [r["key"] for r in sample([{"key": str(i)} for i in range(100)])]
    current, _ = condition(rows[:4], {"0": "Okay?", "1": "Hold on.", "2": "Okay.", "3": ""})
    assert [row["active"] for row in current] == [False, False, True, False]
    ev = evaluate([current[2] | {"voice": contour(frames())}], planner, planner.threshold)
    measured = evaluate_coverage(current, planner, ev)
    assert measured["n"] == 4 and measured["positive"] == 2
    assert measured["asr_mark"]["tp"] == measured["asr_mark_or_text_hint"]["tp"] == 1
    assert measured["asr_mark_or_fused_hint"]["tp"] == 2
    assert measured["added_hints"]["tp"] == 1
    current[0]["active"] = True
    with pytest.raises(ValueError, match="redundant"):
        evaluate_coverage(current, planner, evaluate([current[0], current[2]], planner, planner.threshold))


def test_balanced_prompt_arm_reuses_decodes_and_blinds_each_distinct_pair_once(planner):
    from policy_check_prompts import WITH_CALIBRATION, requests, score

    candidate = replace(planner, strength=0.01)
    jobs = requests(planner, "sample", (), "okay", frames(), frames(-1), candidate)
    assert tuple(job["arm"] for job in jobs) == WITH_CALIBRATION
    assert len({job["prompt"] for job in jobs}) == 2
    replies = [job | {"reply": job["action"]} for job in jobs]
    labels = [{"id": "sample", "text": "okay", "history": [], "target": 1}]
    summary, blind, mapping = score(replies, labels, {}, True)
    assert summary["different_from_fused"]["balanced"] == 1 and len(blind) == 1
    assert set(blind[0]) == {"text", "id", "a", "b", "history"}
    arm_groups = mapping[blind[0]["id"]]["arms_by_option"]
    assert sorted(arm_groups[0] + arm_groups[1]) == sorted(WITH_CALIBRATION)
    with pytest.raises(ValueError, match="Duplicate"):
        score(replies + [replies[1]], labels, {}, True)
    with pytest.raises(ValueError, match="at most"):
        score(replies[:-1] + [replies[-1] | {"reply": "unexpected"}], labels, {}, True)
