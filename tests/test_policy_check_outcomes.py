import json
import sys
from pathlib import Path

import numpy as np
import pytest

from inkling_duplex.engine import Settings
from inkling_duplex.policy_check_hidden import fingerprint

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import policy_check_outcomes as outcomes
from policy_check_live_data import assign_donors, signals


def example_config(tmp_path):
    baseline = ROOT / "experiments/policy/check.json"
    graph = tmp_path / "ticks.onnx"
    graph.write_bytes(b"test")
    path = tmp_path / "bound.json"
    head = {"direction": [80.0, 0], "bias": 0, "contour_weight": 0}
    path.write_text(
        json.dumps(
            {
                "baseline_sha256": fingerprint(baseline),
                "graph_sha256": fingerprint(graph),
                "train_sha256": json.loads(baseline.read_text())["selection"]["train_sha256"],
                "binding": {"train_replay": {"n": 1}},
                "standalone": head,
                "combined": head,
            }
        )
    )
    return Settings(
        reply_policy="check-hidden",
        check_baseline=str(baseline),
        affect_encoder=str(tmp_path),
        planner_checkpoint=str(path),
    )


def audio(sign):
    x = np.zeros((20, 42), np.float32)
    x[:, 33] = np.linspace(-0.4, 0.4, 20)
    x[:, [36, 37, 41]] = 1.0
    return x, np.tile([sign, 0], (5, 1))


def test_shuffling_uses_only_other_good_utterances_from_the_same_speaker_and_word_count():
    rows = [
        {"key": str(i), "speaker": "X", "text": "Okay.", "usable": True, "target": i % 2} for i in range(7)
    ]
    rows[4]["speaker"] = "Y"
    rows[5]["text"] = "Ok, great"
    rows[6]["usable"] = False
    donors = assign_donors(rows)
    assert set(donors) == set(donors.values()) == {"0", "1", "2", "3"}
    assert not any(k == v for k, v in donors.items())
    assert assign_donors([r | {"target": 1 - r["target"]} for r in reversed(rows)]) == donors


def test_predeclared_selection_preserves_false_changes_and_does_not_select_unchanged_turns():
    rows = []
    for outcome in (0, 1):
        for name, (h, t, c) in enumerate(((1, -1, -1), (-1, 1, -1), (1, 1, -1), (-1, -1, -1))):
            for i in range(12):
                rows.append(
                    {
                        "key": f"{outcome}/{name}/{i}",
                        "active": True,
                        "target": outcome,
                        "scores": {"hidden": h, "text": t, "contour": c},
                    }
                )
    selected = outcomes.cohort(rows, 0)
    assert selected == outcomes.cohort(list(reversed(rows)), 0)
    counts = outcomes.Counter(group for _, group in selected.values())
    assert counts == {
        "added_appeal": 6,
        "withdrawn_appeal": 6,
        "added_nonappeal": 6,
        "withdrawn_nonappeal": 6,
        "contour_only_appeal": 4,
        "contour_only_nonappeal": 4,
    }


def test_reference_slice_and_wait_silence_are_separate_while_words_and_evidence_stay_fixed(tmp_path):
    from policy_check_live_eval import evaluate_turn

    planner = example_config(tmp_path).check.projection
    x, h = audio(1)
    h[-1] *= -1
    row = {
        "text": "Okay",
        "check": {"evidence": "good", "speech_samples": 16 * 320, "action": "answer_check"},
    }
    decisions = evaluate_turn(planner, row, x, h, *audio(-1))
    s = decisions["scores"]
    assert s["hidden"] > planner.base.threshold > s["full_endpoint"]
    assert s["reference_slice"] == s["full_endpoint"]
    assert s["missing"] == s["text"] and decisions["usable"]
    row["check"]["evidence"] = "overlap"
    with pytest.raises(ValueError, match="mismatch"):
        evaluate_turn(planner, row, x, h, *audio(1))
    row["check"]["action"] = "plain"
    assert len(set(evaluate_turn(planner, row, x, h, *audio(1))["scores"].values())) == 1


def test_crossed_recognition_separates_word_and_acoustic_changes_and_respects_new_guards(tmp_path):
    from policy_check_live_eval import evaluate_turn

    planner = example_config(tmp_path).check.projection
    row = {
        "text": "Okay",
        "reference_text": "Okay?",
        "check": {"evidence": "good", "speech_samples": 6400, "action": "answer_check"},
    }
    values = evaluate_turn(planner, row, *audio(1), *audio(-1))["scores"]
    assert values["hidden"] > planner.base.threshold > values["reference_slice"]
    assert values["exact_asr_text"] == values["exact_asr_hidden"] == values["exact_asr_reference_slice"]
    assert values["exact_asr_text"] > planner.base.threshold
    row["reference_text"] = "Okay"
    values = evaluate_turn(planner, row, *audio(1), *audio(-1))["scores"]
    for arm in ("text", "hidden", "reference_slice"):
        assert values[arm] == values["exact_asr_" + arm]


def test_signal_file_hash_and_dimensions_are_checked(tmp_path):
    row = {"key": "a", "samples": 20 * 320, "check": {"speech_samples": 16 * 320}}
    folder = tmp_path / "turns"
    folder.mkdir()
    path = folder / (outcomes.identifier(row) + ".npz")
    x, h = audio(1)
    np.savez(path, frames=x, hidden=h)
    row["signals_sha256"] = fingerprint(path)
    assert [len(a) for a in signals(tmp_path, row)] == [16, 4]
    np.savez(path, frames=x, hidden=h[:-1])
    with pytest.raises(ValueError, match="changed"):
        signals(tmp_path, row)
    row["signals_sha256"] = fingerprint(path)
    with pytest.raises(ValueError, match="Incomplete"):
        signals(tmp_path, row)


def test_continuations_keep_codes_labels_and_raw_cues_out_of_model_requests(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = example_config(tmp_path)
    jobs = outcomes.jobs_for(cfg, "private_id", "Okay.", (), audio(1), audio(-1))
    by_arm = {r["arm"]: r for r in jobs}
    assert set(by_arm) == set(outcomes.ARMS)
    assert by_arm["hidden"]["action"] == "answer_check"
    assert by_arm["text"]["prompt"] == by_arm["shuffled"]["prompt"] == by_arm["missing"]["prompt"]
    for r in jobs:
        assert "private_id" not in r["prompt"] and "evidence=" not in r["prompt"]
    for key, case in outcomes.controls().items():
        jobs = outcomes.jobs_for(cfg, key, case.text, case.history, audio(1), audio(-1))
        assert len({(r["prompt"], r["action"], r["direct_reply"]) for r in jobs}) == 1


def test_blinded_pairs_keep_ties_and_exclude_missing_shuffle_donors():
    answers = {arm: "First reply." for arm in outcomes.ARMS}
    answers["hidden"] = "Second reply."
    trial, slots = outcomes.pair_options("utterance", "I see.", answers)
    assert set(trial) == {"id", "asr", "a", "b"}
    assert slots["text"] != slots["hidden"] and slots["missing"] == slots["text"]
    assert outcomes.pair_options("utterance", "I see.", dict(reversed(list(answers.items())))) == (
        trial,
        slots,
    )
    same, ties = outcomes.pair_options("other", "Right.", {arm: "Okay." for arm in outcomes.ARMS})
    assert same is None
    labels = [
        {"id": "one", "group": "added_appeal", "matched": True},
        {"id": "two", "group": "withdrawn_nonappeal", "matched": False},
    ]
    mapping = {"one": {"trial": trial["id"], "slots": slots}, "two": {"trial": None, "slots": ties}}
    pending = outcomes.tally(labels, mapping, None)
    assert pending["hidden_vs_text"]["added_appeal"]["pending"] == 1
    assert pending["hidden_vs_text"]["withdrawn_nonappeal"]["tie"] == 1
    r = {"id": trial["id"], "preferred": slots["hidden"], "a_errors": [], "b_errors": []}
    r[slots["text"] + "_errors"] = ["missed_question"]
    marks = outcomes.read_ratings([trial], [r])
    scored = outcomes.tally(labels, mapping, marks)
    assert scored["hidden_vs_text"]["added_appeal"] == {"win": 1, "n": 1, "control_missed_question": 1}
    assert "withdrawn_nonappeal" not in scored["hidden_vs_shuffled"]
    for invalid in ([], [r, r], [r | {"preferred": None}], [r | {"a_errors": ["none"]}]):
        with pytest.raises(ValueError):
            outcomes.read_ratings([trial], invalid)
    with pytest.raises(ValueError, match="More than two"):
        outcomes.pair_options("id", "Okay.", {"a": "one", "b": "two", "c": "three"})


def test_all_220_protected_prompts_stay_fixed_with_opposite_live_hidden_states(tmp_path, monkeypatch):
    from policy_cases import planner_compounds, planner_controls
    from policy_metrics import check_reply

    monkeypatch.chdir(ROOT)
    cfg = example_config(tmp_path)
    protected = [*planner_controls(), *planner_compounds()]
    direct = 0
    for case in protected:
        jobs = outcomes.jobs_for(cfg, case.example_id, case.text, case.history, audio(1), audio(-1))
        assert len({(r["prompt"], r["action"], r["direct_reply"]) for r in jobs}) == 1
        assert jobs[0]["action"] != "answer_check"
        if reply := jobs[0]["direct_reply"]:
            assert check_reply(case, reply)
            direct += 1
    assert (len(protected), direct) == (220, 80)


def test_mocked_local_continuation_hides_arm_identity_and_round_trips_content_ratings(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    monkeypatch.chdir(ROOT)
    cfg = example_config(tmp_path)
    out = tmp_path / "trial"
    samples = np.arange(1024, dtype=np.float32) / 1024
    source = {"utterance_sha256": hashlib.sha256(samples).hexdigest()}
    labels = [
        {
            "id": "a",
            "group": "added_appeal",
            "key": "one",
            "text": "Okay.",
            "matched": True,
            "source": source,
        },
    ]
    jobs = outcomes.jobs_for(cfg, "a", "Okay.", (), audio(1), audio(-1))
    for key, case in outcomes.controls().items():
        jobs.extend(outcomes.jobs_for(cfg, key, case.text, case.history, audio(1), audio(-1)))
    monkeypatch.setattr(outcomes, "prepare", lambda data, results: (labels, jobs))
    monkeypatch.setattr(outcomes, "wave", lambda row: samples)
    calls = []

    class Local:
        def __init__(self, url, **options):
            assert url == "http://127.0.0.1:8091"
            assert options == {
                "temperature": 0.0,
                "max_tokens": 56,
                "slot": 0,
                "lora": [{"id": 0, "scale": 1.0}],
            }
            self.client = SimpleNamespace(close=lambda: None)

        def complete(self, prompt):
            calls.append(prompt)
            return "I can't verify that." if "Answer the possible question" in prompt else "Okay."

    monkeypatch.setattr(outcomes, "Inkling", Local)
    flags = ["--results", str(outcomes.PROTOCOL), "--out", str(out)]
    options = ["--url", "http://127.0.0.1:8091", "--lora-id", "0", "--model-id", "fixture"]

    def invoke(mode, *args):
        monkeypatch.setattr(sys, "argv", ["policy_check_outcomes", mode, *flags, *args])
        outcomes.main()

    invoke("prepare")
    assert outcomes.scheduled(out) == (labels, jobs) and not calls
    invoke("generate", *options)
    invoke("generate", *options)
    assert len(calls) == len({r["prompt"] for r in jobs if r["prompt"]})
    assert len(calls) == len(set(calls))
    assert not (out / "blind").exists()
    invoke("score")
    blind = out / "blind"
    (pair,) = outcomes.lines(blind / "pairs.jsonl")
    assert set(pair) == {"id", "asr", "a", "b", "audio"}
    assert (blind / pair["audio"]).is_file() and pair["asr"] == "Okay."
    (rating,) = outcomes.lines(blind / "template.jsonl")
    rating["preferred"] = "a" if pair["a"].startswith("I can't") else "b"
    outcomes.write_lines(blind / "template.jsonl", [rating])
    invoke("score", "--ratings", str(blind / "template.jsonl"))
    result = json.loads((out / "rated.json").read_text())
    assert result["rated"] == 1 and result["natural_turns"] == 1 and result["unique_ballots"] == 1
    assert result["comparisons"]["hidden_vs_text"]["added_appeal"] == {"n": 1, "win": 1}
    assert outcomes.lines(blind / "template.jsonl") == [rating]
    with pytest.raises(ValueError, match="Changed model"):
        invoke("generate", *options[:-1], "second")
    altered = outcomes.lines(out / "replies.jsonl")
    config = result["generation"]["config"]
    changed_key = [r | {"key": "wrong"} if r["id"] == "a" and r["arm"] == "hidden" else r for r in altered]
    with pytest.raises(ValueError, match="Generation key"):
        outcomes.extract(labels, jobs, changed_key, config)
    first = next(r for r in altered if r["id"] == "a" and r["arm"] == "missing")
    first["reply"] = "Changed."
    with pytest.raises(ValueError, match="same prompt"):
        outcomes.extract(labels, jobs, altered, config)
    outcomes.write_lines(out / "replies.jsonl", altered)
    with pytest.raises(ValueError, match="model generations"):
        invoke("score")
    outcomes.write_lines(out / "requests.jsonl", jobs[1:])
    with pytest.raises(ValueError, match="predeclared"):
        invoke("score")


def test_transcript_transfer_replaces_hidden_only_and_rejects_changed_endpoint(tmp_path):
    from policy_check_live_eval import evaluate_turn
    from policy_check_transcripts import transfer

    planner = example_config(tmp_path).check.projection
    frames, hidden = audio(1)
    check = {"evidence": "good", "speech_samples": 6400, "speech_ticks": 5, "action": "answer_check"}
    row = {"text": "Okay", "reference_words": "Okay?", "check": check}
    row.update(evaluate_turn(planner, row, frames, hidden, *audio(-1)))
    (result,) = transfer(planner, [row], [frames], [-hidden])
    assert result["scores"]["hidden"] < planner.base.threshold < row["scores"]["hidden"]
    for field in ("missing", "text", "contour"):
        assert result["scores"][field] == row["scores"][field]
    with pytest.raises(ValueError, match="endpoint"):
        list(transfer(planner, [row], [frames], [hidden[:-1]]))
    with pytest.raises(ValueError, match="lexical"):
        list(transfer(planner, [row | {"text": "Okay?"}], [frames], [hidden]))


def test_transcript_verification_checks_content_and_asr_identity_without_the_encoder(tmp_path):
    from policy_check_transcripts import PROTOCOL, paired, recognition, transcripts

    key = next(str(i) for i in range(100) if paired(str(i)))
    row = {"key": key, "reference_words": "One two", "text": "One.", "reference_text": "One two?"}
    config = {"weights": "frozen"}
    manifest = tmp_path / "recognizer.json"
    manifest.write_text(json.dumps(config))
    accepted = tmp_path / "accepted.jsonl"
    accepted.write_text(json.dumps(row))
    results = tmp_path / "results.json"
    results.write_text(
        json.dumps(
            {
                "protocol_sha256": fingerprint(PROTOCOL),
                "accepted_sha256": fingerprint(accepted),
                "recognizer": config,
                "coverage": {"accepted": 1},
                "same_whisper_recognizer": recognition([row]),
            }
        )
    )
    records, stats = transcripts(tmp_path, results)
    assert records == [row]
    assert stats["same_whisper_recognizer"]["text"]["word_error_rate"] == 0.5
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="Recognizer"):
        transcripts(tmp_path, results)
    accepted.write_text(json.dumps(row | {"text": "One two"}))
    with pytest.raises(ValueError, match="transcripts"):
        transcripts(tmp_path, results)


def test_rescore_uses_saved_live_frames_and_new_graph_instead_of_old_hidden(tmp_path, monkeypatch):
    import policy_check_transcripts as run
    from policy_check_live_data import identifier

    config = example_config(tmp_path)
    frames, old = audio(-1)
    (tmp_path / "turns").mkdir()
    items = []
    for i in range(2):
        row = {
            "key": str(i),
            "target": i,
            "speaker": "X",
            "team": "X",
            "meeting": "M",
            "donor": str(1 - i),
            "samples": 6400,
            "check": {"speech_ticks": 5, "speech_samples": 6400, "evidence": "good"},
            "active": True,
            "usable": True,
            "text": "Okay",
            "scores": {"text": config.check.base.score("Okay"), "hidden": -100, "contour": -50},
        }
        signal = tmp_path / "turns" / f"{identifier(row)}.npz"
        np.savez(signal, frames=frames, hidden=old)
        items.append(row | {"signals_sha256": fingerprint(signal)})

    class Encoder:
        def __init__(self, source):
            self.info = {"encoder_sha256": config.check.graph}

        def steps(self, blocks):
            np.testing.assert_array_equal(blocks, [frames, frames])
            return [old, -old]

    monkeypatch.setattr(run, "FrozenCache", Encoder)
    monkeypatch.setattr(run, "BASE", Path(config.check_baseline))
    report = run.rescore(tmp_path, items, tmp_path, config.planner_checkpoint)
    metrics = report["matched_speaker_and_word_count"]["metrics"]
    assert metrics["hidden"]["tp"] == 1 and metrics["shuffled"]["tp"] == 0
    assert report["mark_or_hint"]["metrics"]["text"] == report["mark_or_hint"]["metrics"]["missing"]
