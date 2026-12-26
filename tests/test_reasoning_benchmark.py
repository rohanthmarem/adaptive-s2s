import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from benchmark_reasoning import EXPERIMENT, benchmark, outcome
from reasoning_challenge import (
    SUFFIX,
    asr_challenge,
    baseline_delta,
    by_domain,
    contrast_cases,
    frozen_predictions,
    model_inputs,
    negative_controls,
    prediction,
    score_model,
)
from replay_reasoning import cached_scores, read_optimized

from inkling_duplex.llm import Turn, render_prompt
from inkling_duplex.reasoning import plan_reasoning


def test_whole_pairs_include_boundary_changes_and_abstentions_are_not_hits():
    cases = contrast_cases()
    assert len(cases) == 100
    assert len({c.group for c in cases}) == 50
    assert {c.change for c in cases} == {"boundary", "unit", "operand", "operator"}
    predictions = frozen_predictions()
    counts = by_domain(cases, predictions)["all"]
    assert (counts["correct"], counts["answered"], counts["pairs_correct"]) == (64, 64, 32)
    baseline = {c.key: "yes" for c in cases}
    result = baseline_delta(cases, baseline, predictions)
    assert result["decoder_calls_skipped"] == 64
    assert result["gains"] == 32 and not result["losses"]
    assert result["routed"]["all"]["pairs_correct"] == 32
    with pytest.raises(ValueError, match="complete pairs"):
        by_domain(cases[:1], {cases[0].key: "yes"})


def test_replay_fails_if_even_one_capture_is_missing_modified_or_duplicated(tmp_path):
    cases = contrast_cases()
    examples = model_inputs(cases)
    rows = []
    for c, x in zip(cases, examples, strict=True):
        assert not x.target_reply and not x.allowed_action and not x.cue_suffix
        assert x.user_text == c.text + SUFFIX
        prompt = x.render_inkling()[0]
        rows.append(
            {
                "id": c.key,
                "suite": "control",
                "prompt_sha256": sha256(prompt.encode()).hexdigest(),
                "pieces": ["Yes."],
                "text": "Yes.",
                "first_phrase_s": 0.1,
                "prime_s": 0.05,
            }
        )
    settings = {
        "temperature": 0,
        "lora_scale": 1.0,
        "cache": "append",
        "max_tokens": 56,
        "command": ["-m", "fixture"],
    }
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    path = tmp_path / "rows.jsonl"
    valid = "".join(json.dumps(row) + "\n" for row in rows)
    path.write_text(valid)
    report = score_model(cases, tmp_path)
    assert report["base"]["all"]["pairs_correct"] == 0
    assert report["frozen"]["routed"]["all"]["correct"] == 82
    assert report["prime_to_phrase"]["median_us"] == 150000
    for case, row in zip(cases, rows, strict=True):
        item = report["rows"][case.key]
        assert item["prompt_sha256"] == row["prompt_sha256"]
        assert item["user_sha256"] == sha256((case.text + SUFFIX).encode()).hexdigest()
        assert item["frozen_outcome"] == (case.expected if item["frozen_plan"] != "fallback" else "yes")
        assert item["current_outcome"] == (case.expected if item["current_plan"] != "fallback" else "yes")
        assert item["first_phrase_s"] == row["first_phrase_s"]
    for invalid in (
        valid.replace(rows[0]["prompt_sha256"], "bad"),
        valid + valid,
        valid.split("\n", 1)[1],
        valid.replace("Yes.", "No.", 1),
        valid.replace('"first_phrase_s": 0.1', '"first_phrase_s": 0.0', 1),
        valid.replace('"prime_s": 0.05', '"other": 0.05', 1),
    ):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            score_model(cases, tmp_path)


def test_restarted_capture_cannot_hide_duplicate_ids(tmp_path):
    prompt = "A question"
    row = {
        "suite": "control",
        "id": "a",
        "prompt_sha256": sha256(prompt.encode()).hexdigest(),
        "pieces": ["No."],
        "text": "No.",
        "first_phrase_s": 2,
    }
    prompts = {("control", "a"): prompt}
    for suffix in ("", "-resume-1"):
        directory = tmp_path / ("controls-optimized" + suffix)
        directory.mkdir()
        (directory / "settings.json").write_text(json.dumps({"controls": suffix, "cache": "append"}))
        (directory / "rows.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_optimized(tmp_path, prompts)


def test_correct_polarity_does_not_excuse_a_wrong_supporting_amount():
    checks = {}
    for i, (end, expected) in enumerate((("14:50", "yes"), ("14:42", "no"))):
        text = f"I start at 14:00 for 40 minutes, then leave at {end}. Do I have at least 5 minutes?"
        checks[f"pair-{i}"] = (render_prompt("Plain", [Turn("user", text)]), expected)
    scores = cached_scores(checks, {"pair-0": "Yes, 10 minutes.", "pair-1": "No, ten minutes."})
    assert scores["correct"] == 2 and scores["gap_match"] == 1
    assert scores["pairs_correct"] == 1 and scores["pairs_both"] == 0


def test_development_and_control_scores_count_any_accidental_handoff():
    assert not negative_controls(1)["triggers"]
    assert outcome(plan_reasoning("What's five plus six?"), None) == "false_answer"
    assert outcome(None, "yes") == "abstained"
    assert benchmark([("Hi", {})], 2)["fallback"]["n"] == 2
    with pytest.raises(ValueError):
        benchmark([], 0)
    development = {t for t, _ in json.loads((EXPERIMENT / "development.json").read_text())}
    assert development.isdisjoint(c.text for c in contrast_cases())
    assert all(prediction(c.text) == prediction(c.text + SUFFIX) for c in contrast_cases())


def test_simulated_asr_distinguishes_intended_answer_from_the_words_actually_heard():
    observed = asr_challenge(1)["overall"]
    assert observed["one_best"]["answered"] == observed["one_best"]["transcript_correct"]
    assert observed["one_best"]["wrong_for_speaker"] > observed["alternatives"]["wrong_for_speaker"] > 0
