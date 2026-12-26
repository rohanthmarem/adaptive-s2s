import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_blind_replay

    return v6_blind_replay


def questions(replay):
    return replay.pairs("fourth", [["time", "3 minutes?", "yes"], ["time", "6 minutes?", "no"],
                                    ["abstain", "Tell a story.", "abstain"]])


def test_pairs_exclude_controls_and_reject_unbalanced_sets(replay):
    cases = questions(replay)
    assert len(cases) == 2
    assert cases[0].group == cases[1].group
    assert cases[0].key != cases[1].key
    with pytest.raises(ValueError, match="pair"):
        replay.pairs("fourth", [["time", "3 minutes?", "yes"]])
    with pytest.raises(ValueError, match="pair"):
        replay.pairs("fourth", [["time", "3 minutes?", "yes"], ["time", "6 minutes?", "yes"]])


def test_decoder_records_are_complete_order_independent_and_hash_bound(replay):
    cases = questions(replay)
    prompts = replay.model_inputs(cases)
    rows = [{"id": p.example_id, "suite": "control", "text": "Yes", "pieces": ["Yes"],
             "prompt_sha256": hashlib.sha256(p.render_inkling()[0].encode()).hexdigest(),
             "prime_s": 0.1, "first_phrase_s": 0.4} for p in prompts]
    observed = replay.outputs(cases, rows[::-1])
    assert set(observed) == {c.key for c in cases}
    for broken in (rows[:1], rows * 2, [rows[0], rows[1] | {"text": "No"}],
                   [rows[0], rows[1] | {"prompt_sha256": "changed"}]):
        with pytest.raises(ValueError):
            replay.outputs(cases, broken)


def test_frozen_answers_cannot_move_to_other_prompts(replay, tmp_path):
    cases = questions(replay)
    rows = [{"text": c.text, "expected": c.expected, "family": c.domain, "verdict": "abstain"} for c in cases]
    path = tmp_path / "freeze.json"
    for answers, summary in ((rows, "old"), (rows[::-1], "data"), (rows[:1], "data")):
        path.write_text(json.dumps({"responses": answers, "sha": summary}))
        with pytest.raises(ValueError):
            replay.frozen(cases, path, "data")
    path.write_text(json.dumps({"responses": rows, "sha": "data"}))
    assert set(replay.frozen(cases, path, "data").values()) == {"fallback"}


def test_segments_preserve_first_answer_and_decoder_settings(replay, tmp_path):
    cases = questions(replay)
    paths = [tmp_path / n for n in ("first", "second")]
    rows = []
    for directory, p in zip(paths, replay.model_inputs(cases), strict=True):
        directory.mkdir()
        row = {"id": p.example_id, "suite": "control", "text": "Yes", "pieces": ["Yes"],
               "prompt_sha256": hashlib.sha256(p.render_inkling()[0].encode()).hexdigest(),
               "prime_s": 0.1, "first_phrase_s": 0.4}
        rows.append(row)
        (directory / "rows.jsonl").write_text(json.dumps(row) + "\n")
        (directory / "settings.json").write_text(json.dumps({"controls": str(directory), "temperature": 0}))
    assert replay.remaining(cases, paths[:1]) == cases[1:]
    assert replay.remaining(cases, paths) == []
    assert replay.segments(paths)[0] == rows
    with pytest.raises(ValueError, match="Invalid decoder"):
        replay.remaining(cases, paths * 2)
    (paths[-1] / "settings.json").write_text(json.dumps({"temperature": 0.5}))
    with pytest.raises(ValueError, match="settings"):
        replay.segments(paths)
