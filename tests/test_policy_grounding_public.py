import json
import sys
from pathlib import Path

import pytest

from inkling_duplex.llm import Turn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_policy_grounding_public as audit


def test_real_question_text_is_identical_and_only_the_passage_enters_history():
    instruction = json.dumps({"key": 1, "prompt": "Say hello.", "instruction_id_list": ["forbidden"]})
    record = {
        "question": "What time does my class meeting start?",
        "is_impossible": False,
        "id": "alpha",
        "answers": [{"text": "gold hidden"}],
    }
    context = "The class starts at noon."
    corpus = {"data": [{"paragraphs": [{"context": context, "qas": [record]}]}]}
    rows = list(audit.prompts(instruction, json.dumps(corpus)))
    assert rows[0] == ("explicit_instruction", "1", "Say hello.", ())
    assert rows[1][2] == rows[2][2] == record["question"]
    assert rows[2][3] == (Turn("user", context), Turn("assistant", "Okay."))
    assert rows[1][3] == ()
    result = audit.check(rows)
    assert result["answerable_question_only"]["forced"]["engine"] == 1
    assert result["answerable_passage_supplied"]["forced"]["engine"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        audit.check(rows + rows)


def test_no_public_prompt_is_read_if_the_policy_changed(tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    monkeypatch.setattr(audit, "FREEZE", bad)
    monkeypatch.setattr(audit, "read", lambda *args: pytest.fail("unfrozen run"))
    with pytest.raises(ValueError, match="Changed"):
        audit.run(False)


def test_offline_mode_checks_fingerprints_before_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "DATA", tmp_path)
    with pytest.raises(FileNotFoundError, match="--fetch"):
        audit.read("ifeval", False)
    (tmp_path / "input_data.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="Release"):
        audit.read("ifeval", False)
