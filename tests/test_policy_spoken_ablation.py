import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from policy_spoken_ablation import __main__ as study
from policy_spoken_arms import ARMS, answer_hint, prepare
from policy_spoken_data import PROTOCOL, read
from inkling_duplex.llm import Turn, render_prompt


def synthetic(text, tags):
    spec = read(PROTOCOL)["runtime"]["settings"]
    settings = SimpleNamespace(**spec, planner=None, check=None, join_unspoken=False)
    cue = json.dumps(text) + " w1-w4 " + tags
    return {
        "heard": text, "cue": cue, "pcm_sha256": "synthetic",
        "requests": {a: prepare(settings, text, cue, a) for a in ARMS},
    }


@pytest.mark.parametrize("tags,scope", [
    ("urgency=high hesitation=high evidence=good", "urgency"),
    ("hesitation=high evidence=good", "hesitation"),
    ("urgency=high evidence=noisy", "eligible_no_hint"),
    ("evidence=good", "eligible_no_hint"),
])
def test_isolate_delimiters_tags_and_compact_hints(tags, scope):
    question = 'Where is "the museum" located?'
    item = synthetic(question, tags)
    baseline = json.dumps(item)
    arms = study.derive(item)["requests"]
    system = read(PROTOCOL)["runtime"]["settings"]["system"]
    assert study.scope(item) == scope
    for name, payload in (
        ("quoted", json.dumps(question)),
        ("suffix", question + " w1-w4 " + tags),
    ):
        assert arms[name]["prompt"] == render_prompt(system, [Turn("user", payload)], effort=0)
    assert arms["muted"]["prompt"] == render_prompt(system + answer_hint(question), [Turn("user", question)], effort=0)
    assert (arms["muted"] == item["requests"]["compact"]) == (scope == "eligible_no_hint")
    assert json.dumps(item) == baseline


def test_muting_preserves_nonfactual_fallback_and_rejects_misassigned_cues():
    item = synthetic("Please explain that in English.", "urgency=high evidence=good")
    assert study.scope(item) == "out_of_scope"
    assert study.derive(item)["requests"]["muted"] == item["requests"]["guarded"]
    with pytest.raises(ValueError, match="Unmatched prompt"):
        study.derive(item | {"cue": '"A different question." evidence=good'})


def test_exact_repetition_and_near_question_are_separate():
    heard = "Where is the museum located?"
    exact = study.structure(heard, '"Where is the museum located?"', 9)
    near = study.structure(heard, "Where is that museum located?", 8)
    statement = study.structure(heard, "Where is that museum located.", 8)
    short = study.structure(heard, "Paris", 2)
    assert exact["echo"] and exact["exact_echo"] and exact["question"]
    assert near["echo"] and not near["exact_echo"] and near["question"]
    assert not statement["echo"] and not statement["question"]
    assert short["unpunctuated"] and short["at_most_two_tokens"]
    assert not any(study.structure("", "", 0).values())


def test_token_count_audit_shows_shortfall_and_budget():
    rows = [
        {"request": "a", "tokens": 4, "seconds": 2.6, "cached": 0, "source": "model", "prompt_tokens": 102},
        {"request": "b", "tokens": 5, "seconds": 2.1, "cached": 0, "source": "model", "prompt_tokens": 132},
    ]
    counts = study.timing(rows, {"a": 102, "b": 141}, {"max_tokens": 56, "n_ctx": 160})
    assert counts["prompt_minus_tokenize"] == {"-9": 1, "0": 1}
    assert counts["over_context_with_budget"] == 1


def test_decline_external_launch_without_time_or_sealed_score(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "BASE", tmp_path)
    with pytest.raises(SystemExit, match="end of the allocated"):
        study.run({}, [], {}, datetime.now(UTC), False)
    with pytest.raises(ValueError, match="sealed primary"):
        study.run({}, [], {}, datetime.now(UTC) + timedelta(minutes=5), False)


def test_probe_only_generates_dev_and_checks_both_token_lengths(monkeypatch, tmp_path):
    for key, leaf in (("BASE", "."), ("LENGTHS", "lengths.json"), ("TRIALS", "trials.jsonl")):
        monkeypatch.setattr(study, key, tmp_path / leaf)
    for leaf in ("test.json", "ledger.json", "lock.json"):
        (tmp_path / leaf).write_text("{}")
    monkeypatch.setattr(study, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(study, "LOCK", tmp_path / "lock.json")
    monkeypatch.setattr(study, "registration", lambda: {"subsets": ["urgency"]})
    monkeypatch.setattr(study, "validate_launcher", lambda decoder: None)
    monkeypatch.setattr(study, "validate_server", lambda client, decoder: None)
    turns = []

    class Decoder:
        def __init__(self, *args, **kwargs):
            self.client = SimpleNamespace(close=lambda: None)

        def stream(self, prompt, stats, cache_prompt):
            turns.append(prompt)
            assert not cache_prompt
            stats.server_timings = {"cache_n": 0, "predicted_n": 2, "prompt_n": len(prompt.split())}
            yield "Paris."

        def tokenize(self, prompt):
            return prompt.split()

    monkeypatch.setattr(study, "Inkling", Decoder)
    prompts = ["Where is the museum?", "Where is the tower?"]
    metadata = [{"prompt": q, "reference": "Paris"} for q in prompts]
    spec = read(PROTOCOL)
    spec["selection"]["aliases"] = {}
    spec["design"]["uncertainty"]["n"] = 50
    panel, baseline = {}, {}
    for i, split in enumerate(study.SPLITS):
        panel[split] = [{"row": i, "question": str(i), "group": "entity", "speakers": dict.fromkeys(study.REGIONS, i)}]
        inputs = {f"{i}/{r}": synthetic(prompts[i], "urgency=high evidence=good") for r in study.REGIONS}
        arms = list(ARMS) if split == "dev" else ["text", "guarded", "compact"]
        scheduled = list(study.requests(panel[split], inputs, arms))
        seen = [
            meta | {
                "reply": "Berlin.", "tokens": 2, "capped": False, "seconds": 0.1, "cached": 0,
                "prompt_tokens": len(job["prompt"].split()),
            }
            for meta, job in scheduled
        ]
        baseline[split] = (inputs, scheduled, seen, arms)
    extra = {k: study.derive(t) for k, t in baseline["dev"][0].items()}
    jobs = list(study.requests(panel["dev"], extra, study.ARMS))
    until = datetime.now(UTC) + timedelta(minutes=1)
    study.run(spec["runtime"]["decoder"], jobs, baseline, until, False)
    result = study.report(spec, metadata, panel, baseline, jobs)
    assert len(turns) == 9 and all("tower" not in p for p in turns)
    assert result["test"]["text"]["prompt_minus_tokenize"] == {"0": 3}
    assert result["paired_dev"]["quoted-text"]["first_hit"]["gained"] == 3
    assert result["dev_subsets"]["urgency"]["muted"]["first_hit"] == 3
