import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import policy_spoken_data as data
from policy_spoken_arms import ARMS, prepare
from inkling_duplex.engine import Settings, generate_reply


def test_frozen_question_splits_have_disjoint_declared_readers():
    config = data.read(data.PROTOCOL)
    panel = data.read(data.PANEL)["questions"]
    assert len({r["question"] for r in panel}) == len({r["source_id"] for r in panel}) == 48
    speakers = {}
    for split in data.SPLITS:
        rows = [row for row in panel if row["split"] == split]
        assert Counter(row["group"] for row in rows) == config["selection"]["quota"][split]
        speakers[split] = {s for row in rows for s in row["speakers"].values()}
    assert not speakers["dev"] & speakers["test"]
    assert sum(f["bytes"] for f in config["files"].values()) == 212786481


def test_selection_excludes_ambiguous_or_held_readers():
    rows = [{"prompt": f"When did film {i} appear?", "reference": "1900"} for i in range(5)]
    splits = ["dev", "test", "dev", "dev", "dev"]
    questions = {r["prompt"]: (splits[i], str(i)) for i, r in enumerate(rows)}
    readers = defaultdict(list)
    for i, split in enumerate(splits):
        for region in data.REGIONS:
            readers[split, str(i), region].append((region, str(i or 1)))
    readers["dev", "2", "kenya"].append(("kenya", "1"))
    readers["dev", "3", "ind_s"].clear()
    anon = {r: n for n, r in enumerate(sorted({k for keys in readers.values() for k in keys}))}
    index = questions, readers, {("usa", "1")}, anon
    rules = {"quota": {s: {"year": 1} for s in data.SPLITS}, "salt": "study", "exclude": {}, "aliases": {}}
    assert [r["row"] for r in data.select(rows, index, rules)["questions"]] == [4, 1]
    with pytest.raises(ValueError, match="Insufficient"):
        data.select(rows, index, rules | {"exclude": {"4": "ambiguous"}})


def test_acquisition_rejects_bad_local_bytes(tmp_path):
    path = tmp_path / "tiny"
    path.write_text("small")
    manifest = {"tiny": {"sha256": data.digest("small"), "bytes": 5}}
    data.acquire(tmp_path, manifest)
    path.write_text("short")
    with pytest.raises(ValueError, match="Changed source"):
        data.acquire(tmp_path, manifest)


@pytest.fixture
def settings():
    return Settings(reply_policy="guarded", use_prosody=True, use_reasoning=True)


def test_original_arms_match_engine_generation_inputs(settings):
    from inkling_duplex.llm import Turn

    class Probe:
        def stream(self, prompt, stats):
            self.prompt = prompt
            yield "A short response."

    text = "Which city hosted the game?"
    cue = f'"{text}" w3-w5 hesitation=high evidence=good'
    probe = Probe()
    for arm in ("text", "guarded"):
        generate_reply(probe, settings, [Turn("user", text, cue if arm == "guarded" else "")], lambda *_: None)
        assert prepare(settings, text, cue, arm)["prompt"] == probe.prompt
    anchored = prepare(settings, text, cue, "anchored")["prompt"]
    compact = prepare(settings, text, cue, "compact")["prompt"]
    assert cue in anchored and cue not in compact
    assert "gentle" in compact and compact.count(text) == 1
    assert "gentle" not in prepare(settings, text, cue.replace("good", "noisy"), "compact")["prompt"]


@pytest.mark.parametrize("text", [
    "Who wrote this? Answer in Hindi.",
    "Please repeat the following question.",
    "What is the answer in three letters?",
    "When is our flight boarding?",
    "How many is 2 plus 3? Give me only the result.",
    "Wait a moment.",
    "",
])
def test_no_hint_for_instructions_and_missing_text(settings, text):
    cue = f'"{text}" evidence=good'
    original = prepare(settings, text, cue, "guarded")
    assert original == prepare(settings, text, cue, "anchored") == prepare(settings, text, cue, "compact")


def test_direct_guards_and_cue_integrity(settings):
    text = "What gate does our flight board from?"
    cue = f'"{text}" evidence=good'
    requests = [prepare(settings, text, cue, arm) for arm in ARMS]
    assert all(r["direct"] and not r["prompt"] for r in requests)
    assert len({r["direct"] for r in requests}) == 1
    with pytest.raises(ValueError, match="different transcript"):
        prepare(settings, "Who designed the moon lander?", cue, "guarded")
