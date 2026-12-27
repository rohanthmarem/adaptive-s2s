import copy
from collections import Counter

import pytest

from scripts import v6_spoken_panel as panel


def test_panel_has_absent_prior_or_ambiguous_items_and_keeps_region_pairs():
    rows = [
        {"prompt": f"Who invented thing {i}?", "reference": "A person"}
        for i in range(14)
    ]
    index = {
        r["prompt"]: ("dev" if i == 0 else "test", str(i)) for i, r in enumerate(rows)
    }
    speakers = {
        (split, k, r): [(r, k)]
        for split, k in index.values()
        for r in panel.source.REGIONS
    }
    anon = {s[0]: str(i) for i, s in enumerate(speakers.values())}
    speakers["test", "3", "kenya"] = []
    inputs = index, speakers, set(), anon
    rules = {"quota": {"who": 10}, "salt": "fixed"}
    data = panel.select(rows, inputs, {"1", "2"}, rules)
    assert {item["row"] for item in data} == set(range(4, 14))
    assert len({s for row in data for s in row["speakers"].values()}) == 30
    assert all(set(row["speakers"]) == set(panel.source.REGIONS) for row in data)
    more = copy.deepcopy(rules)
    more["quota"]["who"] += 1
    with pytest.raises(ValueError):
        panel.select(rows, inputs, {"1", "2"}, more)


def test_order_is_balanced_by_position_and_region_and_reproducible():
    questions = [{"row": i} for i in range(25)]
    runs = panel.order(questions)
    assert runs == panel.order(questions)
    arms = tuple(panel.PLAN["arms"])
    assert len({row["key"] for row in runs}) == len(runs) == 75
    assert all(set(row["arms"]) == set(arms) for row in runs)
    for r in panel.source.REGIONS:
        for i in range(len(arms)):
            assert Counter(
                row["arms"][i] for row in runs if row["key"].endswith("/" + r)
            ) == dict.fromkeys(arms, 5)
    with pytest.raises(ValueError):
        panel.order(questions[:-1])


def test_immutable_json_requires_identical_repeat(tmp_path):
    path = tmp_path / "test.json"
    panel.freeze(path, {"n": 3})
    panel.freeze(path, {"n": 3})
    with pytest.raises(ValueError):
        panel.freeze(path, {"n": 5})
    assert panel.source.read(path) == {"n": 3}


def test_resume_requires_contiguous_intact_measurements_and_correct_arm(tmp_path):
    from scripts import v6_spoken_ledger as ledger

    recorder = [
        {"key": "12/usa", "arms": ["literal_stream", "stream"], "sha256": "abc"}
    ]
    tasks = ledger.jobs(recorder)
    assert tasks[1]["arm"] == "stream"
    files = ledger.Files(tmp_path, tasks[0])
    assert ledger.cursor(tmp_path, tasks, "frozen") == 0
    files.start("frozen")
    with pytest.raises(ValueError):
        ledger.cursor(tmp_path, tasks, "frozen")
    files.preserve("frozen", "guard_stop")
    assert ledger.cursor(tmp_path, tasks, "frozen") == 0
    files.start("frozen")
    files.log.write_text("{}")
    files.pcm.write_bytes(b"wave")
    files.finish("frozen", {"output": ["played"]})
    assert ledger.cursor(tmp_path, tasks, "frozen") == 1
    with pytest.raises(ValueError):
        ledger.cursor(tmp_path, tasks, "other")
    with pytest.raises(ValueError):
        ledger.cursor(tmp_path, list(reversed(tasks)), "frozen")
    files.pcm.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        ledger.cursor(tmp_path, tasks, "frozen")
    with pytest.raises(ValueError):
        files.preserve("frozen", "guard_stop")


def test_resume_will_not_skip_failures_or_overwrite_results(tmp_path):
    from scripts import v6_spoken_ledger as ledger

    tasks = ledger.jobs([{"key": "1/usa", "arms": ["v5", "stream"], "sha256": "abc"}])
    files = ledger.Files(tmp_path, tasks[1])
    files.start("lock")
    files.fail("lock", "timeout")
    with pytest.raises(ValueError):
        ledger.cursor(tmp_path, tasks, "lock")
    with pytest.raises(ValueError):
        files.start("lock")
    with pytest.raises(ValueError):
        files.preserve("lock", "guard_stop")
    first = ledger.Files(tmp_path, tasks[0])
    first.start("lock")
    first.fail("lock", "timeout")
    assert ledger.cursor(tmp_path, tasks, "lock") == 2
    assert len(ledger.seal(tmp_path, tasks, "lock")["trials"]) == 2


def test_five_arms_only_change_registered_settings():
    from scripts import v6_spoken_live as live

    spec = panel.source.read(panel.source.PROTOCOL)["runtime"]
    profiles = live.profiles(spec)
    base = profiles["batch"]
    assert base["use_reasoning"] and not base["speculate"]
    assert base["word_timing"] and base["end_silence_s"] == 0.608
    assert profiles["stream"] == dict(base, word_timing=None)
    assert profiles["literal_stream"] == dict(
        base, word_timing=None, reply_policy="separate"
    )
    assert profiles["literal_batch"] == dict(base, reply_policy="separate")
    assert profiles["v5"]["affect_encoder"] is None


def test_save_only_fully_played_speech():
    from types import SimpleNamespace

    from scripts import v6_spoken_live as live

    player = SimpleNamespace(played=[("One.", 12, 12)], active=True)
    trace = [{"text": "One.", "samples": 12}, {"text": "Two.", "samples": 7}]
    item = live.playback(player, trace)
    assert item["played"] == ["One."] and item["audio_complete"] is False
    player.active = False
    assert not live.playback(player, trace)["audio_complete"]
    player.played.append(("Two.", 7, 7))
    assert live.playback(player, trace) == {
        "played": ["One.", "Two."],
        "audio_complete": True,
    }
    assert not live.playback(player, trace[::-1])["audio_complete"]
