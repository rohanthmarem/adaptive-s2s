import copy
from collections import Counter
from pathlib import Path

import pytest

from scripts import v6_spoken_panel as panel


@pytest.fixture(autouse=True)
def script_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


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


def test_last_voice_ignores_short_bursts_and_accepts_hysteresis():
    from scripts import v6_spoken_score as s

    assert s.last_ms([0.51, 0.36, 0.36, 0.36] + [0.0] * 21 + [1.0] + [0.0] * 23) == 128
    assert s.last_ms([0.8] * 4 + [0.0] * 18 + [1.0] + [0.0] * 20) == 23 * 32
    assert s.last_ms([0.0] * 21 + [1.0] * 3 + [0.0] * 25) is None
    with pytest.raises(ValueError):
        s.last_ms([0.9] * 4 + [float("nan")])
    with pytest.raises(ValueError):
        s.last_ms([0.9] * 4)


def test_fully_played_first_reply_is_required_and_failures_stay_in_score():
    from scripts import policy_spoken_score as qa
    from scripts import v6_spoken_score as s

    item = {
        "played": ["The answer is Paris."],
        "audio_complete": True,
        "measure": {
            "valid": True,
            "users": 1,
            "replies": 1,
            "styles": 1,
            "prompts": 1,
            "cue_suffixes": ["mark"],
        },
        "vad": [0.9] * 4 + [0.0] * 24,
        "wall_seconds": 10,
        "cpu_seconds": 1,
        "calls": [{"text": "The answer is Paris."}],
        "streams": [{"complete": True, "prompt": "mark"}],
    }
    log = {
        "history": [{"role": "user", "text": "Capital of France?"}],
        "events": [{"type": "endpoint", "heard": "Capital of France?", "t": 0.736}],
        "latency": {"asr_calls": 1},
    }
    ref = qa.Target("entity", "Paris", ())

    def one(x, events, first=1.25):
        return s.outcome(
            x,
            dict(log, events=events),
            first,
            "Capital of France?",
            ref,
            [ref],
            "The answer is Paris.",
        )

    success = one(item, log["events"])
    assert success["played_first_hit"] and success[
        "pcm_delay_last_vad_s"
    ] == pytest.approx(1.122)
    assert success["spoken_edits"] == success["input_edits"] == 0
    assert not one(item, log["events"] * 2)["played_first_hit"]
    assert not one(item, log["events"], None)["played_first_hit"]
    assert not one(item, log["events"], 0.1)["played_first_hit"]
    assert not one(dict(item, played=[]), log["events"])["played_first_hit"]
    assert not one(
        dict(item, measure={**item["measure"], "valid": False}), log["events"]
    )["played_first_hit"]
    failure = s.outcome(None, None, None, "Capital of France?", ref, [ref], "")
    assert failure["input_edits"] == failure["input_words"] == 3
    assert failure["capped_pcm_s"] == 6 and not failure["played_first_hit"]
    assert not failure["valid"]


def test_timing_comparison_conditions_on_same_recordings():
    from scripts import v6_spoken_score as s

    rows = []
    for i in range(5):
        for j, region in enumerate(panel.source.REGIONS):
            for a, offset in (("a", 0), ("b", 1)):
                rows.append(
                    {
                        "key": f"{i}/{region}",
                        "arm": a,
                        "row": i,
                        "pcm_delay_last_vad_s": None
                        if (j == 1 and a == "a")
                        else 1 + offset,
                        "capped_pcm_s": 6 if (j == 1 and a == "a") else 1 + offset,
                    }
                )
    both = s.timing(rows, "a", "b")
    assert both["joint_n"] == 10 and both["all_n"] == 15
    assert both["median_difference_s"] == -1
    assert both["capped_mean_difference_s"] == pytest.approx(2 / 3)
    assert both["capped_ci95"] == pytest.approx([2 / 3, 2 / 3])
    with pytest.raises(ValueError):
        s.timing(rows[:-1], "a", "b")


def test_pcm_uses_playback_sample_index_and_quarter_second_padding(tmp_path):
    import numpy as np
    import soundfile as sf

    from scripts import v6_spoken_score as s

    path = tmp_path / "playback.wav"
    samples = np.zeros(48000, dtype=np.float32)
    sf.write(path, samples, 24000)
    assert s.pcm(path)[0] is None
    samples[12000:14000] = 0.2
    sf.write(path, samples, 24000)
    first, trimmed = s.pcm(path)
    assert first == 0.5 and len(trimmed) == 14000
    sf.write(path, samples, 22050)
    with pytest.raises(ValueError):
        s.pcm(path)


def test_full_report_round_trip_preserves_missing_recordings(tmp_path, monkeypatch):
    import json

    from scripts import policy_spoken_score as qa
    from scripts import v6_spoken_ledger as ledger
    from scripts import v6_spoken_score as s

    monkeypatch.setattr(s, "MAIN", dict(s.MAIN, draws=50))
    for owner, key in ((ledger, "LOCK"), (ledger, "SEALED"), (s, "HEARD_LOCK")):
        file = tmp_path / key
        file.write_text("{}")
        monkeypatch.setattr(owner, key, file)
    rows = []
    n = sum(s.PLAN["selection"]["quota"].values())
    placeholder = s.outcome(
        None, None, None, "where", qa.Target("entity", "London", ()), [], ""
    )
    for row in range(n):
        for region in s.source.REGIONS:
            for arm in s.PLAN["arms"]:
                success = row > 0 and arm == s.MAIN["candidate"]
                rows.append(
                    dict(
                        placeholder,
                        region=region,
                        arm=arm,
                        key=f"{row}/{region}",
                        row=row,
                        reader=region,
                        group="entity",
                        played_first_hit=success,
                    )
                )
    result = s.report(rows)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["primary"]["played_first_hit"]["delta"] == pytest.approx((n - 1) / n)
    assert result["primary"]["audio"]["joint_n"] == 0
    assert result["totals"]["batch"]["input_wer"] == 1.0
    assert result["totals"]["batch"]["spoken_wer"] is None
    assert result["totals"]["batch"]["error"] == n * 3
    with pytest.raises(ValueError):
        s.report(rows[:-1])


def test_heard_lock_rejects_reassigned_or_inconsistent_duplicate_transcripts(
    tmp_path, monkeypatch
):
    import json

    from scripts import v6_spoken_score as s

    monkeypatch.setattr(s.ledger, "OUTPUT", tmp_path / "sessions")
    monkeypatch.setattr(s.ledger, "SEALED", tmp_path / "seal.json")
    monkeypatch.setattr(s, "HEARD", tmp_path / "heard")
    s.ledger.SEALED.write_text("{}")
    tasks = [{"ordinal": i} for i in range(3)]
    for job in tasks:
        i = job["ordinal"]
        success = i < 2
        record = (
            {"result": {}, "files": {"trace.wav": "same"}}
            if success
            else {"error": "miss"}
        )
        s.freeze(s.ledger.Files(s.ledger.OUTPUT, job).record, record)
        s.freeze(
            s.HEARD / f"{i:04d}.json",
            {
                "text": "same" if success else "",
                "pcm": "same" if success else None,
                "job": i,
            },
        )
    assert len(s.audio_seal(tasks)["files"]) == 3
    for field, value in (
        ("text", "different"),
        ("text", ["same"]),
        ("job", 2),
        ("pcm", "other"),
    ):
        bad = {"text": "same", "pcm": "same", "job": 1}
        bad[field] = value
        (s.HEARD / "0001.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            s.audio_seal(tasks)
