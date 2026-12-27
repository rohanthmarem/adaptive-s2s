import copy
import hashlib

import numpy as np
import pytest


def panel():
    return [{"speaker": f"actor{i % 13:02}", "audio_path": f"clip-{i}.wav"} for i in range(50)]


def test_schedule_is_balanced_at_speaker_level_and_reverses_arm_order():
    from scripts import v6_audio_playback as run

    clips = panel()
    blocks = list(run.schedule(clips))
    assert len(blocks) == 10
    assert [arm for arm, _ in blocks[:5]] == list(reversed([arm for arm, _ in blocks[5:]]))
    for arm in run.ARMS:
        ids = [group for name, group in blocks if name == arm]
        assert sorted(ids[0] + ids[1]) == list(range(50))
        a, b = [{clips[i]["speaker"] for i in g} for g in ids]
        assert len(a | b) == 13 and not a & b
    assert blocks == list(run.schedule(clips))
    with pytest.raises(ValueError):
        list(run.schedule(clips[:-1]))


def fixture():
    user = np.linspace(-0.1, 0.2, 2103, dtype=np.float32)
    agent = np.zeros(48000, np.float32)
    agent[32000:45000] = 0.3
    request = {
        "status": "spoken_candidate",
        "input_samples": 2015,
        "limited": False,
        "forward_seconds": 0.3,
        "encoder_seconds": 0.019,
        "first_token_seconds": 0.069,
        "tick_source": "shared",
        "audio_tokens": 1,
        "generated_count": 3,
        "ignored_tail_samples": 735,
        "prompt_tokens": 8,
        "control": "audio",
        "arm": "paired",
        "backend": "mlx",
    }
    summary = {
        "events": [{"type": "endpoint", "heard": "Yes.", "t": 0.93, "cue_suffix": ""}],
        "timings": [{"kind": "tts", "seconds": 0.02}],
        "streaming_turns": [
            {"status": "ok", "start_sample": 88, "received": 2015, "consumed": 2015}
        ],
        "history": [
            {"text": "Yes.", "role": "user", "cue_suffix": ""},
            {"role": "assistant", "text": "Good.", "cue_suffix": ""},
        ],
        "endpoint_to_audio_s": [0.4],
        "last_voice_to_audio_s": [1.008],
    }
    trace = {
        "samples": hashlib.sha256(user[88:].tobytes()).hexdigest(),
        "tokens": "c" * 64,
        "prompt": "f" * 64,
        "slots": "e" * 64,
        "n": 2015,
    }
    return summary, [request], [trace], user, agent


def test_recount_uses_both_clocks_and_checks_unpadded_samples():
    from scripts import v6_audio_report as report

    data = fixture()
    row = report.measure(*data)
    assert row["ok"] and row["endpoint"] == 0.4 and row["voice"] == 1.008
    assert row["onset"] == pytest.approx(32000 / 24000 - 0.93)
    assert row["tick_source"] == "shared" and row["exact_pcm"]
    assert "Good." not in str(row)
    data[3][-1] += 0.000001
    with pytest.raises(ValueError):
        report.measure(*data)


def test_truncation_barge_in_silence_and_missing_turns_all_keep_timeout():
    from scripts import v6_audio_report as report

    for index in range(7):
        data = fixture()
        s, r, tr, _, wav = data
        if index == 0:
            r[0]["limited"] = True
        elif index == 1:
            s["events"].append({"type": "barge_in"})
        elif index == 2:
            wav[:] = 0
        elif index == 3:
            r[0]["status"] = "revoked"
        elif index == 4:
            s["endpoint_to_audio_s"] = []
        elif index == 5:
            s["history"][-1]["text"] = ""
        else:
            s["history"] = []
            r.clear()
            tr.clear()
        row = report.measure(*data)
        assert not row["ok"]
        assert row["endpoint"] == 12 and row["voice"] == 12


def test_unchanged_clock_mismatch_is_a_hard_error():
    from scripts import v6_audio_report as report

    for index in range(4):
        data = fixture()
        s, r, _, _, _ = data
        if index == 0:
            s["history"][0]["cue_suffix"] = "extra"
        elif index == 1:
            r[0]["audio_tokens"] = 2
        elif index == 2:
            s["streaming_turns"][0]["consumed"] -= 1
        else:
            s["endpoint_to_audio_s"] = [float("nan")]
        with pytest.raises(ValueError):
            report.measure(*data)


def test_paired_bootstrap_uses_actors_and_requires_token_parity():
    from scripts import v6_audio_report as report

    a = report.measure(*fixture())
    x = [dict(a, endpoint=0.2) for _ in range(50)]
    y = [dict(a, endpoint=0.5) for _ in range(50)]
    actors = [r["speaker"] for r in panel()]
    same = report.compare(x, y, actors)
    assert same["endpoint"]["delta"] == pytest.approx(-0.3)
    assert same["endpoint"]["ci"] == pytest.approx([-0.3, -0.3])
    assert same["same_tokens"] == same["same_samples"] == 50
    y = copy.deepcopy(y)
    y[0]["tokens"] = "b" * 64
    y[1]["ok"] = False
    assert report.compare(x, y, actors)["same_tokens"] == 48
    with pytest.raises(ValueError):
        report.compare(x, y[:-1], actors)


def test_reserved_replay_cannot_be_retried(tmp_path):
    from scripts import v6_audio_playback as run

    folder = tmp_path / "one"
    run.reserve(folder, {"id": "x"})
    with pytest.raises(FileExistsError):
        run.reserve(folder, {"id": "x"})
    assert run.inspect_attempt(folder, {"id": "x"}) == "interrupted"
    with pytest.raises(ValueError):
        run.inspect_attempt(folder, {"id": "y"})


def test_joint_gate_needs_both_latency_and_generation_identity():
    from scripts import v6_audio_report as report

    actors = [r["speaker"] for r in panel()]
    row = report.measure(*fixture())
    arms = {
        "endpoint_float": "endpoint",
        "stream_int8": "shared",
        "replay_int8": "replay",
        "zero": "endpoint",
        "text": "text",
    }
    table = {
        arm: [dict(row, tick_source=src, endpoint=0.2 if src == "shared" else 0.4) for _ in actors]
        for arm, src in arms.items()
    }
    assert report.contrasts(table, actors)["pass"]
    table["replay_int8"][0]["tokens"] = "a" * 64
    assert not report.contrasts(table, actors)["pass"]
    table["replay_int8"][0]["tokens"] = row["tokens"]
    table["stream_int8"][1] = report.failed("interrupted")
    outcome = report.contrasts(table, actors)
    assert not outcome["pass"]
    assert outcome["arms"]["stream_int8"]["valid"] == 49
    assert outcome["arms"]["stream_int8"]["capped"]["endpoint"]["mean"] == pytest.approx(
        (49 * 0.2 + 12) / 50
    )


def test_complete_and_interrupted_attempts_are_immutable(tmp_path):
    import json

    from scripts import v6_audio_playback as run

    ident = {"index": 8, "arm": "stream_int8"}
    folder = tmp_path / "trial"
    assert run.inspect_attempt(folder, ident) == "unseen"
    run.reserve(folder, ident)
    for name in run.SKIP:
        (folder / name).write_bytes(b"recorded")
    stamp = {"files": {name: run.ps.digest(folder / name) for name in run.SKIP}}
    (folder / "completed.json").write_text(json.dumps(stamp))
    assert run.inspect_attempt(folder, ident) == "complete"
    (folder / "turns.wav").write_bytes(b"changed")
    with pytest.raises(ValueError):
        run.inspect_attempt(folder, ident)
