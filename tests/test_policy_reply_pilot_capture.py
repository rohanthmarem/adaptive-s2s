import hashlib
import io
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from policy_reply_pilot import capture, index, sha


def test_pair_checks_reject_changed_orientation_or_cross_group_matches():
    a = {"id": "a", "target": 1, "act": "check", "speaker": "one", "role": "g", "text": "up"}
    b = a | {"id": "b", "target": 0, "act": "acknowledge"}
    assert index.validate_pairs([a, b], [("a", "b")]) == {"a": a, "b": b}
    for pairs in ([("b", "a")], [("a", "b"), ("a", "b")]):
        with pytest.raises(ValueError):
            index.validate_pairs([a, b], pairs)
    for field in ("speaker", "role", "text", "act"):
        with pytest.raises(ValueError):
            index.validate_pairs([a, b | {field: "changed"}], [("a", "b")])


def artificial_clip(tmp_path, monkeypatch):
    monkeypatch.setattr(index, "MAP", tmp_path)
    monkeypatch.setattr(capture, "LOCK", tmp_path / "lock.json")
    capture.LOCK.write_text("{}")
    raw = io.BytesIO()
    with wave.open(raw, "wb") as f:
        f.setparams((1, 2, 20000, 0, "NONE", ""))
        f.writeframes(b"\x01\x00" * 4000)
    key = "1" * 24
    path = tmp_path / "audio" / f"{key}.wav"
    path.parent.mkdir()
    path.write_bytes(raw.getvalue())
    return {
        "id": key, "sha256": sha(path), "frames": 4000, "sample_rate": 20000, "text": "north",
        "path": f"out/maptask/audio/{key}.wav", "word_spans": [[0, 4000]], "target": 1, "act": "align",
    }


def test_only_verified_train_audio_and_intervals_reach_capture(tmp_path, monkeypatch):
    row = artificial_clip(tmp_path, monkeypatch)
    blind, pcm = index.clip(row)
    assert set(blind) == index.BLIND
    assert pcm == hashlib.sha256(b"\x01\x00" * 4000).hexdigest()
    for change in ({"sha256": "different"}, {"id": "../../unexpected"}, {"label": 1}):
        with pytest.raises(ValueError):
            index.payload(blind | change)
    for change in ({"path": "other.wav"}, {"sample_rate": 16000}, {"word_spans": [[0, 4010]]}):
        with pytest.raises(ValueError):
            index.clip(row | change)


def test_actual_words_are_independent_of_canonical_sensitivity_control(tmp_path, monkeypatch):
    item, _ = index.clip(artificial_clip(tmp_path, monkeypatch))
    calls = []

    def describe(analysis, samples, text, words):
        assert samples.shape == (3200,)
        calls.append((text, words))
        return {"cue": text, "evidence": "good"}

    monkeypatch.setattr(capture, "describe", describe)
    settings = SimpleNamespace(asr_numeric_spacing=False)
    recognizer = SimpleNamespace(words=lambda pcm: [("West.", 0.0, 0.1)])
    result = capture.observe((settings, recognizer, None), item)
    assert calls == [("West.", [("West.", 0.0, 0.1)]), ("north", [("north", 0, 0.2)])]
    assert result["heard"] == "West." and result["actual"]["cue"] != result["reference"]["cue"]
    assert set(result).isdisjoint({"target", "act", "role", "next_act"})


def test_resume_only_accepts_unchanged_ordered_prefix(tmp_path, monkeypatch):
    item, _ = index.clip(artificial_clip(tmp_path, monkeypatch))
    monkeypatch.setattr(capture, "OBSERVED", tmp_path / "local.jsonl")
    record = {"id": item["id"], "source": item["sha256"], "lock": sha(capture.LOCK)}
    capture.OBSERVED.write_text(json.dumps(record) + "\n")
    assert capture.observations([item, item], partial=True) == [record]
    with pytest.raises(ValueError):
        capture.observations([item, item])
    for k in record:
        capture.OBSERVED.write_text(json.dumps(record | {k: "wrong"}) + "\n")
        with pytest.raises(ValueError):
            capture.observations([item], partial=True)


def test_outside_slot_never_builds_a_model(monkeypatch):
    monkeypatch.setenv("DECODE_LIVE_ASR_FROM", "2000-01-01T00:00:00+00:00")
    monkeypatch.setenv("DECODE_LIVE_ASR_UNTIL", "2000-01-01T00:00:10+00:00")
    with pytest.raises(SystemExit, match="Outside approved CPU slot"):
        capture.supervised()


def test_recovery_tightens_pressure_and_preserves_swap_memory_and_time_guards(monkeypatch):
    from policy_reply_pilot.resume import MIB, ResumeGuard, stop

    sample = SimpleNamespace(pressure=1, available=7.4, free=800, used=100)
    assert stop(sample, 8, 2015 * MIB, 3) is None
    assert stop(sample, 8.01, 1024, 60) == "swap_growth"
    assert stop(sample, 7, 2016 * MIB, 55) == "memory_cap"
    assert stop(sample, 0, 1024, 2.9) == "deadline"
    for key, value, reason in (("pressure", 2, "pressure"), ("available", 7.399, "headroom"), ("free", 799, "headroom")):
        assert stop(SimpleNamespace(**(vars(sample) | {key: value})), 0, 1024, 60) == reason
    monkeypatch.setenv("DECODE_LIVE_ASR_FROM", "2000-01-01T00:00:00+00:00")
    monkeypatch.setenv("DECODE_LIVE_ASR_UNTIL", "2099-01-01T00:00:00+00:00")
    guard = ResumeGuard()
    monkeypatch.setattr(guard.slot, "sample", lambda: sample)
    assert guard.observe() == "headroom"
    guard.active = True
    assert guard.observe() is None
    sample.used = 105
    assert guard.observe() is None
    sample.used = 109
    assert guard.observe() == "swap_growth"
    assert guard.growth == 9
