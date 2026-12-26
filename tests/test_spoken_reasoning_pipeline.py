import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from subprocess import TimeoutExpired
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import benchmark_spoken_reasoning as bench
import guard_spoken_reasoning as guard
import summarize_spoken_reasoning as summary
from score_spoken_reasoning import case_index, score
from spoken_reasoning import FEATURES, NOISE, OUT, ROOT, digest, frozen


def test_frozen_manifest_and_runtime_identity_are_reproducible():
    rows = frozen()
    assert len(rows) == 1478
    assert sum(r["split"] == "calibration" for r in rows) == 280
    assert sum(r["split"] == "held" and r["condition"] == "spoken" for r in rows) == 204
    assert sum(r["condition"] == "literal" for r in rows) == 178
    records = [{"id": "A", "speaker": "1"}, {"id": "B", "speaker": "2"}]
    with pytest.raises(ValueError):
        bench.match_order(records, records[:1])
    with pytest.raises(ValueError):
        bench.match_order(records, records[::-1])
    with pytest.raises(ValueError):
        bench.match_order(records, [records[0], records[0]])
    with pytest.raises(ValueError):
        bench.match_order(records, [records[0], {"id": "B", "speaker": "1"}])


def test_float_round_trip_preserves_samples_including_over_unit_and_detects_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "OUT", tmp_path)
    samples = np.linspace(-1.125, 1.125, 3200, dtype=np.float32)
    row = {"id": "a", "audio": "example.wav"}
    entry = row | bench.save_audio(row, samples)
    assert np.array_equal(bench.load_audio(entry), samples)
    assert entry["peak"] == 1.125 and entry["over_unit"] > 0
    with pytest.raises(ValueError):
        bench.load_audio(entry | {"pcm_sha256": "bad"})
    with pytest.raises(ValueError):
        bench.load_audio(entry | {"audio_sha256": "bad"})
    with pytest.raises(ValueError):
        bench.save_audio(row, np.zeros(3200, dtype=np.float32))
    with pytest.raises(ValueError):
        bench.save_audio(row, np.full(3200, np.nan, dtype=np.float32))


def test_noise_keeps_the_clean_parent_and_identical_perturbation_direction():
    samples = np.linspace(-0.1, 0.2, 2000, dtype=np.float32)
    original = samples.copy()
    mild, measured = bench.perturb(samples, 8, 178)
    severe, severe_db = bench.perturb(samples, 0, 178)
    assert measured == pytest.approx(8, abs=1e-5) and severe_db == pytest.approx(0, abs=1e-5)
    assert np.allclose((mild - original) * 10 ** (8 / 20), severe - original, atol=1e-6)
    assert np.array_equal(mild, bench.perturb(samples, 8, 178)[0])
    assert not np.array_equal(mild, bench.perturb(samples, 8, 179)[0])
    assert np.array_equal(samples, original)


def test_render_and_transcribe_only_pass_the_expected_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "OUT", tmp_path)
    base = next(r for r in frozen() if r["split"] == "held")
    seen = []

    def synthesize(text, style):
        seen.append((text, style.speed))
        return np.linspace(-0.05, 0.05, 4800, dtype=np.float32)

    tts = SimpleNamespace(engine_speed=lambda rate, voice: rate)
    voice = SimpleNamespace(tts=tts, synthesize=synthesize)
    row = base | bench.render(base, voice, {})
    assert seen == [(base["spoken"], 1.0)]
    assert row["speaker"] == row["voice"] and row["sentence_code"] == row["id"]
    assert row["rank_probe"] is None and row["path"] == str(tmp_path / row["audio"])
    noisy = base | {"id": "noise", "audio": "noisy.wav", "snr_db": 8, "noise_seed": 8}
    mixed = bench.render(noisy, voice, {row["id"]: row})
    assert mixed["clean_pcm_sha256"] == row["pcm_sha256"] and len(seen) == 1
    words = [SimpleNamespace(text=t, start=0, end=0.1, prob=0.9) for t in ("two", " ", "hours")]
    result = SimpleNamespace(text="2 hours", words=words)
    engine = SimpleNamespace(transcribe=lambda audio: result)
    transcript = bench.transcribe(row, engine)
    assert transcript["heard"] == "two hours" and transcript["words"][1]["prob"] == 0.9
    result.words = []
    assert bench.transcribe(row, engine)["heard"] == "2 hours"


def test_checkpointed_workers_resume_without_resynthesizing_or_refitting(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "OUT", tmp_path)
    monkeypatch.setattr(bench, "runtime", lambda split, role: None)
    rows = bench.registered("calibration")[:5]
    monkeypatch.setattr(bench, "registered", lambda split: rows)
    calls = []

    def synthesize(text, style):
        calls.append((text, style.speed))
        return np.linspace(-0.2, 0.2, 3000, dtype=np.float32)

    voice = SimpleNamespace(tts=SimpleNamespace(engine_speed=lambda rate, key: rate), synthesize=synthesize)
    monkeypatch.setattr(bench, "synthesis", lambda: voice)
    bench.worker("render-calibration")
    assert len(calls) == 3
    assert all(t == rows[0]["spoken"] for t, _ in calls)
    public = bench.dataset("calibration")
    assert len(public) == len(rows) and all("heard" not in item for item in public)
    assert public[3]["clean_id"] == public[0]["id"] == public[4]["clean_id"]
    fake = SimpleNamespace(transcribe=lambda audio: SimpleNamespace(text="readout", words=[]))
    monkeypatch.setattr(bench, "recognition", lambda: fake)
    bench.worker("recognize-calibration")
    assert {r["heard"] for r in bench.results("calibration")} == {"readout"}
    monkeypatch.setattr(bench, "synthesis", lambda: pytest.fail("Resumed TTS should use checkpoints"))
    monkeypatch.setattr(bench, "recognition", lambda: pytest.fail("Resumed ASR should use checkpoints"))
    bench.worker("render-calibration")
    bench.worker("recognize-calibration")
    assert bench.dataset("calibration") == public


def test_lock_is_required_before_held_runs_and_rejects_changed_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "OUT", tmp_path)
    monkeypatch.setattr(summary, "LOCK", tmp_path / "cuts.json")
    data = {"cuts": {name: 0 for name in FEATURES}}
    monkeypatch.setattr(summary, "lock_record", lambda: data)
    with pytest.raises(FileNotFoundError):
        summary.calibrated()
    lock = summary.calibrated(create=True)
    assert summary.calibrated() == lock
    data["cuts"]["fact_min"] = 0.8
    with pytest.raises(ValueError):
        summary.calibrated(create=True)


def test_matched_conditions_compare_the_same_questions_and_context_controls():
    conditions = ("spoken", "slow", "fast", *NOISE, "literal")
    rows = []
    for condition in conditions:
        for key in ("swap-0-0", "quote-0-0", "swap-0-1", "quote-0-1"):
            text = case_index()[key].spoken
            if key == "swap-0-0" and condition == "noise0":
                text = case_index()["swap-0-1"].spoken
            rows.append(score(key, text, condition=condition, voice="af_heart"))
    cuts = {name: 0 for name in FEATURES}
    metrics = summary.by_condition(rows, cuts)
    assert metrics["conditions"]["spoken"]["context"]["positive_answer_negative_abstain"] == 2
    assert metrics["conditions"]["noise0"]["numeric_error_types"]["same_multiset_reordered"] == 1
    assert metrics["conditions"]["noise0"]["wrong_after_numeric_flip"] == 1
    assert metrics["conditions"]["noise0"]["operands"]["reversed"] == 1
    assert metrics["conditions"]["noise0"]["text_to_speech"]["wrong"] == 1
    assert json.loads(summary.formatted(metrics)) == metrics
    assert metrics["paired_vs_spoken"]["noise0"]["strict"] == {"gained": 0, "lost": 1, "delta": -0.25}
    assert metrics["paired_vs_spoken"]["noise0"]["wrong"]["gained"] == 1
    assert summary.screening(rows, cuts)["gates"]["noise0"]["no_gate"]["risk"] == 0.5
    with pytest.raises(ValueError):
        summary.matched([rows[0], rows[0]], [rows[4]])


def test_guard_limits_concurrency_and_stops_only_the_guarded_child(tmp_path, monkeypatch):
    env = guard.environment()
    assert env["HF_HUB_OFFLINE"] == "1" and env["ONNX_PROVIDER"] == "CPUExecutionProvider"
    assert all(env[k] == "1" for k in guard.THREAD_LIMITS)
    monkeypatch.setattr(guard, "OUT", tmp_path)
    monkeypatch.setattr(guard, "pressure", lambda: 1)
    monkeypatch.setattr(guard, "usage", lambda pid: SimpleNamespace(
        resident_bytes=1, physical_bytes=1, peak_physical_bytes=(guard.CAP_MIB + 1) * 2**20,
    ))
    proc = SimpleNamespace(pid=42, returncode=None)
    proc.poll = lambda: proc.returncode
    proc.kill = lambda: setattr(proc, "returncode", -signal.SIGKILL)
    proc.wait = lambda timeout: proc.returncode
    with pytest.raises(SystemExit) as error:
        guard.supervise(proc, "test")
    assert error.value.code == 75 and proc.returncode == -signal.SIGKILL
    assert json.loads((tmp_path / "guard.jsonl").read_text())["stop"] == "memory"


def test_transient_memory_pressure_pauses_then_resumes_the_same_worker(tmp_path, monkeypatch):
    levels = iter((2, 1, 1))
    monkeypatch.setattr(guard, "OUT", tmp_path)
    monkeypatch.setattr(guard, "pressure", lambda: next(levels))
    monkeypatch.setattr(guard, "usage", lambda pid: SimpleNamespace(
        resident_bytes=1, physical_bytes=1, peak_physical_bytes=2,
    ))
    sent = []
    proc = SimpleNamespace(pid=42, returncode=None)

    def finish(timeout):
        if sent[-1] == signal.SIGSTOP:
            raise TimeoutExpired("test", timeout)
        proc.returncode = 0
        return 0

    proc.poll = lambda: proc.returncode
    proc.send_signal = sent.append
    proc.wait = finish
    guard.supervise(proc, "test")
    assert sent == [signal.SIGSTOP, signal.SIGCONT]
    assert json.loads((tmp_path / "guard.jsonl").read_text())["pauses"] == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin kernel usage accounting")
def test_native_guard_measures_its_own_process():
    stats = guard.usage(os.getpid())
    assert stats.resident_bytes > 0 and stats.peak_physical_bytes >= stats.physical_bytes > 0
    assert guard.pressure() in (1, 2, 4)


def test_replication_changes_only_local_evidence_paths_and_the_new_calibration_digest(tmp_path):
    from replay_spoken_reasoning import check_protocol

    reference = {"calibration_sha256": "a", "arms": ["spacing"], "prototype_sha256": "abc"}
    local = tmp_path / "local.json"
    changed = reference | {"calibration_sha256": "b"}
    local.write_text(json.dumps(changed))
    check_protocol(reference, local)
    local.write_text(json.dumps(changed | {"arms": ["clock"]}))
    with pytest.raises(ValueError):
        check_protocol(reference, local)
    destination = OUT / "replays"
    destination.mkdir(exist_ok=True, parents=True)
    frozen()
    command = [sys.executable, str(ROOT / "scripts/replay_spoken_reasoning.py"), "prepare"]
    with tempfile.TemporaryDirectory(dir=destination) as work:
        subprocess.run(command + ["--name", Path(work).name], check=True, stdin=subprocess.DEVNULL, timeout=15)
        assert digest(Path(work) / "stimuli.jsonl") == digest(OUT / "stimuli.jsonl")
    for flags in ([], ["--name", "../held"]):
        rejected = subprocess.run(command + flags, stdin=subprocess.DEVNULL, capture_output=True, timeout=15)
        assert rejected.returncode == 2
