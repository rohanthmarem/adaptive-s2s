from __future__ import annotations

import os
import sys
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import decode_live_asr_panel as panel
import decode_live_asr_study as first
from decode_live_asr_gamma.cpu import capture as c
from decode_live_asr_gamma.cpu import design as d
from decode_live_asr_gamma.cpu import report as r
from decode_live_asr_gamma.cpu import run
from decode_live_asr_gamma.pipeline import Final
from spoken_reasoning import digest, write_json

from inkling_duplex.speech import RecognizedSpeech
from inkling_duplex.streaming_asr import StreamingAdapter

SPEECH = RecognizedSpeech("yes", (("yes", 0.0, 0.03),))
SAMPLES = 583


class Model:
    def __init__(self, failure=None):
        self.failure = failure
        self.audio = []
        self.ids = []
        self.cancelled = 0

    def begin(self):
        if self.failure == "begin":
            raise ValueError("Broken stream")
        self.ids.append(get_ident())
        return self

    def push(self, block):
        self.audio.append(block)
        self.ids.append(get_ident())

    def finish_text(self):
        if self.failure == "timeout":
            Event().wait(0.065)
        return SPEECH.text

    def finish(self):
        return Final(SPEECH, self.failure or "ok")

    def cancel(self):
        self.cancelled += 1

    def close(self):
        self.ids.append(get_ident())


def reference(key="clip", kind="long"):
    return {
        "id": key,
        "team": "team_1",
        "kind": kind,
        "start": 100,
        "stop": 100 + SAMPLES,
        "text_digest": panel.signature(SPEECH.text),
        "output_digest": panel.signature([SPEECH.text, SPEECH.words]),
    }


def identify(row):
    return {k: row[k] for k in ("id", "team", "kind")}


def test_pilot_uses_only_the_preregistered_development_set():
    rows = d.gamma.stage_rows(d.gamma.DEV)
    blocks = d.choose(rows)
    assert blocks == d.choose(rows[::-1])
    assert [sum(r["stop"] - r["start"] for r in b) for b in blocks] == [468320, 475040]
    assert all(len({r["team"] for r in b}) == 4 for b in blocks)
    assert all([r["kind"] for r in b] == ["main", "brief", "long", "brief"] * 2 for b in blocks)
    assert len({r["team"] for b in blocks for r in b}) == 8
    assert [arm for _, arm in d.cases()] == d.ORDER + d.ORDER[::-1]


def test_threads_are_cleared_between_runs(monkeypatch):
    monkeypatch.setenv(d.SINGLE, "override")
    for arm in d.ORDER:
        env = run.environment(arm, "result")
        assert env.get(d.SINGLE) == ("1" if arm in {"single", "single_defer"} else None)
        assert all(env[k] == "1" for k in first.THREAD_LIMITS)
        assert env["ONNX_PROVIDER"] == "CPUExecutionProvider" and env["CUDA_VISIBLE_DEVICES"] == ""
        assert env["HF_HUB_OFFLINE"] == "1" and os.environ[d.SINGLE] == "override"
        assert env[first.PREFIX + "PARENT"] == str(os.getpid())


def test_control_uses_only_original_factory(monkeypatch):
    factory = Mock(return_value=Model())
    monkeypatch.setattr(c.observe, "build", factory)
    for arm in ("control", "single"):
        assert c.build(arm) is factory.return_value
        factory.assert_called_with("gamma_text")


def test_window_and_completion_are_both_required(monkeypatch, tmp_path):
    clock = Mock()
    monkeypatch.setattr(d, "datetime", clock)
    monkeypatch.setattr(d.run, "result_path", lambda _: tmp_path / "external.json")
    for stamp in (d.START - timedelta(microseconds=1), d.END):
        clock.now.return_value = stamp
        with pytest.raises(SystemExit, match="Outside"):
            d.authorize()
    clock.now.return_value = d.START
    with pytest.raises(SystemExit, match="External"):
        d.authorize()
    (tmp_path / "external.json").write_text("never-read")
    for key in ("FROM", "UNTIL"):
        monkeypatch.setenv(first.PREFIX + key, "unset")
    d.authorize()
    assert os.environ[first.PREFIX + "UNTIL"] == d.END.isoformat()


def test_measure_includes_worker_and_final_remainder_without_revising_output():
    model = Model()
    meter = c.Meter(model)
    adapter = StreamingAdapter(meter)
    pcm = np.linspace(-0.1, 0.1, SAMPLES, dtype=np.float32)
    target = reference()
    try:
        row = identify(target) | c.measure(adapter, meter, pcm)
    finally:
        adapter.close()
    r.check_row(row, target)
    assert model.cancelled == 1
    assert get_ident() not in model.ids and len(set(model.ids)) == 1
    assert [len(b) for b in model.audio] == [512, 71]
    assert np.array_equal(np.concatenate(model.audio), pcm)
    assert row["status"] == "ok"
    assert row["output_digest"] == target["output_digest"]
    assert 0 < row["ms"]["ready"] < row["ms"]["wall"]
    assert row["ms"]["backlog"] >= row["ms"]["wait"] >= 0
    assert adapter.counts == {"ok": 1}


@pytest.mark.parametrize(
    ("failure", "reason"), [("begin", "decoder_error"), ("timeout", "timeout"), ("no_path", "no_path")]
)
def test_declines_charge_drain_time_and_cannot_become_matches(failure, reason):
    model = Model(failure)
    meter = c.Meter(model)
    adapter = StreamingAdapter(meter, timeout_s=0.02)
    target = reference()
    pcm = np.zeros(SAMPLES, np.float32)
    try:
        row = identify(target) | c.measure(adapter, meter, pcm)
        assert row["status"] == reason
        assert row["output_digest"] is row["text_digest"] is None
        r.check_row(row, target)
        stats = r.summarize([row], [target])
        assert stats["word_clock_matches"] == 0
        assert stats["nonmatching_ids"] == [target["id"]]
        if reason == "timeout":
            assert row["ms"]["after_decision"] > 0 and model.cancelled == 1
            assert row["ms"]["flush"] > row["ms"]["stop"]
        model.failure = None
        ok = c.measure(adapter, meter, pcm)
        assert ok["output_digest"] == target["output_digest"]
    finally:
        adapter.close()


def fake_row(target, cpu=10.0):
    ms = dict.fromkeys(r.METRICS, 1.0)
    ms.update(cpu=cpu, wall=SAMPLES / 16 + 7.5, ready=7.5, service=4.0, backlog=4.0)
    return identify(target) | {
        "ms": ms,
        "status": "ok",
        "error": None,
        "native_status": "ok",
        "text_digest": target["text_digest"],
        "raw_text_digest": target["text_digest"],
        "output_digest": target["output_digest"],
        "samples": SAMPLES,
        "frames": 2,
        "accepted": 2,
        "consumed": SAMPLES,
        "peak_pending_samples": 512,
        "stalls": 0,
    }


@pytest.mark.parametrize(
    "field", ["clock", "text", "decline", "late", "tail", "cpu", "backlog", "baseline", "none"]
)
def test_each_screen_is_independently_required(field):
    targets = [reference(str(i)) for i in range(8)]
    before = [fake_row(t) for t in targets]
    after = [fake_row(t, 7.5) for t in targets]
    for x in after:
        x["ms"]["backlog"] = 3
    if field == "clock":
        after[0]["output_digest"] = panel.signature(["yes", (("yes", 0, 0.02),)])
    if field == "text":
        after[0]["text_digest"] = panel.signature("no")
    if field == "decline":
        after[0].update(status="empty", native_status="empty", text_digest=None, output_digest=None)
    if field == "late":
        for x in after[:5]:
            x["ms"]["ready"] += 0.01
    if field == "tail":
        after[-1]["ms"]["ready"] += 0.1
    if field == "cpu":
        after[0]["ms"]["cpu"] += 0.01
    if field == "backlog":
        after[0]["ms"]["backlog"] += 0.01
    if field == "baseline":
        before[-1]["output_digest"] = "2" * 64
    base = r.summarize(before, targets)
    candidate = r.summarize(after, targets)
    decision = r.screen({"all": base, "main": base}, {"all": candidate, "main": candidate})
    assert decision["pass"] is (field == "none")
    if field == "tail":
        assert decision["tests"]["main_median_ready"]
        assert not decision["tests"]["main_p95_ready"]


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setattr(d, "RESULT", tmp_path / "summary.json")
    monkeypatch.setattr(d, "SEAL", tmp_path / "plan.json")
    rows = [[reference(str(i) + "a", "long"), reference(str(i) + "b", "brief")] for i in (0, 1)]
    write_json(d.SEAL, {"blocks": rows})
    guard = SimpleNamespace(remaining=99, require=Mock(), start=Mock())
    monkeypatch.setattr(d.policy, "Guard", lambda: guard)
    monkeypatch.setattr(d, "authorize", Mock())
    monkeypatch.setattr(d, "confirm", Mock())

    def supervise(block, arm, path, guard):
        batch = [fake_row(target) for target in rows[block]]
        payload = {
            "startup": {"load_ms": 125, "ready_ms": 250, "cpu_ms": 320, "threads": 2, "threads_after": 3},
            "peak": 50 * 2**20,
            "adapter_counts": {"empty": 1, "ok": 2},
            "warmup": "empty",
            "rows": batch,
            "process_cpu_ms": 350,
        }
        write_json(path, payload)
        order = d.cases().index((block, arm))
        return {
            "arm": arm,
            "block": block,
            "start": (d.START + timedelta(seconds=10 + 2 * order)).isoformat(),
            "end": d.END.isoformat(),
            "elapsed_s": 1.0,
            "status": 0,
            "stop": None,
            "min_available_gib": 7.42,
            "min_swap_free_mib": 880,
            "pressure": 1,
            "swap_growth_mib": 0,
            "sampled_peak_mib": 52,
            "supervisor_bytes": 45 * 2**20,
            "sum_rss_bytes": 50 * 2**20,
            "rss_at_peak_bytes": [50 * 2**20],
            "processes": 1,
        }

    monkeypatch.setattr(run, "supervise", Mock(side_effect=supervise))
    return guard


def test_report_roundtrips_and_rejects_falsified_counters(study):
    run.run()
    assert run.supervise.call_count == 8
    study.start.assert_called_once()
    run.run()
    assert run.supervise.call_count == 8
    assert r.collect() == panel.read(d.RESULT)
    assert r.collect()["systems"]["control"]["main"]["n"] == 2
    batch = panel.read(d.path(1, "single"))
    assert batch["seal"] == digest(d.SEAL)
    bad = deepcopy(batch)
    bad["rows"][0]["ms"]["wall"] = 100
    bad["fingerprint"] = panel.signature(bad["rows"])
    with pytest.raises(ValueError, match="receipt"):
        r.validate(bad, 1, "single")
    batch["guard"]["swap_growth_mib"] = 8.01
    with pytest.raises(ValueError, match="guard"):
        r.validate(batch, 1, "single")


def test_guard_failure_has_no_retry_or_replacement(study):
    run.supervise.side_effect = None
    run.supervise.return_value = {"stop": "headroom", "status": -9}
    with pytest.raises(SystemExit, match="Interrupted"):
        run.run()
    with pytest.raises(ValueError, match="rerun"):
        run.run()
    assert run.supervise.call_count == 1 and not d.RESULT.exists()
    assert panel.read(d.path(0, "control").with_suffix(".interrupted.json"))["stop"] == "headroom"


def test_control_failure_preserves_measured_tradeoffs():
    target = reference()
    before = fake_row(target)
    before.update(status="decoder_error", native_status=None, text_digest=None, output_digest=None)
    before["ms"].update(backlog=0, wait=0, last_push_lag=0)
    base = r.summarize([before], [target])
    now = r.summarize([fake_row(target, cpu=5)], [target])
    result = r.screen({"all": base, "main": base}, {"all": now, "main": now})
    assert result["ratios"]["main_p95_backlog"] is None
    assert result["ratios"]["all_cpu"] == 0.5
    assert not result["pass"] and not result["exact_parity"]


def test_reordered_batches_do_not_qualify(study):
    run.run()
    path = d.path(1, "single")
    record = panel.read(path)
    record["guard"]["start"] = panel.read(d.path(1, "defer"))["guard"]["start"]
    write_json(path, record)
    with pytest.raises(ValueError, match="reordered"):
        r.collect()


@pytest.mark.parametrize("arm", ["defer", "single_defer"])
def test_deferred_factory_preserves_encoder_and_timing_head(monkeypatch, arm):
    torch = Mock()
    runtime = Mock()
    head = Mock()
    decoder = Mock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "adaptive_s2s.affect_runtime", SimpleNamespace(AffectRuntime=runtime))
    monkeypatch.setitem(
        sys.modules, "adaptive_s2s.word_focus", SimpleNamespace(encoder_digest=lambda p: str(p))
    )
    monkeypatch.setattr(c, "TickAlignment", head)
    monkeypatch.setattr(c, "Moonshine", decoder)
    model = c.build(arm)
    torch.set_num_threads.assert_called_once_with(1)
    torch.set_num_interop_threads.assert_called_once_with(1)
    bundle = Path("out/encoder_v6/gamma232")
    runtime.load.assert_called_once_with(bundle)
    head.load.assert_called_once_with(Path("out/encoder_v6/alignment/fit_gamma232/ami.npz"), str(bundle))
    assert model.runtime is runtime.load.return_value and model.head is head.load.return_value
    decoder.assert_called_once_with(
        True,
        {
            "ort_providers": "CPU",
            "word_timestamps": False,
            "vad_threshold": 0.0,
            "decode_incomplete_lines": "false",
        },
    )


def test_worker_preserves_rows_and_counters_and_closes(monkeypatch, study, tmp_path):
    path = tmp_path / "result"
    model = Model()
    monkeypatch.setattr(c, "build", lambda arm: model)
    monkeypatch.setattr(c.observe, "samples", lambda row, phase: np.zeros(SAMPLES, np.float32))
    monkeypatch.setattr(os, "getpgrp", os.getpid)
    monkeypatch.setattr(os, "getpriority", lambda *args: 19)
    monkeypatch.setattr(first, "slot_end", Mock())
    monkeypatch.setattr(c, "threads", lambda: 3)
    env = run.environment("single", path)
    for key in (*first.THREAD_LIMITS, "CUDA_VISIBLE_DEVICES", "ONNX_PROVIDER", first.PREFIX + "RESULT"):
        monkeypatch.setenv(key, env[key])
    monkeypatch.setenv(first.PREFIX + "PARENT", str(os.getppid()))
    monkeypatch.setenv(first.PREFIX + "ORIGIN", str(c.perf_counter_ns()))
    monkeypatch.delenv(d.SINGLE, raising=False)
    with pytest.raises(SystemExit, match="Unexpected"):
        c.worker(0, "single")
    monkeypatch.setenv(d.SINGLE, "1")
    c.worker(0, "single")
    result = panel.read(path)
    assert result["adapter_counts"] == {"ok": 3}
    assert model.cancelled == 3
    assert all(t != get_ident() for t in model.ids)
    for row, gold in zip(result["rows"], d.rows(0), strict=True):
        r.check_row(row, gold)
        assert row["output_digest"] == gold["output_digest"]
