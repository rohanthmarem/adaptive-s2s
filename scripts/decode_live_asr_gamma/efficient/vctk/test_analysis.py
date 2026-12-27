from __future__ import annotations

import json
import os
from collections import Counter
from copy import deepcopy
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest
from decode_live_asr_gamma.efficient.vctk import analysis as a
from decode_live_asr_gamma.efficient.vctk import cohort, study
from decode_live_asr_panel import signature


def trial():
    targets = cohort.draw({f"p{i:03}": "ABCDE"[i % 5] for i in range(70)})
    targets = [t | {"start": 0, "stop": 1025, "ref": 3} for t in targets]
    batches = []
    for block, arm in study.cases():
        timed, scores = [], []
        cpu, ready = (7, 40) if arm == "park4" else (10, 50)
        for target in targets:
            if target["block"] != block:
                continue
            times = dict.fromkeys(a.report.pilot.METRICS, 0.1)
            times.update(
                wall=1025 / 16 + ready, cpu=cpu, ready=ready, service=10, push=4, begin=1, align=3, flush=2,
                slowest_push=2, last_push_lag=1, backlog=5,
            )
            meta = {key: target[key] for key in ("id", "team", "kind")}
            row = meta | {
                "ms": times, "status": "ok", "native_status": "ok", "error": None,
                "text_digest": signature("go over there"), "raw_text_digest": signature("go over there"),
                "output_digest": signature("word-clock"), "accepted": 3, "consumed": 1025, "frames": 3,
                "peak_pending_samples": 512, "stalls": 0, "samples": 1025,
            }
            scores.append({"id": row["id"], **a.score(row, "go over there", ["go", "over", "there"])})
            timed.append(row)
        batches.append({
            "guard": {
                "block": block, "arm": arm, "elapsed_s": 1 + ready / 100, "reaped_cpu_s": cpu,
                "sampled_peak_mib": 100, "sum_rss_bytes": 1000, "supervisor_bytes": 1000,
            },
            "startup": {"ready_ms": 500}, "warmup": "empty", "peak": 1100,
            "process_cpu_ms": 1000 * cpu, "rows": timed, "scores": scores,
        })
    return targets, batches


def test_frozen_order_and_pairing():
    targets, batches = trial()
    assert study.cases() == [(0, "stock"), (0, "park4"), (1, "park4"), (1, "stock")]
    assert len(a.paired(targets, batches)) == 128
    batches[1]["rows"].reverse()
    with pytest.raises(ValueError, match="Unpaired"):
        a.paired(targets, batches)


def test_failure_has_full_reference_cost_and_trailing_words_count():
    words = ["go", "over", "there"]
    row = {"status": "timeout", "raw_text_digest": signature("go over")}
    error = a.score(row, "go over", words)
    assert error["edits"] == error["detail"]["deletions"] == error["ref"] == 3
    assert error["hyp"] == 0
    msg = "Go, over there. Now!"
    row = {"status": "ok", "raw_text_digest": signature(msg), "text_digest": signature(msg)}
    error = a.score(row, msg, words)
    assert error["detail"]["trailing_extra_min"] == error["edits"] == 1
    with pytest.raises(ValueError):
        a.score(row, "go over", words)


def test_speaker_bootstrap_keeps_every_pair_together():
    targets, _ = trial()
    draws = a.resample(targets, "speaker", 30)
    assert np.array_equal(draws, a.resample(targets, "speaker", 30))
    assert draws.shape == (30, 128)
    for draw in draws:
        k = Counter(targets[i]["id"] for i in draw)
        assert all(k[t["team"] + "_001"] == k[t["team"] + "_002"] for t in targets)
        assert set(Counter((targets[i]["block"], targets[i]["channel"], targets[i]["kind"]) for i in draw).values()) == {16}
    assert not np.array_equal(draws, a.resample(targets, "recording", 30))


def test_speaker_cluster_interval_detects_dependence():
    targets, batches = trial()
    pairs = a.paired(targets, batches)
    flags = {}
    for pair in pairs:
        target = pair["target"]
        group = (target["block"], (target["kind"] == "brief") == (target["channel"] == "clean"))
        by_speaker = flags.setdefault(group, {})
        low = by_speaker.setdefault(target["team"], len(by_speaker) % 2)
        pair["park4"]["ms"]["cpu"] = 5 if low else 9
    clustered = a.intervals(pairs, "speaker", 1024)["cpu_ratio"]
    independent = a.intervals(pairs, "recording", 1024)["cpu_ratio"]
    assert clustered[0] < independent[0] < 0.7 < independent[1] < clustered[1]


def test_joint_rule_fails_if_savings_move_to_different_cost(monkeypatch):
    targets, batches = trial()
    monkeypatch.setitem(a.ANALYSIS, "draws", 36)
    result = a.analyze(targets, batches)
    assert result["decision"]["joint"]
    summary, workers = result["subsets"], result["workers"]
    assert summary["all"]["intervals"]["speaker"]["cpu_ratio"] == [0.7, 0.7]
    assert summary["all"]["intervals"]["recording"]["ready_p95_ms"] == [-10, -10]
    assert summary["all"]["systems"]["stock"]["scheduled_frames"] == 128 * 3
    assert summary["all"]["systems"]["stock"]["ms"]["from_file_end"]["median"] == 210
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    for section, key, value in (
        ("brief", "ready", 0.01), ("long", "backlog", 0.1), ("long", "slowest_push", 1),
        ("brief", "queue", 32.1), ("long", "wait", 33),
    ):
        altered = deepcopy(summary)
        altered[section]["delta_ms"][key]["p95"] = value
        assert not a.decision(altered, workers)["joint"]
    for field, value in (("peak_mib", 140), ("start_ms", 610), ("wall_s", 5), ("reaped_cpu_s", 19)):
        altered = deepcopy(workers)
        altered["park4"][field] = value
        assert not a.decision(summary, altered)["joint"]
    summary["all"]["differences"]["output_digest"].append("changed")
    assert not a.decision(summary, workers)["parity"]


def test_word_clock_changes_are_detected_with_same_wer():
    targets, batches = trial()
    batches[1]["rows"][0]["output_digest"] = signature("shifted-clock")
    both = a.comparison(a.paired(targets, batches), False)
    assert len(both["differences"]["output_digest"]) == 1
    assert not both["differences"]["text_digest"] and not both["differences"]["score"]


def test_private_scores_and_timings_reconcile(tmp_path, monkeypatch):
    targets, batches = trial()
    monkeypatch.setattr(study, "observations", lambda *args: tmp_path / "private.jsonl")
    monkeypatch.setattr(cohort, "references", lambda: dict.fromkeys(("long", "brief"), ["go", "over", "there"]))
    data = batches[0]
    logs = [
        {
            "id": row["id"], "raw": "go over there", "errors": score,
            "timing": {k: v for k, v in row.items() if k not in ("id", "team", "kind")},
        } for row, score in zip(data["rows"], data["scores"], strict=True)
    ]
    path = study.observations()
    path.write_text("".join(json.dumps(line) + "\n" for line in logs))
    data["journal"] = study.s.digest(path)
    study.confirm_raw(data, 0, "stock")
    data["scores"][0]["edits"] = 1
    with pytest.raises(ValueError, match="Unreconciled"):
        study.confirm_raw(data, 0, "stock")
    path.write_text("")
    with pytest.raises(ValueError, match="Changed measurements"):
        study.confirm_raw(data, 0, "stock")


def test_input_sample_count_and_odd_final_frame(monkeypatch):
    targets, _ = trial()
    monkeypatch.setattr(study, "rows", lambda block: [r for r in targets if r["block"] == block])
    assert study.budget(0) == 64 * (1 + 1025 / 16000) + 7
    with pytest.raises(ValueError):
        cohort.validate_order(targets[:-1])
    assert study.DESIGN["timeout_s"] == 1
    assert study.d.panel.PAD == cohort.PAD == 2560


def test_direct_worker_rejected_before_build(monkeypatch):
    monkeypatch.delenv(study.d.first.PREFIX + "PARENT", raising=False)
    monkeypatch.setattr(study.run, "child", lambda *args: pytest.fail("Unexpected worker"))
    with pytest.raises(SystemExit, match="supervisor"):
        study.worker(0, "park4")


def test_guarded_worker_keeps_raw_hypotheses_out_of_results(tmp_path, monkeypatch):
    target = {"id": "p500_001", "team": "p500", "kind": "brief"}
    slot = (datetime.now(UTC), datetime.now(UTC))
    seal = tmp_path / "seal.json"
    study.s.freeze(seal, {"slot": [t.isoformat() for t in slot]})
    destination = tmp_path / "result.json"
    monkeypatch.setattr(study, "SEAL", seal)
    monkeypatch.setattr(study.d, "slot", lambda: slot)
    monkeypatch.setattr(study, "rows", lambda b: [target])
    monkeypatch.setattr(study, "observations", lambda *args: tmp_path / "private.jsonl")
    monkeypatch.setattr(cohort, "references", lambda: {"brief": ["go", "over", "there"]})
    monkeypatch.setattr(cohort, "audio", lambda item: np.zeros(511))
    monkeypatch.setenv(study.d.first.PREFIX + "PARENT", str(os.getppid()))
    monkeypatch.setenv(study.d.first.PREFIX + "RESULT", str(destination))
    monkeypatch.setattr(os, "getpgrp", os.getpid)
    raw = "go over"
    result = {"raw_text_digest": signature(raw), "text_digest": signature(raw), "status": "ok"}
    monkeypatch.setattr(study.capture, "measure", lambda *args, **kwargs: result)

    def synthetic(action, block, arm):
        assert action == "worker" and arm == "park4"
        meter = SimpleNamespace(next_turn=SimpleNamespace(finished_text=raw))
        study.capture.measure(None, meter, np.zeros(16000), paced=False)
        assert study.capture.threads is study.thread_count.threads
        item, = study.capture.d.rows(block)
        audio = study.capture.observe.samples(item, "development")
        assert len(audio) == 511
        timed = study.capture.measure(None, meter, audio)
        study.s.freeze(destination, {"rows": [target | timed]})

    monkeypatch.setattr(study.run, "child", synthetic)
    study.worker(0, "park4")
    published = study.s.read(destination)
    study.confirm_raw(published, 0, "park4")
    assert raw not in destination.read_text()
    assert raw in study.observations().read_text()
    assert len(published["scores"]) == 1
    assert published["scores"][0]["detail"]["trailing_missing"] == 1
