import numpy as np
import pytest
import torch

from adaptive_s2s.continuous_events import CueHead
from scripts import v6_packet_gate as gate
from scripts import v6_packet_predict as predict
from scripts import v6_packet_score as score
from scripts import v6_packet_train as train
from scripts.v6_packet_fit import objectives, train_router
from scripts.v6_packet_methods import Signal


def tiny():
    head = CueHead(6, "temporal", channels=4).eval()
    rng = np.random.default_rng(88)
    tracks = [
        Signal(str(i), rng.normal(size=(65 + i, 6)).astype("e"), np.zeros(65 + i), rng.random((65 + i, 2)))
        for i in range(5)
    ]
    return head, tracks


def test_deny_held_annotations_to_pilot():
    for split in ("test", "sbc", "test_alt"):
        with pytest.raises(ValueError, match="only accepts"):
            gate.development({}, split)


def test_commit_required_for_pilot_and_predictions(tmp_path, monkeypatch):
    hold = tmp_path / "packet.json"
    hold.write_text("{}")
    monkeypatch.setattr(gate.subprocess, "check_output", lambda *a, **kw: b'{"other":true}')
    with pytest.raises(ValueError, match="Uncommitted"):
        gate.committed(hold)


def test_arm_comparison_parameters_include_matching_methods_in_both_modes():
    expected = set(predict.PLAN["methods"])
    assert predict.methods_used({"methods": {}}) == expected - {"learned", "acoustic"}
    assert predict.methods_used({"methods": {"acoustic", "learned"}}) == expected


def test_checkpoint_selection_runs_replay_both_arms_no_reference_labels_needed():
    head, tracks = tiny()
    cost, stats = objectives(tracks, head)
    assert stats["ticks"] == sum(len(x.hidden) for x in tracks)
    hidden = {t.name: t.hidden for t in tracks}
    assert cost["0"]["acoustic"].shape == (14, 4, 4)
    for method in ("acoustic", "learned"):
        predictions = []

        def evaluate(router):
            predictions.append(router(tracks[-1].hidden))
            return {"macro": (0.3, 0.61, 0.61, 0.42)[len(predictions) - 1]}

        report, checkpoint = train_router(head, method, hidden, cost, evaluate)
        assert report["epoch"] == 2 and train.best(report["curve"]) == 1
        assert all(torch.isfinite(v).all() for v in checkpoint.values())
        assert len(predictions) == 4


def test_capture_uses_only_audio_payload_and_rejects_corrupted_release():
    head, tracks = tiny()
    settings = {m: {} for m in ("dense", "uniform2", "uniform4", "jitter", "offset")}
    table, stats = predict.capture(tracks[0], head, settings)
    predict.check(table, stats, set(settings), 65, 6)
    for k, v in (("dense", np.nan), ("offset_ends", 0), ("jitter_released", 0), ("uniform4_released", 4)):
        bad = {**table, k: table[k].copy()}
        bad[k][0] = v
        with pytest.raises(ValueError):
            predict.check(bad, stats, set(settings), 65, 6)
    with pytest.raises(ValueError):
        predict.check(table, stats, set(settings) | {"other"}, 65, 6)


def test_segment_deadline_uses_only_packets_already_emitted():
    spans = np.array([[0, 4], [0, 5], [3, 8], [3, 9]])
    scores = np.arange(10, dtype=np.float32)[:, None]
    clock = score.Timeline(np.array([4, 8, 10]), np.array([4, 8, 9]))
    p = score.segment_predictions(spans, scores, clock)
    np.testing.assert_array_equal(p["aligned"][:, 0], [5, 6, 9, 9])
    np.testing.assert_array_equal(p["delivered"][:, 0], [0, 3, 0, 7])


def test_timing_summary_weights_recordings_by_ticks_and_separates_release_tails():
    head, rows = tiny()
    records = {}
    for row in rows:
        _, clock = predict.capture(row, head, {"uniform4_late": {}})
        records[row.name] = clock["uniform4_late"]
    summary = score.combine_times(records)
    assert summary["ticks"] == 335
    assert summary["packets"] == 86
    assert summary["delay_ms"] == {"p50": 160, "p95": 320, "max": 320}
    assert summary["bytes"] == 86 * 13


def test_primary_gates_all_teams_and_rate_and_preserves_ineligible_result():
    primary = {"wins": 5, "interval": [0.001, 0.01], "delta": 0.004}
    data = {
        "clock": {"uniform4": {"packets": 10000}, "learned": {"packets": 10001}},
        "metrics": {"2": {"vs": {"uniform4": {"macro": primary}}}},
    }
    results = {"small_temporal": {"test": data}}
    assert score.primary(results)["qualified"]
    data["clock"]["learned"]["packets"] = 10015
    assert not score.primary(results)["qualified"]
    data["clock"]["learned"]["packets"] = 10001
    primary["wins"] = 4
    assert not score.primary(results)["qualified"]
    del data["clock"]["learned"]
    assert not score.primary(results)["evaluated"]


def test_mismatched_seal_blocks_annotation_load(monkeypatch):
    monkeypatch.setattr(gate, "committed", lambda path: {"x": 1})
    monkeypatch.setattr(train, "selected", lambda: ({}, {}))
    monkeypatch.setattr(predict, "seal", lambda *args: {"x": 2})
    monkeypatch.setattr(score, "tracks", lambda *args: pytest.fail("labels opened"))
    with pytest.raises(ValueError, match="Changed packet predictions"):
        score.run()
