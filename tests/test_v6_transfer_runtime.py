import numpy as np
import pytest

from scripts.v6_transfer_runtime import changes, tick_report


def test_affected_classes_and_posteriors_both_matter_after_quantization():
    a = np.array([[0.0, 1.01], [1.0, 0.0]])
    b = np.array([[0.0, 1.0], [0.95, 1.0]])
    score = changes(a, b)
    assert score["argmax_agreement"] == 0.5
    assert score["changed"] == 1
    assert score["mean_probability_error"] < score["worst_probability_error"]
    assert changes(a, a + 45)["worst_probability_error"] < 1e-12
    for broken in [b[:1], b[:, 0], np.full_like(b, np.nan)]:
        with pytest.raises(ValueError):
            changes(a, broken)


def test_report_counts_real_packets_and_any_deadline_miss():
    ticks = tick_report([0.4, 0.5, 81.0], [1.0, 2.0], [2, 1])
    assert ticks["ticks"] == 3
    assert ticks["misses_80ms"] == 1
    assert ticks["tick_ms"]["p50"] == 0.5
    with pytest.raises(ValueError):
        tick_report([2.0], [1.0], [2])
    with pytest.raises(ValueError):
        tick_report([2.0], [np.inf], [1])


def test_graph_receipts_cannot_be_swapped_between_equal_size_models(tmp_path):
    from scripts.v6_transfer_runtime import artifact_digests, verify_identity

    for name in (
        "ticks.onnx",
        "readout.pt",
        "verification.json",
        "int8.npz",
        "test.json",
    ):
        root = tmp_path / "graph" if name not in ("int8.npz", "test.json") else tmp_path
        root.mkdir(exist_ok=True)
        (root / name).write_bytes(name.encode())
    record = {
        "name": "a",
        "source": "sha",
        "rows": "clips",
        "files": artifact_digests(tmp_path),
        "runtime": {"files": 2, "ticks": 9},
    }
    source = {"source": "sha", "rows": "clips"}
    verify_identity(tmp_path, "a", record, source, [4, 5])
    for alteration in (
        {"source": "moved"},
        {"name": "b"},
        {"rows": "other"},
        {"runtime": {"files": 2, "ticks": 8}},
    ):
        with pytest.raises(ValueError):
            verify_identity(tmp_path, "a", record | alteration, source, [4, 5])
    (tmp_path / "graph" / "ticks.onnx").write_bytes(b"bad__.onnx")
    with pytest.raises(ValueError):
        verify_identity(tmp_path, "a", record, source, [4, 5])
