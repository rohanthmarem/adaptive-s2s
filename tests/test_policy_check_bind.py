import json
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from inkling_duplex.policy_check import CheckPlanner
from inkling_duplex.policy_check_hidden import (
    EndProjection,
    HiddenCheckPlanner,
    fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/policy/check.json"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from policy_check_bind import (
    checkpoint_cache,
    compare,
    graph_match,
    match_weights,
    replay,
)
from policy_check_hidden import FrozenCache


def test_one_bound_projection_supports_torch_and_onnx_without_double_bias(tmp_path):
    pt = tmp_path / "weights.pt"
    graph = tmp_path / "ticks.onnx"
    pt.write_bytes(b"source")
    graph.write_bytes(b"compressed")
    data = json.loads((ROOT / "experiments/policy/check_hidden_sbc.json").read_text())
    data.update(encoder_sha256=fingerprint(pt), graph_sha256=fingerprint(graph))
    original = data["combined"]["bias"]
    data["oof"]["lower_budget"]["combined"]["offset"] = -1.0
    for source in (pt, graph, tmp_path, graph):
        planner = HiddenCheckPlanner.from_bound(data, encoder=source, baseline=BASE, conservative=True)
        assert planner.combined.bias == original - 1.0
    assert data["combined"]["bias"] == original
    with pytest.raises(ValueError, match="baseline"):
        HiddenCheckPlanner.from_bound(data, encoder=tmp_path, baseline=pt)
    graph.write_bytes(b"different")
    with pytest.raises(ValueError, match="encoder"):
        HiddenCheckPlanner.from_bound(data, encoder=tmp_path, baseline=BASE)
    del data["graph_sha256"]
    with pytest.raises(ValueError, match="encoder"):
        HiddenCheckPlanner.from_bound(data, encoder=graph, baseline=BASE)


def test_graph_binding_checks_quantized_channels_against_the_unrounded_source():
    weight = np.array([[1.0, -3.0, 0.6], [4.0, 1.0, -2.1]], np.float32)
    scale = np.abs(weight).max(axis=1) / 127
    weights = {"frame.weight": weight, "frame.bias": np.ones(2)}
    raw = {
        "onnx::MatMul_12_quantized": np.round(weight.T / scale).astype(np.int8),
        "onnx::MatMul_12_scale": scale,
        "onnx::MatMul_12_zero_point": np.zeros(2, np.int8),
        "model.frame.bias": np.ones(2),
    }
    result = match_weights(weights, raw)
    assert result["exact"] == result["int8"] == 1
    assert 0 < result["max_rounding_steps"] < 0.5001
    for key, value in weights.items():
        with pytest.raises(ValueError, match="mismatch"):
            match_weights(weights | {key: value + 0.1}, raw)
    bad = dict(raw)
    bad["onnx::MatMul_12_scale"] = np.full_like(scale, np.nan)
    with pytest.raises(ValueError, match="scale"):
        match_weights(weights, bad)
    with pytest.raises(ValueError, match="unmatched"):
        match_weights({"frame.bias": np.ones(2)}, raw)


def test_training_cache_reuses_only_exact_causal_weights_and_replays_streamed_tensors(tmp_path):
    cfg = EncoderConfig(width=16, layers=2)
    model = StreamingAffect(cfg).requires_grad_(False).eval()
    paths = [tmp_path / f"encoder{i}.pt" for i in range(3)]
    state = {"config": asdict(cfg), "weights": model.state_dict()}
    torch.save(state, paths[0])
    model.head[-1].bias.add_(1)
    torch.save(state, paths[1])
    model.norm.bias.add_(1)
    torch.save(state, paths[2])
    cache = FrozenCache(paths[0], cache=tmp_path)
    frames = np.zeros((24, 42), np.float32)
    frames[:, 33] = np.linspace(-0.25, 0.25, len(frames))
    frames[:, [36, 37, 41]] = 1
    np.save(tmp_path / "a.npy", frames)
    first = cache.steps([frames])[0]
    bound = checkpoint_cache(paths[1], (paths[0],), tmp_path)
    assert bound.cache == cache.cache
    assert bound.info["encoder_sha256"] == fingerprint(paths[1])
    np.testing.assert_array_equal(bound.steps([frames])[0], first)
    different = checkpoint_cache(paths[2], (paths[0],), tmp_path)
    assert different.cache != cache.cache
    assert not np.array_equal(different.steps([frames])[0], first)
    rows = [{"key": "s", "split": "train", "text": "okay", "meeting": "a", "start": 0, "end": 24}]
    data = json.loads((ROOT / "experiments/policy/check_hidden_sbc.json").read_text())
    data["encoder_sha256"] = fingerprint(paths[1])
    for branch in ("standalone", "combined"):
        data[branch]["direction"] = data[branch]["direction"][:16]
    planner = HiddenCheckPlanner.from_bound(data, encoder=paths[1], baseline=BASE)
    report = replay(planner, bound, bound.model, rows, tmp_path)
    assert report["n"] == 1 and report["min_cosine"] == pytest.approx(1)
    assert report["combined"]["changed"] == report["standalone"]["changed"] == 0
    with pytest.raises(ValueError, match="train"):
        replay(planner, bound, bound.model, [rows[0] | {"split": "test"}], tmp_path)


def test_comparison_reports_changed_decisions_and_keeps_weak_evidence_out():
    head = EndProjection([20, 0], 0, 0)
    planner = HiddenCheckPlanner(CheckPlanner.from_file(BASE), head, head)
    frames = np.zeros((8, 42), np.float32)
    frames[:, [36, 37, 41]] = 1
    a, b = np.tile([1, 10], (2, 1)), np.tile([-1, 10], (2, 1))
    rows = [{"text": "okay"}, {"text": "okay", "evidence": "weak"}, {"text": "okay", "active": False}]
    report = compare(planner, ((r, frames, a, b) for r in rows))
    for name in ("combined", "standalone"):
        assert report[name]["changed"] == 1
        assert report[name]["max_score_error"] == 40
    with pytest.raises(ValueError, match="representation"):
        compare(planner, [(rows[0], frames, a, -a)])


def test_exported_tick_graph_matches_all_weights_and_reuses_streamed_hidden_steps(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from export_v6 import export

    cfg = EncoderConfig(width=16, layers=2)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(29)
        model = StreamingAffect(cfg).eval()
    path, bundle = tmp_path / "encoder.pt", tmp_path / "compact"
    torch.save({"config": asdict(cfg), "weights": model.state_dict(), "calibration": {}}, path)
    export(path, bundle)
    direct, graph = (FrozenCache(source, cache=tmp_path) for source in (path, bundle))
    stats = graph_match(direct.model, bundle / "ticks.onnx")
    assert stats["int8"] == 2 + 4 * cfg.layers
    samples = np.random.default_rng(20).normal(size=(21, 42)).astype(np.float32)
    expected = direct.steps([samples])[0]
    actual = graph.steps([samples])[0]
    assert graph.cache != direct.cache
    assert np.linalg.norm(expected - actual) < np.linalg.norm(expected) * 0.1
    with patch.object(graph.model, "encode", side_effect=AssertionError("unexpected inference")):
        np.testing.assert_array_equal(graph.steps([samples])[0], actual)
