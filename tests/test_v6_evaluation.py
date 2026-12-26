from pathlib import Path

import numpy as np
import pytest
import torch


def test_probability_calibration_on_development(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_evaluate import calibrate, calibrated

    x = np.eye(8)[np.arange(160) % 8] * 1.4
    target = x / 1.4 * 0.8 + 0.2 / 8
    groups = np.array(["cremad"] * 80 + ["ravdess"] * 80)
    result = calibrate(-x, x, target, groups)
    assert result["listener_weight"] > 0.95
    logits = calibrated(-x, x, result)
    np.testing.assert_allclose(torch.softmax(torch.tensor(logits), -1).numpy(), target, atol=1e-4)
    with pytest.raises(ValueError):
        calibrate(x, x, target, groups[:80])


@pytest.mark.parametrize("layered", [False, True])
def test_onnx_dynamic_cache_compares_to_cpu(monkeypatch, tmp_path, layered):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from dataclasses import asdict

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from export_v6 import export

    with torch.random.fork_rng():
        torch.manual_seed(14)
        model = StreamingAffect(EncoderConfig(width=32, layers=2)).eval()
    state = {"weights": model.state_dict(), "config": asdict(model.cfg), "calibration": {}}
    source = tmp_path / "source.pt"
    torch.save(state, source)
    export(source, tmp_path / "bundle", layered)
    fp = AffectRuntime.load(source)
    portable = AffectRuntime.load(tmp_path / "bundle")
    audio = np.random.default_rng(12).normal(0, 0.1, 1280 * 19).astype(np.float32)
    ref = fp.stream().complete(audio)
    stream = portable.stream()
    stream.push(audio[:1280])
    stream.complete(audio)
    for i in (1, 4, 19):
        assert stream.predict(i)["probs"] == pytest.approx(ref.predict(i)["probs"], abs=0.015)
    if layered:
        assert len(stream.state) == 5
        assert all(kv.shape[2] == 19 for kv in stream.state[1:])
    else:
        assert stream.state[0].shape[3] == 19


def test_selection_requires_every_seed_and_excludes_test(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_track import entries, rank

    path = tmp_path / "results.json"
    path.write_text('{"split":"test"}')
    with pytest.raises(ValueError, match="development scores only"):
        entries([path])
    row = dict(WA=0.62, CE=0.9, cremad=0.59, ravdess=0.65, majority=0.7, neutral_fp=0.2,
               nonneutral_recall=0.6, vote_ce=1.5, params=5400000)
    complete = {f"run_{s}": dict(row, seed=s) for s in (17, 29, 43)}
    complete["run_43"]["CE"] = 0.8
    pilot = {"pilot_17": dict(row, seed=17, WA=0.99)}
    result = rank({"pilot": pilot, "run": complete})
    assert list(result) == ["run", "pilot"]
    assert not result["pilot"]["eligible"]
    assert result["run"]["best_dev"] == "run_43"
