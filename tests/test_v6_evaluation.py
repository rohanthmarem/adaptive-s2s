from pathlib import Path

import numpy as np
import pytest
import torch


def test_gain_sweep_matches_individual_unpadded_inference(monkeypatch, tmp_path):
    from dataclasses import asdict

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.causal_prosody import AFFECT_LABELS, CAUSAL_FEATURES
    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_gain_eval import LEVELS, predictions

    with torch.random.fork_rng():
        torch.manual_seed(17)
        model = StreamingAffect(EncoderConfig(width=32, layers=2)).eval()
    source = tmp_path / "source.pt"
    calibration = {"temperature": 0.8, "listener_weight": 0.4, "bias": np.linspace(-0.5, 0.5, 8).tolist()}
    torch.save({"weights": model.state_dict(), "config": asdict(model.cfg), "calibration": calibration}, source)
    runtime = AffectRuntime.load(source)
    ticks = np.array([7, 2, 3, 4, 1, 6, 9, 5, 8])
    frames = np.random.default_rng(23).normal(size=(len(LEVELS), ticks.sum() * 4, CAUSAL_FEATURES)).astype(np.float16)
    scores = predictions(frames, ticks, source)
    for row, (start, length) in enumerate(zip(ticks.cumsum() - ticks, ticks, strict=True)):
        for view in range(len(LEVELS)):
            inputs = torch.from_numpy(frames[view, 4 * start:4 * (start + length)]).float()
            reference = runtime.predict(runtime.model.encode(inputs[None])[0])["probs"]
            np.testing.assert_allclose(scores[row, view], [reference[key] for key in AFFECT_LABELS], atol=2e-6)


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


@pytest.mark.parametrize("layered,with_units", [(False, False), (True, False), (True, True)])
def test_onnx_dynamic_cache_compares_to_cpu(monkeypatch, tmp_path, layered, with_units):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import hashlib
    from dataclasses import asdict

    from adaptive_s2s.acoustic_tokens import AcousticUnits
    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from export_v6 import export

    with torch.random.fork_rng():
        torch.manual_seed(14)
        model = StreamingAffect(EncoderConfig(width=32, layers=2, pool_width=64 if with_units else 0)).eval()
        if with_units:
            torch.nn.init.normal_(model.pool.adapter.down.weight, std=0.05)
    state = {"weights": model.state_dict(), "config": asdict(model.cfg), "calibration": {}}
    source = tmp_path / "source.pt"
    torch.save(state, source)
    if with_units:
        torch.save({"encoder_sha": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "units": {"weight": torch.eye(32), "bias": torch.zeros(32)}, "lag": 2}, tmp_path / "units.pt")
    probe = None
    if with_units:
        from adaptive_s2s.acoustic_tokens import LOCAL_EVENTS

        probe = tmp_path / "probe.pt"
        projection = {"encoder": hashlib.sha256(source.read_bytes()).hexdigest(), "events": list(LOCAL_EVENTS),
                          "lag": 2, "weight": torch.eye(5, 32), "bias": torch.zeros(5), "burn_in": 8}
        torch.save(projection, probe)
    export(source, tmp_path / "bundle", layered, with_units, local_events=probe)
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
    timeline = stream.align([("hmm", 0.0, 0.15), ("yes", 0.24, 1.0)])
    if not with_units:
        assert timeline is None
        return
    assert len(timeline["tokens"]) == 17
    assert timeline["tokens"][0]["available_ms"] == 240
    assert [t["word_index"] for t in timeline["tokens"][:4]] == [0, 0, None, 1]
    assert AcousticUnits.load(tmp_path / "bundle").lag == 2
    assert timeline["tokens"][8]["event_scores"]["filled_pause"] == pytest.approx(
        float(torch.cat(stream.segments, 1)[0, 10, 1].sigmoid())
    )
    assert "event_peaks" in timeline["words"][1]
    with (tmp_path / "bundle" / "ticks.onnx").open("ab") as f:
        f.write(b"other")
    with pytest.raises(ValueError, match="same pretraining"):
        AffectRuntime.load(tmp_path / "bundle")


def test_selection_requires_every_seed_and_excludes_test(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_track import entries, rank

    path = tmp_path / "results.json"
    path.write_text('{"split":"test"}')
    with pytest.raises(ValueError, match="development scores only"):
        entries([path])
    row = {"WA": 0.62, "CE": 0.9, "cremad": 0.59, "ravdess": 0.65, "majority": 0.7, "neutral_fp": 0.2,
               "nonneutral_recall": 0.6, "vote_ce": 1.5, "params": 5400000}
    complete = {f"run_{s}": dict(row, seed=s) for s in (17, 29, 43)}
    complete["run_43"]["CE"] = 0.8
    pilot = {"pilot_17": dict(row, seed=17, WA=0.99)}
    result = rank({"pilot": pilot, "run": complete})
    assert list(result) == ["run", "pilot"]
    assert not result["pilot"]["eligible"]
    assert result["run"]["best_dev"] == "run_43"


def test_discovery_skips_replay_metrics_and_retains_candidates(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_track import candidates

    for name in ("tone_dev", "warm23_dev", "initial_dev", "development"):
        path = tmp_path / name / "validation.json"
        path.parent.mkdir()
        path.write_text('{"split":"validation","versions":{},"summaries":{}}' if name == "tone_dev"
                        else '{"split":"validation","base_sha":"model","runs":{}}')
    assert candidates(tmp_path) == [tmp_path / folder / "validation.json" for folder in ("development", "warm23_dev")]


def test_indexed_evaluation_never_materializes_the_full_split(monkeypatch):
    from dataclasses import asdict

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_evaluate import infer

    torch.set_num_threads(1)
    m = StreamingAffect(EncoderConfig(width=24, layers=2)).eval()
    checkpoint = {"weights": m.state_dict(), "config": asdict(m.cfg), "calibration": {"temperature": .97}}
    frames = np.random.default_rng(41).normal(size=(109, 16, 42)).astype("f2")
    ids = np.arange(107, 3, -2)
    rows = [{"n_ticks": 1 + k % 4} for k in range(len(ids))]
    reference = infer(m, frames[ids].astype("f4"), rows)
    actual = AffectRuntime.from_checkpoint(checkpoint)
    assert actual.temperature == .97

    class Bounded:
        shape = frames.shape

        def __getitem__(self, indices):
            assert 0 < len(indices) <= 48
            return frames[indices]

    result = infer(actual.model, Bounded(), rows, ids)
    for a, b in zip(reference, result, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        infer(actual.model, Bounded(), rows, ids[:4])

    batches = []
    handle = actual.model.register_forward_pre_hook(lambda _, data: batches.append(len(data[0])))
    result = infer(actual.model, Bounded(), rows, ids, batch_size=16)
    handle.remove()
    assert batches == [16, 16, 16, 4]
    for a, b in zip(reference, result, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError):
        infer(actual.model, Bounded(), rows, ids, batch_size=-1)
