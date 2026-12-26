from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def turns(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_turns

    return v6_turns


def test_acoustic_window_is_bounded_by_current_pause(turns):
    import io

    import soundfile as sf

    samples = np.arange(200 * 1280, dtype=np.float32) / (200 * 1280)
    stream = io.BytesIO()
    sf.write(stream, samples, 16000, format="WAV", subtype="FLOAT")
    stream.seek(0)
    with sf.SoundFile(stream) as f:
        np.testing.assert_array_equal(
            turns.audio(f, 160), samples[60 * 1280 : 160 * 1280]
        )
        np.testing.assert_array_equal(turns.audio(f, 10), samples[: 10 * 1280])
        with pytest.raises(ValueError):
            turns.audio(f, 201)


def test_stereo_headset_mix_uses_both_channels_at_the_same_pause(turns, tmp_path):
    import soundfile as sf

    path = tmp_path / "stereo.wav"
    samples = np.zeros((2560, 2), dtype=np.float32)
    samples[:, 1] = 0.75
    samples[1280:] = -1
    sf.write(path, samples, 16000, subtype="FLOAT")
    with sf.SoundFile(path) as source:
        np.testing.assert_array_equal(turns.audio(source, 1), np.full(1280, 0.375))


def test_turn_features_use_same_suffix_at_batch_and_stream_time(turns):
    import torch

    x = torch.randn((5, 40, 17))
    lengths = torch.tensor([1, 3, 9, 20, 40])
    batched = turns.suffix(x, lengths)
    assert torch.isfinite(batched).all()
    for i, n in enumerate(lengths):
        torch.testing.assert_close(
            batched[i], turns.suffix(x[i : i + 1, :n], lengths[i : i + 1])[0]
        )


def test_turn_readout_fits_training_only(turns):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(48, 6))
    y = (x[:, 0] >= 0).astype(int)
    scores, coef = turns.fit(x, y[:32])
    assert len(scores) == 16
    original = x.copy()
    original[32:] += 75
    assert turns.fit(original, y[:32])[1] == coef
    np.testing.assert_allclose(turns.predict(x[32:], coef), scores, atol=1e-6)


def test_top_quarter_summary_handles_ties_without_using_labels(turns):
    y = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    p = np.array([0.75, 0.75, 0.75, 0.6, 0.3, 0.4, 0.2, 0.2])
    out = turns.metrics(y, p)
    assert out["top_quarter_n"] == 2 and out["same_speaker_rate"] == 0.5


def test_turn_models_cannot_overwrite_control_results_or_other_readouts(
    turns, tmp_path
):
    for invalid in (
        "../model",
        "/model",
        "raw",
        "smart",
        "smart_v5",
        "smart_calibrated",
        "v5",
    ):
        with pytest.raises(ValueError):
            turns.check_models([(invalid, "other.pt")])
    with pytest.raises(ValueError):
        turns.check_models([("demo", "x.pt"), ("smart_demo", "y.pt")])
    turns.check_models(
        [("code23", tmp_path / "first.pt"), ("gain10", tmp_path / "second.pt")]
    )


def test_feature_cache_depends_on_recording_identity(turns, tmp_path):
    from types import SimpleNamespace

    data = SimpleNamespace(sha="rows")
    audio = tmp_path / "a.npz"
    entry = [(Path("a.wav"), [41], audio)]
    first = turns.cache_for(tmp_path, data, "encoder", entry)
    assert first != turns.cache_for(tmp_path, data, "v5", entry)
    assert first != turns.cache_for(
        tmp_path, data, "encoder", [(Path("a.wav"), [41], tmp_path / "b.npz")]
    )
