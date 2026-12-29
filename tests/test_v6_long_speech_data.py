import hashlib
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from scripts import v6_long_speech_data as data


def test_previous_test_revision_and_exact_schema():
    contract = data.protocol()
    assert contract["source"]["n"] == 280
    assert contract["status"].startswith("retrospective")
    assert contract["models"]["primary"] == "gated"
    assert contract["models"]["comparison"] == "wide"


def wav(tmp_path, sample=None, rate=16000):
    path = tmp_path / "audio" / "x.wav"
    path.parent.mkdir()
    sf.write(
        path,
        sample if sample is not None else np.ones(1281, np.float32) * 0.5,
        rate,
        subtype="FLOAT",
    )
    return {
        "rfilename": "audio/x.wav",
        "size": path.stat().st_size,
        "lfs": {"sha256": data.digest(path)},
    }


def test_recording_preserves_full_audio_and_right_pads_once(tmp_path):
    samples, n = data.recording(tmp_path, wav(tmp_path))
    assert n == 1281
    assert len(samples) == 2560 and samples.dtype == np.float32
    np.testing.assert_array_equal(samples[:n], 0.5)
    np.testing.assert_array_equal(samples[n:], 0)


def test_no_duplicate_tick(tmp_path):
    samples, n = data.recording(tmp_path, wav(tmp_path, np.zeros(1280, np.float32)))
    assert n == len(samples) == 1280


@pytest.mark.parametrize(
    "bad",
    [
        "symlink",
        "size",
        "size_more",
        "content",
        "relative",
        "renamed",
        "rate",
        "channels",
        "nonfinite",
        "empty",
        "too_long",
    ],
)
def test_tampered_or_nonconforming_audio_refused(tmp_path, bad):
    fixtures = {
        "channels": np.zeros((1280, 2)),
        "nonfinite": np.array([np.nan]),
        "empty": np.zeros(0),
        "too_long": np.zeros(1280 * 1125 + 1, np.float32),
    }
    record = wav(tmp_path, fixtures.get(bad), 8000 if bad == "rate" else 16000)
    path = tmp_path / record["rfilename"]
    if bad == "symlink":
        new = path.rename(path.with_suffix(".dat"))
        path.symlink_to(new)
    if bad == "size":
        record["size"] -= 1
    if bad == "size_more":
        record["size"] += 1
    if bad == "content":
        record["lfs"]["sha256"] = hashlib.sha256(b"").hexdigest()
    if bad == "relative":
        record["rfilename"] = "audio/../audio/x.wav"
    if bad == "renamed":
        dest = path.rename(path.with_name("sample.pt"))
        record["rfilename"] = str(dest.relative_to(tmp_path))
    with pytest.raises(ValueError):
        data.recording(tmp_path, record)


def test_lengths_must_match_the_exact_clip_boundaries():
    frames = np.ones((12, 512), np.float16)
    n = np.array([1, 1281], np.int64)
    data.validate({"frames": frames, "samples": n}, [1, 1281])
    with pytest.raises(ValueError):
        data.validate({"frames": frames, "samples": n}, [1281, 1])


@pytest.mark.parametrize(
    "bad",
    [
        "dtype",
        "longer",
        "nonnumeric",
        "short",
        "missing",
        "label",
        "zeros",
        "negative",
        "tick_overflow",
        "empty",
        "nan",
        "dim",
        "samples_type",
        "sample_float",
    ],
)
def test_pack_rejects_unapproved_data(bad):
    frames = np.ones((12, 512), np.float16)
    n = np.array([1, 1281], np.int64)
    packet = {"frames": frames, "samples": n}
    if bad == "label":
        packet["labels"] = np.array([5, 2])
    if bad == "missing":
        del packet["samples"]
    if bad == "nan":
        frames[1, 0] = np.nan
    if bad == "zeros":
        n[0] = 0
    if bad == "negative":
        n[1] = -1280
    if bad == "tick_overflow":
        n[1] = 1440001
    if bad == "empty":
        n = n[:0]
        packet.update(samples=n, frames=frames[:0])
    if bad == "samples_type":
        packet["samples"] = n.astype(np.int32)
    if bad == "sample_float":
        packet["samples"] = n.astype(float)
    variants = {
        "dim": frames[:, :511],
        "dtype": frames.astype(np.float32),
        "longer": np.vstack([frames, frames]),
        "short": frames[:-1],
        "nonnumeric": frames.astype(str),
    }
    packet["frames"] = variants.get(bad, packet["frames"])
    with pytest.raises(ValueError):
        data.validate(packet, n.tolist())


def test_can_resume_without_constructing_encoder(tmp_path):
    marker = {"proof": "a" * 64}
    path = tmp_path / "pack.npz"
    packet = {"frames": np.ones((8, 512), np.float16), "samples": np.array([2100], np.int64)}
    callback = Mock(return_value=packet)
    first = data.cache(path, marker, [2100], callback)
    assert data.cache(path, marker, [2100], callback) == first
    assert data.cache(path, marker, [2100]) == first
    callback.assert_called_once_with()
    assert data.digest(path) == first
    with pytest.raises(ValueError):
        data.cache(path, marker, [2150], callback)
    with pytest.raises(ValueError):
        data.cache(path, {}, [2100], callback)
    path.unlink()
    with pytest.raises(ValueError):
        data.cache(path, marker, [2100], callback)
    callback.assert_called_once()


def test_only_records_never_uses_label_column():
    from scripts import v6_vab as original

    assert data.MANIFEST == original.MANIFEST
    assert data.RAW == Path("out/encoder_v6/vab")
    assert "source" in data.PLAN


@pytest.mark.parametrize("ticks", [1, 64, 65, 512, 513, 1125])
def test_long_inputs_keep_stem_tail_at_every_chunk(ticks):
    import torch

    class Mark:
        def __init__(self):
            self.visits = []

        def features(self, pcm, past=None):
            assert pcm.ndim == 2 and pcm.shape[1] <= 64 * 1280
            n = pcm.shape[1] // 320
            index = past if past is not None else 0
            self.visits.append(index)
            return torch.arange(index, index + n, dtype=torch.float32)[None, :, None].expand(
                1, n, 512
            ), index + n

    marker = Mark()
    wave = np.ones(ticks * 1280, np.float32)
    values = data.stems(marker, [wave, wave])
    assert values.shape == (2 * ticks * 4, 512) and values.dtype == np.float16
    target = np.arange(ticks * 4).astype(np.float16)
    np.testing.assert_array_equal(values[:, 0], np.tile(target, 2))
    assert marker.visits == list(range(0, ticks * 4, 256)) * 2


def test_short_stems_match_the_original_builder():
    import torch

    from adaptive_s2s.causal_frontend import CausalSpeechStem

    with torch.random.fork_rng():
        torch.manual_seed(9268)
        stem = CausalSpeechStem().eval()
        clips = [
            np.random.default_rng(n).standard_normal(1280 * n, dtype=np.float32) for n in [2, 5]
        ]
        got = data.stems(stem, clips)
        existing = data.bank.audio.convolve(clips, np.array([2, 5], np.int64), stem, "cpu", 1)
        np.testing.assert_array_equal(got, existing)
