import json

import numpy as np
import pytest

from adaptive_s2s import delivery_replay as replay


class FrameCodec:
    def __init__(self, frames):
        self.frames = frames
        self.offset = 0

    def encode_step(self, audio):
        assert audio.flags.c_contiguous and audio.dtype == np.float32
        assert audio.shape[:2] == (1, 1)
        assert audio.shape[2] % 1920 == 0
        count = audio.shape[2] // 1920
        assert count <= 32
        codes = np.arange(self.offset, self.offset + count)
        self.offset += count
        return (codes + np.arange(8)[:, None])[None].astype(np.uint32)

    def decode_step(self, codes):
        assert codes.flags.c_contiguous and codes.dtype == np.uint32
        assert codes.shape[:2] == (1, 8)
        assert codes.shape[2] <= 32
        self.offset += codes.shape[2]
        assert self.offset <= self.frames
        return np.repeat(codes[:, :1], 1920, axis=2).astype(np.float32)


@pytest.mark.parametrize("samples", [1, 1279, 1280, 1281, 1280 * 64 + 17])
def test_replay_retains_frame_order_and_trims_padding(monkeypatch, samples):
    monkeypatch.setattr(replay, "_codec", FrameCodec)
    packet = replay.encode_replay(np.zeros(samples))
    assert set(packet) == {"codec", "samples_24k", "frames"}
    assert packet["samples_24k"] == (samples * 3 + 1) // 2
    assert packet["frames"] == [list(range(i, i + 8)) for i in range((samples + 1279) // 1280)]
    result = replay.decode_replay(json.loads(json.dumps(packet)))
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, np.arange(packet["samples_24k"]) // 1920)


@pytest.mark.parametrize("audio", [[], [[0.0]], [np.nan], [np.inf]])
def test_invalid_audio_rejected_before_loading_weights(audio):
    with pytest.raises(ValueError):
        replay.encode_replay(np.asarray(audio))


@pytest.mark.parametrize(
    "corrupt",
    [
        {"codec": "untrusted"},
        {"samples_24k": True},
        {"samples_24k": 0},
        {"samples_24k": 1921},
        {"frames": None},
        {"frames": []},
        {"frames": [[1] * 7]},
        {"frames": [[0] * 7 + [True]]},
        {"frames": [[1.0] * 8]},
        {"frames": [[-1] * 8]},
        {"frames": [[2048] * 8]},
    ],
)
def test_replay_validates_before_loading_weights(corrupt, monkeypatch):
    monkeypatch.setattr(replay, "_codec", lambda frames: pytest.fail("Loaded invalid frames"))
    packet = {"codec": replay.CODEC, "samples_24k": 1920, "frames": [[0] * 8]}
    with pytest.raises(ValueError):
        replay.decode_replay(packet | corrupt)


def test_replay_rejects_corrupt_checkpoint(monkeypatch, tmp_path):
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"invalid")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **kw: str(checkpoint))
    replay._weights.cache_clear()
    with pytest.raises(ValueError, match="SHA-256"):
        replay._weights()
