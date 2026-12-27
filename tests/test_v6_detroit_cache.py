import numpy as np
import pytest
import soundfile as sf

from scripts import v6_detroit_cache as cache
from scripts.v6_cache import digest


def test_unchanged_replay_corruption_and_short_audio(tmp_path):
    pcm = np.arange(3 * 1280 + 320, dtype=np.int16)
    path = tmp_path / "source.flac"
    sf.write(path, pcm, 16000)
    meta = {"samples": len(pcm), "path": path.name, "sha256": digest(path)}
    calls = []

    def simulate(audio):
        calls.append(audio)
        return np.full((13, 42), 0.1, np.float16)

    cache.prepare("trial", meta, simulate, root=tmp_path)
    cache.prepare("trial", meta, simulate, root=tmp_path)
    assert calls == [path]
    x, power = cache.load_frames("trial", meta, root=tmp_path)
    assert x.shape == (12, 42)
    np.testing.assert_allclose(
        power, ((pcm[:3840].reshape(3, 1280) / 32768) ** 2).mean(1), rtol=1e-6
    )
    (tmp_path / "causal" / "trial.npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="stale"):
        cache.load_frames("trial", meta, root=tmp_path)
    with pytest.raises(ValueError):
        cache.prepare("trial", dict(meta, samples=1280 * 4), simulate, root=tmp_path)


class Fake:
    def __init__(self, fork):
        self.fork = fork

    def encode(self, x):
        h = x[:, ::4]
        return (h, h.clone() if self.fork else h), None


def test_source_norm_handles_short_last_block_and_rejects_two_encoders():
    x = np.tile(np.arange(4 * 85)[:, None], (1, 42)).astype(np.float16)
    h = cache.encode(cache.Shared(Fake(False)), x)
    np.testing.assert_array_equal(h, x[::4])
    assert h.dtype == np.float16
    with pytest.raises(ValueError):
        cache.encode(cache.Shared(Fake(True)), x)
    with pytest.raises(ValueError):
        cache.encode(cache.Shared(Fake(False)), x[:-1])


def test_ami_cache_binds_frames_and_encoder(tmp_path):
    folder = tmp_path / "causal"
    folder.mkdir()
    p = folder / "record.npy"
    np.save(p, np.zeros((60, 42), np.float16))
    row = {"folder": str(tmp_path), "meeting": p.stem, "ticks": 15}
    root = tmp_path / "hidden"
    model = cache.Shared(Fake(False))
    assert cache.cache_hidden("joint", row, model, "model1", root=root)
    assert not cache.cache_hidden("joint", row, model, "model1", root=root)
    y = cache.load_hidden("joint", row, "model1", root=root)
    assert y.shape == (15, 42) and isinstance(y, np.memmap)
    with pytest.raises(ValueError):
        cache.load_hidden("joint", row, "model2", root=root)
    np.save(p, np.ones((60, 42), np.float16))
    with pytest.raises(ValueError):
        cache.load_hidden("joint", row, "model1", root=root)
