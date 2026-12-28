import numpy as np
import pytest
import torch

from scripts import v6_chunk_features as bank


def test_partition_unpadded_convolution_by_ticks_and_check_shape():
    x = np.arange(20 * 512).reshape(20, 512).astype(np.float16)
    counts = np.array([2, 1, 2])
    pieces = bank.sequences(x, counts)
    np.testing.assert_array_equal(x[8:12], pieces[1])
    np.testing.assert_array_equal(np.concatenate(pieces), x)
    for bad in (x[1:], x[:, 1:], x.astype(np.float32), np.full_like(x, np.nan)):
        with pytest.raises(ValueError):
            bank.sequences(bad, counts)
    for wrong in (np.array([2, 0, 3]), counts.astype(float), counts[:, None], np.array([])):
        with pytest.raises(ValueError):
            bank.sequences(x, wrong)


class Toy:
    def __init__(self):
        self.seen = []

    def features(self, pcm):
        return pcm.reshape(pcm.size(0), -1, 320).mean(2, keepdim=True).expand(-1, -1, 512), None

    def __call__(self, x, lengths):
        self.seen.extend(lengths.tolist())
        last = x[:, :, :1].expand(-1, -1, 768).clone()
        last[torch.arange(x.size(1))[None, :] >= lengths[:, None]] = 1000.0
        return (last * 0, last + 1, last)


def test_pool_last_tap_in_true_order_without_including_any_padding_or_dropping_tail():
    counts = np.array([5, 2, 4, 1, 1], np.int32)
    waves = [np.repeat(np.arange(t * 4, dtype=np.float32) + i, 320) for i, t in enumerate(counts)]
    model = Toy()
    frames = bank.convolve(waves, counts, model, "cpu", batch=2)
    featured = bank.sequences(frames, counts)
    vectors = bank.embeddings(featured, model, "cpu", batch=2)
    assert vectors.shape == (5, 1536) and vectors.dtype == np.float32
    assert model.seen == [4, 4, 8, 16, 20]
    for i, speech in enumerate(waves):
        np.testing.assert_allclose(vectors[i, :768], speech[::320].mean())
        np.testing.assert_allclose(vectors[i, 768:], speech[::320].std())
    with pytest.raises(ValueError):
        bank.convolve(waves, counts[::-1], model, "cpu", batch=2)
    with pytest.raises(ValueError):
        bank.convolve(waves[:-1], counts, model, "cpu", batch=2)
    with pytest.raises(ValueError):
        bank.embeddings(featured, lambda x, n: (x,), "cpu", batch=4)


def test_english_selection_requires_identical_order_train_mask_and_lengths():
    rows = [
        {"id": "a", "fold": 0, "n_ticks": 3},
        {"id": "held", "fold": -1, "n_ticks": 5},
        {"id": "b", "fold": 4, "n_ticks": 9},
    ]
    mask = np.array([True, False])
    ticks = np.array([3, 9])
    bank.align_english(rows, ["a", "b"], ticks, mask)
    for bad in (["b", "a"], ["a", "held"], ["a", "a"]):
        with pytest.raises(ValueError):
            bank.align_english(rows, bad, ticks, mask)
    with pytest.raises(ValueError):
        bank.align_english(rows, ["a", "b"], ticks, ~mask)
    with pytest.raises(ValueError):
        bank.align_english(rows, ["a", "b"], ticks[::-1], mask)


def test_held_read_rejected_even_if_partial_fit_file_appears(tmp_path, monkeypatch):
    monkeypatch.setattr(bank, "PRED", tmp_path / "locked.json")
    monkeypatch.setattr(bank, "FIT", tmp_path / "fit.json")
    with pytest.raises(ValueError):
        bank.require_split("cremad", True)
    with pytest.raises(ValueError):
        bank.require_split("train", False)
    bank.require_split(bank.DEV, True)
    bank.FIT.write_text("{}")
    with pytest.raises(ValueError):
        bank.require_split(bank.DEV, True)
    monkeypatch.setattr(bank, "committed", lambda path: {})
    with pytest.raises(ValueError):
        bank.require_split("ravdess", True)
    monkeypatch.setattr(bank, "committed", lambda path: {"heads": {a: {} for a in bank.ARMS}})
    bank.require_split("italian", True)
    bank.PRED.touch()
    with pytest.raises(ValueError):
        bank.require_split("italian", True)
    bank.require_split("italian", False)


def test_interrupted_partition_fails_closed_if_metadata_or_data_changes(tmp_path):
    part = tmp_path / "block.npz"
    metadata = {"arm": "adapted", "n": 5}
    values = np.arange(5)
    assert bank.block(part, metadata, True) is None
    bank.save(part, metadata, {"vectors": values})
    np.testing.assert_array_equal(values, bank.block(part, metadata, True)["vectors"])
    np.testing.assert_array_equal(values, bank.block(part, metadata, False)["vectors"])
    with pytest.raises(ValueError):
        bank.block(part, metadata | {"n": 4}, True)
    part.write_bytes(b"broken")
    with pytest.raises(ValueError):
        bank.block(part, metadata, True)
    part.unlink()
    with pytest.raises(ValueError):
        bank.block(part, metadata, True)
    with pytest.raises(ValueError):
        bank.block(tmp_path / "other.npz", metadata, False)


@pytest.mark.parametrize("counts", [[21, 22, 24, 20, 18, 17, 18, 25], [101], [2, 28, 32, 5]])
def test_limit_stem_working_set_and_keep_preceding_audio_at_every_boundary(counts):
    class Check:
        def __init__(self):
            self.sizes = []

        def features(self, pcm, past=None):
            self.sizes.append(pcm.numel() // 1280)
            prefix = pcm.new_zeros(pcm.size(0), 80) if past is None else past
            joined = torch.cat((prefix, pcm), dim=1)
            out = joined[:, :-80:320] + pcm[:, ::320]
            return out.unsqueeze(2).expand(-1, -1, 512), pcm[:, -80:].clone()

    clock = Check()
    ticks = np.asarray(counts)
    rng = np.random.default_rng(59021)
    waves = [rng.uniform(-1, 1, n * 1280).astype(np.float32) for n in counts]
    expected = np.concatenate([np.pad(w, (80, 0))[:-80:320] + w[::320] for w in waves])
    actual = bank.convolve(waves, ticks, clock, "cpu")
    np.testing.assert_array_equal(actual[:, 0], expected.astype(np.float16))
    assert max(clock.sizes) <= 64
