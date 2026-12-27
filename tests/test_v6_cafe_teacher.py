import numpy as np
import pytest

from scripts import v6_cafe_teacher as teacher


def test_order_retains_entire_batches_with_the_same_lengths():
    sizes = np.array([4, 1, 2, 2, 4, 3, 9, 6, 2])
    parts = teacher.order(sizes, 3)
    assert [i for part in parts for i in part] == [1, 2, 3, 8, 5, 0, 4, 7, 6]
    assert all(len(part) <= 3 for part in parts)
    for size in set(sizes):
        assert sum(size in sizes[part] for part in parts) == 1
    with pytest.raises(ValueError):
        teacher.order([1, 1, 1, 2], 2)


def test_merge_restores_source_order_and_spots_changed_length():
    lengths = np.array([3, 1, 4, 2])
    parts = teacher.order(lengths, 2)
    chunks = []
    for part in parts:
        values = np.repeat(part, lengths[part]).astype(np.float16)
        chunks.append((part, lengths[part], np.tile(values[:, None], (1, 768))))
    joined = teacher.assemble(lengths, iter(chunks))
    assert np.array_equal(joined["lengths"], lengths)
    assert np.array_equal(joined["states"][:, 0], np.repeat(np.arange(4), lengths))
    with pytest.raises(ValueError):
        teacher.assemble(lengths, iter(chunks[1:]))
    with pytest.raises(ValueError):
        teacher.assemble(lengths, iter([chunks[0], *chunks]))
    with pytest.raises(ValueError):
        teacher.assemble(lengths + 1, iter(chunks))


def test_sharded_batches_give_original_teacher_the_same_audio_and_reassemble_every_frame():
    class Recorder:
        def __init__(self):
            self.calls = []

        def extract_features(self, waveform):
            self.calls.append(waveform.numpy().copy())
            data = waveform.unfold(1, 400, 320)[:, :, :1]
            return {"x": data.expand(-1, -1, 768)}

    frames = np.array([2, 3, 1, 8, 2, 1, 1, 6, 1, 2, 1, 1, 1, 1, 1])
    rng = np.random.default_rng(271)
    waves = [
        rng.normal(size=400 + 320 * (n - 1) + i * 22 % 320).astype(np.float32)
        for i, n in enumerate(frames)
    ]
    full = Recorder()
    blocked = Recorder()
    expected = teacher.cafe.features.teacher_states(full, waves)
    chunks = []
    for ids in teacher.order(frames, 9):
        raw = teacher.cafe.features.teacher_states(blocked, [waves[i] for i in ids])
        chunks.append((ids, raw["lengths"], raw["states"]))
    rebuilt = teacher.assemble(frames, chunks)
    assert len(blocked.calls) == len(full.calls) == 6
    for a, b in zip(full.calls, blocked.calls, strict=True):
        np.testing.assert_array_equal(a, b)
    for key in ("lengths", "states"):
        np.testing.assert_array_equal(rebuilt[key], expected[key])
