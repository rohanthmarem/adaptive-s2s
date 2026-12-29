import numpy as np
import pytest

from scripts import v6_persian_pool as f


class Stream:
    def __init__(self):
        self.offsets = []
        self.counts = []

    def __call__(self, batch, lengths):
        self.counts.append(lengths.tolist())
        assert batch.shape[0] * batch.shape[1] <= 1024
        result = batch[:, :, :1].cumsum(1).expand(-1, -1, 1024)
        return tuple(result * k for k in (4, 8, 12, 16))

    def step(self, x, state=None):
        if state is None:
            self.offsets.append(0)
            state = 0
        assert x.shape == (1, 4, 512)
        self.offsets[-1] += 4
        y = x[:, :, :1].cumsum(1) + state
        return tuple((y * k).expand(-1, -1, 1024) for k in (4, 8, 12, 16)), y[:, -1:]


@pytest.mark.parametrize("branch", ["wf", "raw"])
@pytest.mark.parametrize("sizes", [[4, 257, 256, 416, 1], [416, 280], [256, 8, 12]])
def test_all_frames_in_order_across_the_batch_limit(branch, sizes):
    model = Stream()
    ticks = np.asarray(sizes, np.int32)
    waves = [np.full((4 * n, 512), i + 1, np.float16) for i, n in enumerate(sizes)]
    frames = np.concatenate(waves)
    result = f.encode_turns(model, frames, ticks, branch)
    assert model.offsets == [4 * x for x in sizes if x > 256]
    assert sorted(s for group in model.counts for s in group) == sorted(
        4 * x for x in sizes if x <= 256
    )
    f.validate(branch, result, len(ticks))
    for k in f.pool.TAPS[branch]:
        expected = f.pool.audio.src.features.pool(
            np.concatenate([np.cumsum(w, axis=0, dtype=np.float32) for w in waves], axis=0).repeat(
                2, axis=1
            )
            * k,
            4 * ticks.astype(np.int64),
        )
        np.testing.assert_array_equal(result[branch + str(k)], expected)


def test_shorter_than_declared_signal_rejected():
    with pytest.raises(ValueError):
        f.encode_turns(Stream(), np.zeros((1024, 512), np.float16), np.array([257]), "wf")
