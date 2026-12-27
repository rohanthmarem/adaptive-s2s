import pytest
import torch

from adaptive_s2s.continuous_events import blocked_encode
from adaptive_s2s.overlap_encoder import OverlapEncoder


class CountingEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, x, state=None):
        ticks = x.reshape(*x.shape[:1], -1, 4, x.size(-1)).sum(2)
        n = 0 if state is None else state[1]
        self.calls.append((n, ticks.size(1)))
        context = ticks if state is None else torch.cat((state[0], ticks), 1)
        return context.cumsum(1)[:, n:], (context, context.size(1))


@pytest.mark.parametrize("count", [1, 16, 17, 31, 32, 33, 48, 64, 65, 165])
def test_incremental_overlap_reproduces_training_without_a_reset_spike(count):
    x = torch.arange(count * 4 * 3, dtype=torch.float32).view(-1, 3)
    expected = blocked_encode(CountingEncoder(), x)
    for packets in (1, 9, 16, count):
        encoder = CountingEncoder()
        stream = OverlapEncoder(encoder)
        h = torch.cat([stream.encode(b[None]) for b in x.split(packets * 4)], 1)
        torch.testing.assert_close(h[0], expected, rtol=0, atol=0)
        assert max(n + length for n, length in encoder.calls) <= 48
        assert max(length for n, length in encoder.calls) <= packets
        assert sum(length for n, length in encoder.calls) <= 1.5 * count
        if packets == 1:
            assert all(length == 1 for _, length in encoder.calls)


def test_overlap_only_accepts_complete_ticks_in_one_conversation():
    encoder = CountingEncoder()
    stream = OverlapEncoder(encoder)
    for sizes in [(1, 0, 2), (2, 4, 2), (1, 5, 2), (4, 2)]:
        with pytest.raises(ValueError):
            stream.encode(torch.ones(sizes))
    assert not encoder.calls
