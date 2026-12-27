import numpy as np
import pytest
import torch

from adaptive_s2s.continuous_events import CueHead, StreamCues, blocked_encode


class CausalSum:
    input_size = 3

    def encode(self, frames, state=None):
        ticks = frames.reshape(len(frames), -1, 4, frames.size(-1)).sum(2)
        sums = ticks.cumsum(1)
        if state is not None:
            sums += state
        return sums, sums[:, -1:]


def fixture(size):
    rng = np.random.default_rng(size)
    return torch.tensor(rng.normal(size=(size * 4, 3)), dtype=torch.float32)


def head(name="temporal"):
    with torch.random.fork_rng():
        torch.manual_seed(9)
        return CueHead(3, name, channels=8).eval()


@pytest.mark.parametrize("size", [1, 8, 17, 32, 33, 46, 48, 49, 63, 64, 65, 78, 105])
def test_blocked_encoding_has_exact_left_history_and_no_missing_tail(size):
    x = fixture(size)
    model = CausalSum()
    y = blocked_encode(model, x, step=32, prior=16, batch=2)
    assert len(y) == size
    for t, v in enumerate(y):
        left = max(0, t // 32 * 32 - 16)
        torch.testing.assert_close(
            v, x[4 * left : 4 * (t + 1)].sum(0), rtol=4e-5, atol=4e-5
        )


@pytest.mark.parametrize("name", ["linear", "temporal"])
def test_predictions_wait_for_enough_audio_and_ignore_the_future(name):
    x = fixture(87)
    model = CausalSum()
    net = head(name)
    hidden = blocked_encode(model, x)
    expected = net(hidden[None])[0].sigmoid()
    stream = StreamCues(model, net, lag=2)
    assert stream.push(x[:8]) == []
    first = stream.push(x[8 : 4 * 51])
    assert len(first) == 49 and first[0].start_ms == 0 and first[0].available_ms == 240
    assert first[-1].end_ms == 49 * 80
    tail = stream.push(x[4 * 51 :])
    actual = torch.tensor([v.probabilities for v in first + tail])
    torch.testing.assert_close(actual, expected[2:], rtol=5e-5, atol=5e-5)
    altered = hidden.clone()
    altered[51:] = 99.0
    torch.testing.assert_close(net(altered[None])[0, :51], net(hidden[None])[0, :51])


def test_serial_tick_and_packet_agree_after_repeated_resets():
    x = fixture(123)
    live = StreamCues(CausalSum(), head())
    single = [p for tick in x.split(4) for p in live.push(tick)]
    alternate = StreamCues(CausalSum(), head()).push(x)
    assert [p.available_ms for p in single] == [p.available_ms for p in alternate]
    np.testing.assert_allclose(
        [p.probabilities for p in single],
        [p.probabilities for p in alternate],
        rtol=2e-5,
        atol=2e-5,
    )
    assert live.kept_ticks <= 28


def test_invalid_input_never_changes_emission_order():
    x = fixture(9)
    stream = StreamCues(CausalSum(), head())
    for invalid in (x[:0], x[:9], x * float("nan"), x[:4, :2]):
        with pytest.raises(ValueError):
            stream.push(invalid)
    assert stream.push(x)[0].start_ms == 0
