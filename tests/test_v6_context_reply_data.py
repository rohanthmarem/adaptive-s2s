import numpy as np
import pytest
import torch

from adaptive_s2s.affect_runtime import BridgeTicks
from scripts import v6_context_reply_data as job


class Reader:
    def stream(self):
        self.frames = []
        return self

    def push(self, block):
        assert len(block) == 1280
        self.frames.append(float(block[0]))

    def last_anchor(self):
        return torch.full((320,), self.frames[-1])

    def vector(self):
        return np.full(960, np.mean(self.frames), np.float32)

    def bridge_ticks(self):
        n = len(self.frames)
        return BridgeTicks(torch.zeros(n, 8), torch.arange(n).float(), -torch.arange(n).float())


def signal():
    return np.repeat(np.arange(1, 7, dtype=np.float32), 1280) * 0.1


def test_multiple_ticks_make_one_causal_prefix_per_step_and_reset():
    context = job.ContextSlots(Reader())
    turn = context.stream()
    x = signal()
    with pytest.raises(ValueError):
        turn.bridge_ticks()
    turn.push(x[:2560])
    prefix = turn.bridge_ticks().hidden.clone()
    turn.push(x[2560:])
    h, e, q = turn.bridge_ticks()
    assert h.shape == (6, 1280)
    assert torch.equal(h[:2], prefix)
    torch.testing.assert_close(h[:, 0], torch.arange(1, 7) * 0.1)
    torch.testing.assert_close(h[:, 320], (torch.arange(1, 7) + 1) * 0.05)
    assert torch.equal(e, -q)
    other = context.stream()
    other.push(x[:2560])
    assert torch.equal(other.bridge_ticks().hidden, prefix)


@pytest.mark.parametrize(
    "x",
    [
        np.ones(0, np.float32),
        np.zeros(1279, np.float32),
        np.zeros(1280, np.float64),
        np.full(1280, np.nan, np.float32),
        np.ones((1, 1280), np.float32),
    ],
)
def test_reject_bad_tick_without_partial_updates(x):
    model = job.ContextSlots(Reader())
    turn = model.stream()
    with pytest.raises(ValueError):
        turn.push(x)
    assert not turn.source.frames


def test_replay_anchor_and_clock_on_partial_last_slot():
    x = signal()
    model = job.ContextSlots(Reader())
    y = job.stream.group(model, x, 1280).numpy()
    assert y.shape == (1, 2, 1284)
    ref = np.zeros((4, 324), np.float32)
    ref[:2, :320] = y[0, :, :320] + 0.0001
    ref[:2, -4:] = y[0, :, -4:]
    ref[1, -1] += 1e-6
    result, diffs = job.aligned(y, ref)
    assert result.shape == (4, 1284)
    assert np.array_equal(result[:, :320], ref[:, :320])
    assert np.array_equal(result[:, -4:], ref[:, -4:])
    np.testing.assert_allclose(result[:2, 320], [0.175, 0.325], atol=2e-6)
    assert 0 < diffs[0] < 0.0004 and 0 < diffs[1] < 0.00004
    for i in (0, -1):
        bad = y.copy()
        bad[0, 0, i] += 0.0008
        with pytest.raises(ValueError):
            job.aligned(bad, ref)
    for bad in (y.astype(np.float64), y[:, :1], y[:, :, :-1], np.full_like(y, np.nan)):
        with pytest.raises(ValueError):
            job.aligned(bad, ref)
    arrays = job.process_block(model, [x, x], np.stack([ref] * 2))
    assert np.array_equal(arrays["small"], np.stack([result] * 2))
    assert np.array_equal(arrays["errors"], diffs)
    job.check(arrays, np.stack([ref] * 2))


def test_protocol_is_registered_and_identical_to_small_trial_cohort():
    p = job.design()
    assert p["ancestor"]["arm"] == "paired"
    assert p["cohort"] == job.corpus.PLAN["cohort"]
    assert p["training"] == ["wide", "speech", "anchor", "random", "timing", "uniform"]
    assert p["acoustic"]["widths"]["wide"] == 1280
