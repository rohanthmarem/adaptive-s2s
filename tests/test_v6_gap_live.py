from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v6_gap_live import AcousticDeadline


def test_sample_stream_preserves_residual_packets_and_observation_time():
    segments = []

    def encode(samples):
        segments.append(samples.copy())
        return np.ones((4, 42)), np.full(320, 21.0)

    class Model:
        n = 0
        voiced_ms = 32

        @property
        def next_tick(self):
            return (self.n + 1) * 2 // 5 if self.n % 5 in (2, 4) else None

        def push(self, samples, **kw):
            assert kw["probability"] == float(self.n == 0)
            if self.next_tick:
                assert kw["tick"] == self.next_tick
                assert kw["hidden"][6] == 21 and kw["frames"][0, 0] == 1
            else:
                assert "tick" not in kw
            self.n += 1
            return SimpleNamespace(
                time_ms=self.n * 32,
                voice_end_ms=32,
                wait_ms=None,
                cancelled_ms=None,
                release_ms=None,
                deadline_ms=448,
            )

    vad = SimpleNamespace(feed=lambda x: float(x[0] == 0.0))
    gate = AcousticDeadline(vad, Model(), encode)
    samples = np.arange(512 * 13, dtype=np.float32)
    for i, packet in enumerate(samples.reshape(-1, 512), 1):
        assert gate.feed(packet) == float(i == 1)
        assert gate.deadline(0.032, i * 0.032) == 0.448
    np.testing.assert_array_equal(np.concatenate(segments), samples[: 1280 * 5])
    assert gate.remaining == 256
    with pytest.raises(ValueError):
        gate.deadline(0.032, 0.384)
    with pytest.raises(ValueError):
        gate.deadline(0.064, 0.416)


def test_invalid_packet_cannot_advance_a_live_clock():
    v = AcousticDeadline(None, None, None)
    for packet in (
        np.zeros(513),
        np.ones((512, 1)),
        np.full(512, np.nan),
        np.zeros(512, dtype=np.int16),
    ):
        with pytest.raises(ValueError):
            v.feed(packet)
