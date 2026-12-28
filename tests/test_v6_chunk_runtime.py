import math

import pytest
import torch

from adaptive_s2s.chunk_acoustics import WaveState
from adaptive_s2s.chunk_teacher import ChunkState
from scripts import v6_chunk_runtime as rt


def test_backing_bytes_count_retained_storage_once_across_views():
    x = torch.zeros(100, 32)
    y = torch.zeros(100, 32, dtype=torch.float16)
    state = WaveState(torch.zeros(80), ChunkState((x[1], x[2]), ((x[10:], y[:4]),)))
    assert rt.bytes_retained(state) == 80 * 4 + 100 * 32 * (4 + 2)


def test_nearest_rank_and_strict_deadline():
    stats = rt.summary([*range(1, 101)], 80)
    assert (stats["median"], stats["p95"], stats["p99"], stats["maximum"]) == (50.5, 95, 99, 100)
    assert stats["ticks"] == 100 and stats["misses"] == 20
    assert rt.summary([80.0, 80.0, 80.0], 80.0)["misses"] == 0


@pytest.mark.parametrize("x", [[], [1, math.inf], [math.nan], [2, -1]])
def test_non_measurement_is_never_counted(x):
    with pytest.raises(ValueError):
        rt.summary(x, 80)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(8))
        self.fresh = 0

    def step(self, pcm, state):
        if state is None:
            self.fresh += 1
        assert pcm.shape == (1, 1280)
        return pcm[:, :8].reshape(1, 4, 2) + self.w[:2], pcm[:, -80:].clone()


def test_decline_multithread_run(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    with pytest.raises(ValueError):
        rt.measure(Toy(), torch.zeros(1, 1280 * 8), warm=2, fill=1)


def test_measurement_restarts_after_preroll_and_records_first_tick_and_full_cache(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    counter = iter(range(0, 10**9, 10**6))
    model = Toy()
    report = rt.measure(model, torch.randn(1, 50 * 1280), warm=5, fill=3, now=lambda: next(counter))
    assert model.fresh == 2
    assert report["all"]["ticks"] == 50
    assert report["full"]["ticks"] == 47
    assert report["first_ms"] == 1
    assert report["all"]["maximum"] == 1
    assert report["state_bytes"] == 320 and report["parameters"] == 8
    assert report["weight_bytes"] == 32
    assert report["all"]["misses"] == 0
