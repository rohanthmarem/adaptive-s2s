from types import SimpleNamespace

import numpy as np
import pytest
import torch

from adaptive_s2s.fused_listener import Readout
from adaptive_s2s.listener_reference import ReferenceHead
from scripts import v6_fused_listener as verify


def test_select_original_actor_in_order_no_replacement_if_short():
    i = verify.select(np.array([9, 3, 9, 5, 9, 5, 9]), 3)
    assert i.tolist() == [0, 2, 4]
    assert verify.select(np.array([9, 3, 9]), 3).tolist() == [0, 2]
    for invalid in (np.array([]), np.array([[1], [2]])):
        with pytest.raises(ValueError):
            verify.select(invalid, 1)
    with pytest.raises(ValueError):
        verify.select(np.array([1]), 0)


def test_batch_history_starts_cold_holds_eight_and_evicts_only_oldest():
    torch.manual_seed(331)
    values = np.arange(48, dtype=np.float32).reshape(12, 4) / 12
    models = [
        Readout(ReferenceHead(4, 9, 0, True), np.ones(4, np.float32), np.ones(4, np.float32), temp)
        for temp in (0.4, 1.5)
    ]
    result = verify.baseline(values, models)
    assert result.shape == (12, 2, 8)
    for i, x in enumerate(values):
        for h, r in enumerate(models):
            earlier = values[max(0, i - 8) : i] - 1
            reference = torch.from_numpy(earlier.sum(axis=0)[None] / (len(earlier) + 2))
            y = r.head(torch.from_numpy(x[None] - 1), reference) * r.temperature_scale
            np.testing.assert_allclose(result[i, h], y[0].numpy(), atol=1e-6)


def test_disagreements_and_late_ticks_are_counted_separately():
    x = np.zeros((2, 3, 8), np.float32)
    x[:, :, 1] = 0.02
    y = x.copy()
    y[1, 2, 6] = 0.021
    z = np.zeros((2, 16), np.float32)
    check = verify.compare(x, y, z, z.copy(), [20, 80, 82])
    assert check["top1"] == 5
    assert check["comparisons"] == 6
    assert check["time"]["misses"] == 1
    assert check["time"]["p95"] == 82
    assert not check["pass"]
    assert verify.compare(x, x, z, z, [20, 30])["pass"]
    assert not verify.compare(x, x + 1, z, z, [20])["pass"]
    assert not verify.compare(x, x, z, z + 1, [20])["pass"]
    for invalid in (x[:1], x[:, :, :7], x.astype(float), x * np.nan):
        with pytest.raises(ValueError):
            verify.compare(x, invalid, z, z, [30])


def test_timing_covers_every_update_and_reads_history_only_once():
    actions = []

    class Turn:
        def push(self, wav):
            assert wav.shape == (1280,)
            actions.append("push")

        def vector(self):
            return np.array([4, 5], np.float32)

    class Session:
        model = SimpleNamespace(stream=Turn)

        def score(self, turn):
            actions.append("score")
            return torch.ones(3, 8)

        def commit(self, turn):
            actions.append("commit")
            return torch.full((3, 8), 2.0)

    def timer():
        return len(actions) * 5000000

    vector, logits, ms = verify.feed(Session(), np.ones(1280 * 4, np.float32), timer)
    assert actions == ["push", "score"] * 3 + ["push", "commit"]
    assert ms == [10, 10, 10, 10]
    assert vector.tolist() == [4, 5]
    np.testing.assert_array_equal(logits, np.full((3, 8), 2.0))
    for n in (0, 1231, 1430):
        with pytest.raises(ValueError):
            verify.feed(Session(), np.ones(n, np.float32), timer)


def test_replay_requires_identical_sources_and_predictions_but_not_wall_time():
    record = {
        "inputs": {"controls": "fixed"},
        "corpora": {"test": {"counts": [1, 2], "sha": "old", "time": {"p95": 3}, "pass": True}},
    }

    def change(**values):
        return record | {"corpora": {"test": record["corpora"]["test"] | values}}

    verify.check_replay(record, change(time={"p95": 99}, **{"pass": False}))
    for wrong in (
        record | {"inputs": {}},
        record | {"corpora": {}},
        change(sha="different"),
        change(counts=[1, 1]),
    ):
        with pytest.raises(ValueError):
            verify.check_replay(record, wrong)
