import json
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_offline_statistics_respect_per_item_length():
    from v6_odyssey import attentive_statistics

    x = torch.tensor([[[1., 2.], [7., 1.], [-500., 300.]], [[1., 2.], [3., 4.], [2., 9.]]])
    scores = torch.tensor([[4., 2., 100.], [1., 1., -1.]])
    lengths = torch.tensor([2, 3])
    pooled = attentive_statistics(x, lengths, scores)
    for n, k in enumerate(lengths):
        w = scores[n, :k].double().softmax(0)
        h = x[n, :k].double()
        mean = w @ h
        std = (w @ (h - mean).square()).sqrt()
        torch.testing.assert_close(pooled[n], torch.cat((mean, std)).float(), atol=1e-5, rtol=1e-5)


def test_overlap_checks_only_different_talkers_and_prefers_annotations():
    from v6_podcast_supervision import estimated_overlap

    turns = [
        {"speaker": "A", "start": 0, "end": 2},
        {"speaker": "A", "start": 0, "end": 1},
        {"speaker": "B", "start": 1.5, "end": 4, "overlap_ratio": 0.75},
    ]
    assert list(estimated_overlap(turns)) == [0.25, 0, 0.75]


def test_spoken_attributes_never_use_held_or_ineligible_targets():
    from v6_podcast_supervision import eligible

    with pytest.raises(ValueError, match="development or test"):
        list(eligible(type("Inputs", (), {"split": "test"})()))


def test_distilled_targets_exclude_unlabeled_spans_and_preserve_units(tmp_path):
    from train_v6 import PodcastTargets

    path = tmp_path / "targets.npz"
    labels = np.arange(33, dtype=np.float32).reshape(3, 11) / 100
    labels[1] = 0
    np.savez(path, split="train", podcast=labels, podcast_mask=[True, False, True],
             podcast_meta=json.dumps({"Categorical": {}, "Multi-Attributes": {}}))
    targets = PodcastTargets(path, "cpu", 3)
    ids = torch.tensor([0, 1, 2])
    pred = torch.randn(3, 11, requires_grad=True)
    targets.loss(ids, pred).backward()
    assert pred.grad[1].count_nonzero() == 0
    assert pred.grad[[0, 2]].count_nonzero() == 22
    pred = targets.values.clone()
    torch.testing.assert_close(targets.decode(pred)[[0, 2]], torch.from_numpy(labels[[0, 2], 8:]))
    assert targets.loss(ids, pred).item() == pytest.approx(0, abs=1e-6)
    assert targets.loss(ids[1:2], pred[1:2]).item() == 0
    with pytest.raises(ValueError):
        PodcastTargets(path, "cpu", 4)
