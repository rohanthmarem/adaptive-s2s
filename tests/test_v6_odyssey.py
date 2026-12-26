from pathlib import Path

import torch


def test_offline_statistics_respect_per_item_length(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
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
