import numpy as np
import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from scripts import v6_language_fit as fit


def test_packed_mean_readout_matches_padded_paper_network_and_gradient():
    torch.manual_seed(391)
    m = fit.Head(5, 4)
    rows = [torch.randn(n, 5) for n in [2, 9, 4, 1]]
    compact = fit.FrameSet(torch.cat(rows), torch.tensor(list(map(len, rows))))
    i = torch.tensor([2, 3, 0, 1])
    x = pad_sequence(rows, batch_first=True)[i]
    w = (torch.arange(9)[None] < compact.lengths[i, None]).float()
    expected = m.out(
        torch.bmm((w / w.sum(1, keepdim=True))[:, None], m.up(x).relu()).squeeze(1)
    )
    actual = m(*compact.batch(i))
    torch.testing.assert_close(actual, expected)
    params = list(m.parameters())
    left = torch.autograd.grad(expected.square().mean(), params)
    right = torch.autograd.grad(actual.square().mean(), params)
    for a, b in zip(left, right, strict=True):
        torch.testing.assert_close(a, b)


def test_misaligned_frame_count_refused():
    with pytest.raises(ValueError):
        fit.FrameSet(torch.ones((4, 2)), torch.tensor([2, 3]))


def test_source_fit_never_uses_test_answers(monkeypatch):
    monkeypatch.setitem(fit.RECIPE, "epochs", 3)
    data = fit.FrameSet(torch.eye(4).repeat(4, 1), torch.ones(16, dtype=torch.long))
    y = torch.arange(16) % 4
    split = [np.arange(8), np.arange(8, 12), np.arange(12, 16)]

    def run():
        torch.manual_seed(420)
        return fit.train(data, y, split, 4, torch.Generator().manual_seed(42))

    saved = run()
    y[12:] = 99
    replay = run()
    assert saved[:2] == replay[:2]
    torch.testing.assert_close(saved[2], replay[2], atol=0, rtol=0)
    assert replay[2].shape == (4, 4)
    assert 1 <= replay[0] <= 3
    assert replay[1] <= 4
