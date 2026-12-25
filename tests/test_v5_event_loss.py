import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train_causal_v5 as v5


def test_unknown_event_labels_have_no_gradient_or_loss():
    logits = torch.tensor([[[-40.0, 0.3], [0.5, -60.0]]], requires_grad=True)
    labels = torch.tensor([[[-1.0, 0.0], [1.0, -1.0]]])
    weights = torch.tensor([6.0, 3.0])
    loss = v5.masked_event_loss(logits, labels, weights)
    expected = F.binary_cross_entropy_with_logits(
        torch.tensor([0.5, 0.3]), torch.tensor([1.0, 0.0]), pos_weight=weights
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.all(logits.grad[labels < 0] == 0)
    assert torch.all(logits.grad[labels >= 0] != 0)


def test_fully_padded_event_batch_is_differentiable_zero():
    logits = torch.ones((3, 4, 2), requires_grad=True)
    loss = v5.masked_event_loss(logits, -torch.ones_like(logits), torch.tensor([6.0, 3.0]))
    loss.backward()
    assert loss.item() == 0
    assert torch.all(logits.grad == 0)
