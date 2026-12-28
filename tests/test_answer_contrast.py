from types import SimpleNamespace

import pytest
import torch
from torch import nn

from inkling_duplex.acoustic_generation import sequence_log_probabilities


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 8)
        self.core = nn.GRU(8, 12, batch_first=True)
        self.head = nn.Linear(12, 32)
        self.eval()

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head

    def model(self, *, inputs_embeds, use_cache):
        assert not use_cache
        return SimpleNamespace(last_hidden_state=self.core(inputs_embeds)[0])


@pytest.fixture
def block():
    torch.manual_seed(288)
    model = Decoder()
    histories = torch.tensor([[3, 4, 0, 0], [2, 0, 0, 0], [6, 7, 8, 9], [6, 7, 9, 0]])
    replies = torch.tensor([[8, 9, 30, 0], [8, 9, 12, 30], [2, 4, 7, 30], [4, 30, 0, 0]])
    return model, histories, replies


def test_scores_match_standalone_and_correct_branch_generation(block):
    from inkling_duplex.answer_contrast import paired_scores

    lm, p, y = block
    score, margin = paired_scores(lm, p, y, 0, 30, chunk=3)
    assert score.shape == (4, 2)
    assert margin.shape == (4,)
    targets = y[[0, 1, 1, 0, 2, 3, 3, 2]]
    reference = sequence_log_probabilities(lm, p.repeat_interleave(2, 0), targets, 0, chunk=3)
    torch.testing.assert_close(score.flatten(), reference)
    for i, idx in enumerate([2, 2, 0, 0]):
        seq = torch.cat([p[i][p[i] != 0], y[i, :idx]])
        out = lm.core(lm.embed(seq.unsqueeze(0)))[0]
        logits = lm.head(out[0, -1])
        torch.testing.assert_close(margin[i], logits[y[i, idx]] - logits[y[i ^ 1, idx]])
    grad = torch.autograd.grad(margin.square().mean(), lm.head.weight)[0]
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0
    assert grad[4].abs().sum() > 0
    assert grad[30].abs().sum() > 0
    assert grad[8].abs().sum() == 0
    assert grad[9].abs().sum() == 0


@pytest.mark.parametrize("chunk", [1, 5, 1024])
def test_same_mismatch_ignores_suffix_and_correct_mask(block, chunk):
    from inkling_duplex.answer_contrast import paired_scores

    lm, p, y = block
    orig, base = paired_scores(lm, p, y, 0, 30, chunk=chunk)
    y[2, 1:3] = torch.tensor([19, 21])
    second, other = paired_scores(lm, p, y, 0, 30, chunk=chunk)
    torch.testing.assert_close(base, other)
    assert not torch.allclose(orig, second)
    foils, reverse = paired_scores(lm, p, y[[1, 0, 3, 2]], 0, 30, chunk=chunk)
    torch.testing.assert_close(foils, second.flip(1))
    torch.testing.assert_close(reverse, -other)


@pytest.mark.parametrize(
    "bad",
    [
        "duplicate",
        "missing_stop",
        "extra_stop",
        "no_prompt",
        "left_pad",
        "floating",
        "singleton",
        "wrong_shape",
        "vocab_chunk",
    ],
)
def test_reject_malformed_contrast(block, bad):
    from inkling_duplex.answer_contrast import paired_scores

    lm, p, y = block
    if bad == "duplicate":
        y[0] = y[1]
    if bad == "missing_stop":
        y[1, -1] = 4
    if bad == "extra_stop":
        y[1, 0] = 30
    if bad == "no_prompt":
        p[0].zero_()
    if bad == "left_pad":
        y[3, 0] = 0
    if bad == "floating":
        p = p.float()
    if bad == "singleton":
        p, y = p[:-1], y[:-1]
    if bad == "wrong_shape":
        p = p[:2]
    with pytest.raises(ValueError):
        paired_scores(lm, p, y, 0, 30, chunk=0 if bad == "vocab_chunk" else 2)


def test_loss_decomposition_and_gradients():
    from inkling_duplex.answer_contrast import objective

    scores = torch.tensor([[-1.5, -2.1], [-2.0, -1.0]], requires_grad=True)
    gap = torch.tensor([5.0, -4.0], requires_grad=True)
    ce = objective(scores, gap, "ce", 4, 0.25)
    torch.testing.assert_close(ce, -scores[:, 0] / 4)
    branch = objective(scores, gap, "token", 4, 0.25)
    whole = objective(scores, gap, "whole", 4, 0.25)
    torch.testing.assert_close(branch, objective(scores, gap, "shuffled", 4, 0.25))
    torch.testing.assert_close(
        whole, ce + torch.logaddexp(torch.zeros(2), 4 * (scores[:, 1] - scores[:, 0])) / 4
    )
    torch.testing.assert_close(branch, ce + torch.logaddexp(torch.zeros(2), -4 * gap) / 4)
    branch.sum().backward()
    assert gap.grad[1] < -0.99 and gap.grad[0].abs() < 1e-6
    assert scores.grad[:, 1].abs().sum() == 0
    with pytest.raises(ValueError):
        objective(scores, gap, "mystery", 4, 0.25)


def test_balanced_controls_and_paired_concatenation():
    from inkling_duplex.answer_contrast import assignment

    indices = torch.arange(180)
    normal = assignment(180, 1, False)
    assert torch.equal(normal, torch.arange(360).reshape(180, 2))
    mixed = assignment(180, 1, True)
    assert torch.equal(mixed, assignment(180, 1, True))
    assert not torch.equal(mixed, assignment(180, 2, True))
    assert torch.equal(mixed // 2, indices[:, None].expand(-1, 2))
    assert torch.sum(mixed[:, 0] % 2) == 90
    with pytest.raises(ValueError):
        assignment(179, 1, True)
