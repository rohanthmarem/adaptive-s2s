import numpy as np
import pytest
import torch
from scipy.special import log_softmax

from inkling_duplex.apple_scoring import score_answers


class Matrix:
    float32 = np.float32
    int32 = np.int32
    array = staticmethod(np.array)
    concatenate = staticmethod(np.concatenate)
    broadcast_to = staticmethod(np.broadcast_to)
    take_along_axis = staticmethod(np.take_along_axis)

    @staticmethod
    def logsumexp(x, axis):
        from scipy.special import logsumexp

        return logsumexp(x, axis=axis)


class Decoder:
    vocab = 9

    def __init__(self):
        self.backbone = self
        self.steps = 0
        self.calls = []
        self.W = np.random.default_rng(70).normal(size=(9, 4)).astype(np.float32)

    def prefix(self, prompt, pad, bridge, slots, zero):
        self.steps += 1
        ids = prompt.numpy().astype(np.int32)
        return ids, None if bridge is None else self.W[ids] + (0 if zero else slots)

    def __call__(self, ids, cache=None, input_embeddings=None):
        x = input_embeddings if input_embeddings is not None else self.W[ids]
        return x.cumsum(axis=1)

    def embed_tokens(self, ids):
        return self.W[ids]

    def classifier(self, x):
        self.calls.append(len(x))
        return x @ self.W.T


@pytest.mark.parametrize("bridge,zero", [(None, False), (True, False), (True, True)])
@pytest.mark.parametrize("chunk", [1, 3, 64])
def test_scores_shifted_answers_including_stop_after_audio(bridge, zero, chunk):
    d = Decoder()
    prompt = torch.tensor([[3, 2, 7]])
    answers = torch.tensor([[4, 0, 0, 0], [4, 4, 8, 0], [1, 5, 7, 8]])
    slots = np.ones((1, 3, 4), np.float32) if bridge else None
    got = score_answers(d, prompt, answers, 0, bridge, slots, zero, chunk=chunk, xp=Matrix)
    expected = []
    for row in answers.tolist():
        state = (d.W[prompt.numpy()[0]] + int(bridge is not None and not zero)).sum(0)
        scores = []
        for t in row:
            if t:
                scores.append(log_softmax(state @ d.W.T)[t])
                state = state + d.W[t]
        expected.append(np.mean(scores))
    np.testing.assert_allclose(got, expected, atol=3e-6)
    assert d.steps == 1 and sum(d.calls) == 8 and max(d.calls) <= chunk
    one = score_answers(d, prompt, answers[:1, :1], 0, bridge, slots, zero, xp=Matrix)
    np.testing.assert_allclose(one, got[:1], atol=3e-6)


@pytest.mark.parametrize("answers", [[], [1], [[0]], [[1, 0, 3]], [[1, 9]], [[1, -1]], [[2.0]]])
def test_rejects_invalid_references_before_projection(answers):
    d = Decoder()
    with pytest.raises(ValueError):
        score_answers(d, torch.tensor([[1]]), torch.tensor(answers), 0, xp=Matrix)
    assert d.steps == 0


def test_rejects_nonfinite_response_logit():
    d = Decoder()
    d.W[1, 0] = np.nan
    with pytest.raises(FloatingPointError):
        score_answers(d, torch.tensor([[3]]), torch.tensor([[2]]), 0, xp=Matrix)
