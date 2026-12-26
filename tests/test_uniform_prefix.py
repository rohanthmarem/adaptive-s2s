import pytest
import torch

from adaptive_s2s.audio_hnet import UniformTickChunker
from inkling_duplex.qwen_audio_bridge import (
    inject_soft_audio_embeddings,
    resolve_audio_token_ids,
)


def test_unequal_prefixes_ignore_padding_preserve_tail_and_backpropagate_only_real_ticks():
    generator = torch.Generator().manual_seed(7856)
    x = torch.randn(4, 15, 8, generator=generator, requires_grad=True)
    energy = torch.rand(4, 15, generator=generator)
    snr = torch.rand(4, 15, generator=generator)
    lengths = torch.tensor([0, 1, 8, 11])
    valid = torch.arange(15) < lengths[:, None]
    router = UniformTickChunker(8, stride=4)
    prepared = x.masked_fill(~valid[..., None], float("nan"))
    h, mask = router.pack(prepared, valid, energy, snr)
    actual = router(prepared, valid, energy, snr)
    assert actual.chunk_spans == [
        [],
        [(0, 1)],
        [(0, 4), (4, 8)],
        [(0, 4), (4, 8), (8, 11)],
    ]
    assert h.shape == (4, 4, 12)
    assert actual.embeddings.shape == (4, 3, 12)
    assert mask.sum(1).tolist() == [0, 1, 2, 3]
    assert h[~mask].eq(0).all()
    torch.testing.assert_close(h[:, :3], actual.embeddings)
    for i, spans in enumerate(actual.chunk_spans):
        for j, (a, b) in enumerate(spans):
            expected = torch.cat(
                [
                    x[i, a:b].mean(0),
                    torch.tensor(
                        [
                            b * 0.08,
                            (b - a) * 0.08,
                            energy[i, a:b].mean(),
                            snr[i, a:b].mean(),
                        ]
                    ),
                ]
            )
            torch.testing.assert_close(h[i, j], expected)
    h.sum().backward()
    assert x.grad[~valid].eq(0).all()
    assert x.grad[valid].gt(0).all()


def test_sparse_tick_mask_cannot_turn_padding_into_a_real_observation():
    router = UniformTickChunker(5)
    with pytest.raises(ValueError, match="prefix"):
        router(torch.zeros(1, 3, 5), torch.tensor([[1, 0, 1]]))
    empty = router(torch.empty(2, 0, 5))
    assert empty.embeddings.shape == (2, 0, 9)


def test_inject_uses_masked_positions_and_preserves_text_gradients():
    ids = torch.tensor([[1, 7, 7], [1, 2, 7]])
    text = torch.full((2, 3, 2), -1.0, requires_grad=True)
    soft = torch.arange(12.0).reshape(2, 3, 2).requires_grad_()
    valid = torch.tensor([[False, True, True], [True, False, False]])
    result = inject_soft_audio_embeddings(ids, text, soft, valid, audio_pad_id=7)
    torch.testing.assert_close(result[ids == 7], soft[valid])
    torch.testing.assert_close(result[ids != 7], text[ids != 7])
    result.sum().backward()
    torch.testing.assert_close(soft.grad, valid[..., None].expand_as(soft).float())
    torch.testing.assert_close(text.grad, (ids != 7)[..., None].expand_as(text).float())
    with pytest.raises(ValueError):
        inject_soft_audio_embeddings(ids.flip(0), text, soft, valid, audio_pad_id=7)


def test_audio_ids_require_three_explicit_distinct_symbols():
    class Table:
        def __init__(self, vocab):
            self.vocab = vocab

        def get_vocab(self):
            return self.vocab

        def convert_tokens_to_ids(self, token):
            return self.vocab.get(token, 0)

    tokens = ["<|audio_start|>", "<|audio_pad|>", "<|audio_end|>"]
    ids = [248070, 248076, 248071]
    good = dict(zip(tokens, ids, strict=True))
    assert resolve_audio_token_ids(Table(good)) == tuple(ids)
    for bad in ({}, {**good, tokens[0]: ids[2]}, {**good, tokens[1]: -1}):
        with pytest.raises(ValueError):
            resolve_audio_token_ids(Table(bad))
