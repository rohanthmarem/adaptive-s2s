import pytest
import torch
from torch import nn

from inkling_duplex.acoustic_generation import (
    autoregressive_loss, greedy_tokens, sequence_log_probabilities,
)
from inkling_duplex.utterance_bridge import SlotConfig, UtteranceBridge


@pytest.fixture
def fixture():
    torch.manual_seed(65537)
    module = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
    from transformers import Qwen3_5ForCausalLM

    cfg = module.Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=1, linear_num_value_heads=2,
        linear_key_head_dim=16, linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"],
    )
    lm = Qwen3_5ForCausalLM(cfg).eval().requires_grad_(False)
    x = torch.randn(3, 2, 4)
    prompts = torch.tensor([[15, 16, 16, 17, 9, 0],
                            [15, 16, 16, 17, 1, 2],
                            [15, 16, 16, 17, 7, 0]])
    references = torch.tensor([[3, 4, 5, 0], [9, 8, 0, 0], [7, 11, 12, 5]])
    bridge = UtteranceBridge.create(SlotConfig(4, 2, 11, 32, 16), x, None, .02)
    return lm, prompts, references, x, bridge


def test_reference_scoring_matches_token_by_token_unpadded_qwen(fixture):
    lm, ids, answer, values, bridge = fixture
    predicted = sequence_log_probabilities(lm, ids, answer, 0, bridge, values, chunk=2)
    expected = []
    for i in range(len(ids)):
        row = ids[i, ids[i] != 0].unsqueeze(0)
        scores = []
        for word in answer[i][answer[i] != 0]:
            x = bridge.inject(row, lm.get_input_embeddings()(row), values[i:i+1])
            logits = lm(inputs_embeds=x, use_cache=False).logits[0, -1]
            scores.append(logits.log_softmax(-1)[word])
            row = torch.cat((row, word.reshape(1, 1)), 1)
        expected.append(torch.stack(scores).mean())
    torch.testing.assert_close(predicted, torch.stack(expected), rtol=1e-5, atol=1e-5)
    loss = autoregressive_loss(lm, ids, answer, 0, bridge, values, chunk=4)
    torch.testing.assert_close(loss, -predicted.mean())
    loss.backward()
    assert bridge.first.weight.grad.abs().sum() > 0
    assert not any(p.grad is not None for p in lm.parameters())


def test_cached_unrestricted_generation_matches_fresh_full_sequence(fixture):
    lm, prompts, _, values, bridge = fixture
    ids = prompts[[0, 2], :-1]
    values = values[[0, 2]]
    x = bridge.inject(ids, lm.get_input_embeddings()(ids), values)
    expected = []
    for _ in range(6):
        word = lm(inputs_embeds=x, use_cache=False).logits[:, -1].argmax(-1)
        expected.append(word)
        x = torch.cat((x, lm.get_input_embeddings()(word[:, None])), 1)
    ids_out, lengths = greedy_tokens(lm, ids, 0, [64, 65], 6, bridge, values)
    torch.testing.assert_close(ids_out, torch.stack(expected, 1))
    assert lengths.tolist() == [6, 6]
    stopped, sizes = greedy_tokens(lm, ids, 0, [int(ids_out[0, 0])], 6, bridge, values)
    assert sizes[0] == 1 and stopped[0, 1:].tolist() == [0] * 5


def test_ties_obey_zero_input_and_full_text_control(fixture):
    lm, ids, refs, values, bridge = fixture
    ids = ids[[0, 0], :-1]
    refs = refs[[0, 0]]
    q = sequence_log_probabilities(lm, ids, refs, 0, bridge, values[:2], zero=True)
    assert q[0] == q[1]
    q = sequence_log_probabilities(lm, ids[:, -1:], refs, 0)
    assert q[0] == q[1]


def test_missing_or_gapped_targets_are_not_ignored(fixture):
    lm, ids, refs, x, bridge = fixture
    for bad in (torch.zeros_like(refs), refs[:, [0, 3, 1]], refs[:2]):
        with pytest.raises(ValueError):
            sequence_log_probabilities(lm, ids, bad, 0, bridge, x)
    with pytest.raises(ValueError):
        greedy_tokens(lm, ids, 0, [62], 4, bridge, x)


def test_invalid_greedy_scores_cannot_be_silently_returned(fixture):
    lm, prompts, refs, x, bridge = fixture
    lm.lm_head = nn.Linear(32, 64, bias=False)
    with torch.no_grad():
        lm.lm_head.weight[0, 0] = torch.nan
    with pytest.raises(FloatingPointError):
        greedy_tokens(lm, prompts[:1, :-1], 0, [62], 4, bridge, x[:1])
    with pytest.raises(FloatingPointError):
        sequence_log_probabilities(lm, prompts, refs, 0, bridge, x)
