from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v6_qwen_gpu import (
    AudioInputs,
    exported,
    frozen_logits,
    new_bridge,
    objective,
)


@pytest.fixture
def tiny():
    import torch
    from torch import nn

    class Core(nn.Module):
        def forward(self, *, inputs_embeds, use_cache):
            assert use_cache is False
            return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Core()
            self.emb = nn.Embedding(20, 7)
            self.readout = nn.Linear(7, 20)

        def get_input_embeddings(self):
            return self.emb

        def get_output_embeddings(self):
            return self.readout

    torch.manual_seed(17)
    lm = Tiny().eval().requires_grad_(False)
    plan = {
        "pad": 0,
        "audio_start_pad_end": [4, 5, 6],
        "choices": [8, 9],
        "chunk_width": 7,
        "projector_hidden": 11,
        "embedding_dimension": 7,
        "ce_weight": 0.3,
        "pair_weight": 0.5,
    }
    payload = {
        "values": np.arange(21, dtype="f").reshape(3, 7),
        "lengths": np.array([2, 1]),
        "labels": np.array([1, 0]),
        "pairs": np.array([[0, 1]]),
        "audio_ids": np.array([[1, 4, 5, 5, 6, 2], [1, 4, 5, 6, 2, 0]]),
        "text_ids": np.array([[1, 2], [1, 2]]),
    }
    return lm, payload, plan


def test_hidden_to_logits_replaces_only_audio_and_uses_last_real_token(tiny):
    import torch

    lm, payload, plan = tiny
    turns = AudioInputs(payload, plan)
    bridge, stats = new_bridge(turns, lm, plan)
    both = frozen_logits(lm, turns, [1, 0], bridge, stats)
    separate = torch.cat([frozen_logits(lm, turns, [i], bridge, stats) for i in [1, 0]])
    torch.testing.assert_close(both, separate)
    text = frozen_logits(lm, turns, [1, 0], None, None)
    torch.testing.assert_close(text[0], text[1])
    torch.testing.assert_close(text[0], lm.readout(lm.emb(torch.tensor([1, 2])).sum(0)))
    loss = objective(both[[1, 0, 1, 0]], torch.tensor([1, 0]), torch.ones(2), plan)
    loss.backward()
    assert bridge.projector.fc1.weight.grad.abs().sum() > 0
    assert not any(param.grad is not None for param in lm.parameters())


def test_export_folds_normalization_and_reloads_as_standard_bridge(tiny, tmp_path):
    import torch

    from inkling_duplex.qwen_audio_bridge import Qwen35AudioBridge

    lm, payload, plan = tiny
    turns = AudioInputs(payload, plan)
    bridge, stats = new_bridge(turns, lm, plan)
    expected = frozen_logits(lm, turns, [0, 1], bridge, stats)
    path = tmp_path / "bridge.pt"
    exported(bridge, stats).save(path)
    actual = frozen_logits(lm, turns, [0, 1], Qwen35AudioBridge.load(path), None)
    torch.testing.assert_close(expected, actual)
    torch.testing.assert_close(
        expected, frozen_logits(lm, turns, [0, 1], bridge, stats)
    )
    zero = frozen_logits(lm, turns, [0, 1], bridge, stats, zero=True)
    assert not torch.allclose(zero, expected)


def test_reject_wrong_turn_lengths_and_reversed_training_pairs(tiny):
    _, payload, plan = tiny
    for extra in [
        {"lengths": np.array([1, 2])},
        {"pairs": np.array([[1, 0]])},
        {"values": np.full((3, 7), np.nan)},
        {"text_ids": np.array([[0, 1], [1, 0]])},
    ]:
        with pytest.raises(ValueError):
            AudioInputs({**payload, **extra}, plan)


def test_real_qwen_layers_allow_projector_gradients_and_match_unbatched_scoring(tiny):
    import torch

    cfg = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
    from transformers import Qwen3_5ForCausalLM

    from scripts.v6_qwen_gpu import epoch_step, parity, predict

    _, data, plan = tiny
    config = cfg.Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"],
    )
    lm = Qwen3_5ForCausalLM(config).requires_grad_(False).eval()
    plan = {**plan, "embedding_dimension": 32, "batch": 2}
    inputs = AudioInputs(data, plan)
    bridge, stats = new_bridge(inputs, lm, plan)
    assert parity(lm, inputs, bridge, stats, plan)["max_choice_error"] < 1e-5
    start = bridge.projector.fc2.weight.detach().clone()
    loss = epoch_step(
        inputs, lm, bridge, stats, torch.optim.AdamW(bridge.parameters()), plan
    )
    assert np.isfinite(loss) and not torch.equal(start, bridge.projector.fc2.weight)
    text = predict(lm, inputs, None, None, plan)
    np.testing.assert_array_equal(text[0], text[1])
    actual = predict(lm, inputs, exported(bridge, stats), None, plan)
    assert actual.shape == (2, 3)
    assert not np.allclose(actual[:, :2], text[:, :2])
