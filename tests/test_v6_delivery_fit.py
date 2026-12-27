from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts import v6_delivery_data as data
from scripts import v6_delivery_fit as gpu


def sample():
    return {
        "audio": np.array([[8, 248070, *([248076] * 8), 248071, 9]] * 2, np.int32),
        "target": np.array([[53, 11, 248044], [52, 18, 11]], np.int32),
        "small": np.eye(5, dtype=np.float32)[[1, 0]],
        "pairs": np.array([[0, 1]], np.int32),
    }


def settings():
    return data.FROZEN | data.TRAINING | {"stops": [11, 12], "embedding_dimension": 32}


def test_immutable_inputs_and_distinct_controls():
    raw = sample()
    sample_t = gpu.validate(raw, settings(), 1)
    changed = gpu.reply.exchange(32, 1, 47621)
    assert torch.equal(
        changed, torch.rand(32, generator=torch.Generator().manual_seed(350735)) < 0.5
    )
    false = torch.tensor([False])
    true = ~false
    selection = torch.tensor([0])
    x, y = [
        gpu.reply.examples(sample_t, selection, gpu.alias(study), true)
        for study in ("requested", "randomized")
    ]
    assert torch.equal(x[0], y[0])
    assert torch.equal(x[2], y[2])
    assert torch.equal(x[1], sample_t["target"][[0, 1, 1, 0]])
    assert torch.equal(y[1], sample_t["target"][[1, 0, 0, 1]])
    assert torch.equal(
        x[1], gpu.reply.examples(sample_t, selection, gpu.alias("randomized"), false)[1]
    )
    assert tuple(gpu.alias(k) for k in data.PLAN["studies"]) == ("paired", "shuffled")
    with pytest.raises(ValueError):
        gpu.alias("unknown")


@pytest.mark.parametrize(
    "key,index,bad",
    [
        ("pairs", (0, 1), 0),
        ("small", (0, 1), 0),
        ("small", (0, 1), float("nan")),
        ("audio", (0, 10), 3),
        ("audio", (0, 2), 5),
        ("target", (1, 1), 248044),
        ("target", (0, 1), 42),
        ("target", (1, 1), 12),
        ("target", (0, 0), 248076),
        ("audio", (0, 0), 6),
    ],
)
def test_reject_bad_pair_payload(key, index, bad):
    raw = sample()
    raw[key][index] = bad
    with pytest.raises(ValueError):
        gpu.validate(raw, settings(), 1)


def test_training_loader_forbids_unregistered_arrays_or_a_test_split(tmp_path):
    with pytest.raises(ValueError):
        gpu.loaded(tmp_path, "test", {}, settings())
    extra = sample() | {"paths": np.array(["other"])}
    with pytest.raises(ValueError):
        gpu.validate(extra, settings(), 1)
    with pytest.raises(ValueError):
        gpu.validate(sample(), settings(), 2)


def test_injection_training_selection_replay_and_identical_teacher_tie(tmp_path):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.set_num_threads(1)
    torch.manual_seed(66)
    lm = (
        Qwen3_5ForCausalLM(
            Qwen3_5TextConfig(
                vocab_size=248080,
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
        )
        .eval()
        .requires_grad_(False)
    )
    old = deepcopy(lm.state_dict())
    cfg = settings() | {"epochs": 2, "batch_pairs": 1, "wiring": {"pairs": 1, "steps": 2}}
    rows = gpu.validate(sample(), cfg, 1)
    wiring = gpu.smoke(lm, rows, cfg)
    assert wiring["initial"] > wiring["final"]
    path = tmp_path / "weights.pt"
    scores, details = gpu.fit(lm, rows, rows, "requested", cfg, path)
    index = details["epoch"] - 1
    assert index == int(np.argmin(details["validation"]))
    assert details["parameters"] == 5 * 8 * 32
    assert details["swaps"] == [0, 0]
    assert scores.shape == (2, 4)
    table = gpu.DeliveryTokens.restore(torch.load(path, weights_only=True))
    assert torch.equal(gpu.reply.paired_predictions(lm, table, rows, "paired", cfg), scores[index])
    assert all(torch.equal(v, lm.state_dict()[k]) for k, v in old.items())
    assert all(p.grad is None for p in lm.parameters())
    rows["target"][1] = rows["target"][0]
    ties = gpu.reply.paired_predictions(lm, table, rows, "paired", cfg)
    torch.testing.assert_close(ties[::2], ties[1::2])


def test_qwen_endoftext_is_padding_only_after_the_required_end_marker():
    raw = sample()
    cfg = settings() | {"stops": [248046, 248044]}
    target = raw["target"]
    target[target == 11] = 248046
    actual = gpu.validate(raw, cfg, 1)
    assert actual["target"].tolist() == target.tolist()
    for index in (0, 1):
        faulty = deepcopy(raw)
        faulty["target"][1, index] = cfg["pad"]
        with pytest.raises(ValueError):
            gpu.validate(faulty, cfg, 1)
