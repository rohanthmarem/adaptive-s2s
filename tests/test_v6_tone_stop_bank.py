import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scripts import v6_tone_stop_bank as bank


class Head(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight
        self.blocks = []

    def forward(self, h):
        self.blocks.append(len(h))
        return F.linear(h, self.weight)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(torch.eye(12, dtype=torch.float16))
        self.head = Head(self.embed.weight)
        table = torch.arange(12, dtype=torch.float16)[:, None].expand(-1, 12).clone() / 8
        table[:, 10:] = 0.5
        table[2, 9] = 8
        table[3, 11] = 5
        table[5] = 0
        table[7, 6:8] = 6
        self.register_buffer("table", table)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head

    def model(self, inputs_embeds, *, use_cache):
        assert not use_cache
        return SimpleNamespace(last_hidden_state=self.table[inputs_embeds.argmax(-1)])


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.groups = []

    def forward(self, h):
        self.groups.append(len(h))
        return (h[:, 10] == 0.5)[:, None, None] * (torch.eye(4) * 2)


@pytest.fixture
def inputs(monkeypatch):
    cfg = {
        "prompt": 3,
        "cap": 6,
        "width": 12,
        "vocab": 12,
        "size": 4,
        "reserved_start": 9,
        "pad": 10,
        "stops": [11, 10],
        "head_chunk": 11,
        "micro_groups": 4,
        "teacher_pack": 4,
        "subset_normalization_max_abs": 1e-4,
    }
    monkeypatch.setattr(bank, "QUERIES", 5)
    monkeypatch.setattr(bank, "TOKENS", 75)
    monkeypatch.setattr(bank, "CONFIG", cfg.copy())
    targets = torch.tensor([
        [2, 11, -1, -1, -1, -1],
        [3, 6, 11, -1, -1, -1],
        [4, 2, 8, 11, -1, -1],
        [5, 7, 1, 3, 4, 11],
    ])
    batch = {
        "prompts": torch.tensor([[7, 0, -1], [0, -1, -1], [7, 1, 0], [1, 7, -1], [3, 0, -1]]),
        "targets": targets[None].repeat(5, 1, 1),
        "shuffled": torch.tensor([1, 2, 3, 0]).repeat(5, 1),
    }
    cfg["ordinary_exclusions"] = [9, 10, 11]
    return Decoder().eval(), Readout().eval(), batch, torch.tensor([5, 2, 4, 3]), cfg


def dense(model, batch, support):
    h, corrected, labels = [], [], []
    for prompt, answers in zip(batch["prompts"], batch["targets"], strict=True):
        for code, answer in enumerate(answers):
            previous = prompt[prompt >= 0][-1]
            for label in answer[answer >= 0]:
                state = model.table[previous]
                h.append(state)
                z = state.float()
                if state[10] == 0.5:
                    z[support[code]] += 2
                corrected.append(z)
                labels.append(label)
                previous = label
    return torch.stack(h).float(), torch.stack(corrected), torch.stack(labels)


def test_plan_matches_parent():
    plan = json.loads(Path("experiments/encoder_v6/tone_stop_bank_plan.json").read_text())
    population = plan["population"]
    assert population["split"] == "train"
    assert population["queries"] == bank.QUERIES == 271
    assert population["tokens"] == bank.TOKENS == 122203
    assert population["final_stop_positions"] == population["paths"] == bank.QUERIES * 4
    assert population["nonstop_positions"] == bank.TOKENS - population["paths"]
    assert plan["teacher"]["projection_groups"] == (bank.QUERIES + 3) // 4
    assert plan["teacher"]["head_chunks"] == (bank.TOKENS + 127) // 128
    assert population["train_sha256"] == bank.roll.INPUTS["train"]["sha"]
    assert population["initial_sha256"] == bank.roll.INPUTS["initial"]["sha"]
    assert population["model_sha256"] == bank.roll.MODEL
    assert population["context_sha256"] == bank.roll.ANCHOR
    assert population["settings_sha256"] == bank.roll.CONFIG_SHA
    assert plan["config"] == bank.CONFIG
    assert plan["hidden"]["epsilon"] == bank.EPS == 1e-6


def test_flat_order_full_support_ties_and_two_stop_boost(inputs):
    model, layer, batch, support, cfg = inputs
    frozen = {k: v.clone() for k, v in model.state_dict().items()}
    original = {k: v.clone() for k, v in batch.items()}
    result, audit = bank.build(*inputs)
    json.dumps(audit, allow_nan=False)
    assert audit["passed"] and audit["unchanged"] and audit["support_aligned"]
    assert audit["queries"] == 5 and audit["paths"] == 20
    assert audit["positions_checked"] == audit["tokens"] == 75
    assert audit["stop_positions"] == 20 and audit["nonstop_positions"] == 55
    assert audit["selected_gold_error"] <= 1e-4 and audit["max_error"] <= 1e-4
    assert audit["head_chunks"] == 7 and audit["projection_groups"] == 2
    assert model.head.blocks == ([11] * 6 + [9]) * 2
    assert sorted(layer.groups) == [15, 15, 60, 60]
    assert all(torch.equal(model.state_dict()[k], v) for k, v in frozen.items())
    assert all(torch.equal(batch[k], v) for k, v in original.items())
    assert set(result) == {
        "hidden", "lengths", "d", "stop_id", "nonstop_id", "stop_logit", "nonstop_logit"
    }
    assert torch.equal(result["lengths"], torch.tensor([[2, 3, 4, 6]] * 5))
    for name, x in result.items():
        assert x.device.type == "cpu" and not x.requires_grad and torch.isfinite(x).all()
        if name == "hidden":
            assert x.dtype == torch.float16 and x.shape == (75, 12)
        else:
            assert x.shape == ((5, 4) if name == "lengths" else (75,))
            integral = name == "lengths" or name.endswith("_id")
            assert x.dtype == (torch.int64 if integral else torch.float32)

    h, z, labels = dense(model, batch, support)
    normalized = (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)).half()
    assert torch.equal(result["hidden"], normalized)
    assert torch.equal(result["stop_id"], z[:, 10:].argmax(1) + 10)
    assert torch.equal(result["nonstop_id"], z[:, :10].argmax(1))
    assert torch.equal(result["stop_logit"], z[:, 10:].amax(1))
    assert torch.equal(result["nonstop_logit"], z[:, :10].amax(1))
    assert result["stop_id"][0] == 10 and result["nonstop_id"][1] == 9
    assert result["nonstop_id"][[0, 2, 5, 9]].tolist() == support.tolist()
    assert result["nonstop_id"][10] == 0 and result["nonstop_id"][11] == 6
    torch.testing.assert_close(result["d"], z[:, 10:].logsumexp(1) - z[:, :10].logsumexp(1))
    keys = torch.arange(len(labels)), labels
    original_logp = z.log_softmax(1)[keys]
    for boost in (-1.7, 0.0, 0.65):
        shifted = z.clone()
        shifted[:, cfg["stops"]] += boost
        measured = shifted.log_softmax(1)[keys] - original_logp
        predicted = (labels == 11).float() * boost - F.softplus(result["d"] + boost)
        predicted += F.softplus(result["d"])
        torch.testing.assert_close(measured, predicted, atol=2e-6, rtol=0)


@pytest.mark.parametrize(
    "fault",
    [
        "gap", "stop", "earlier_stop", "coverage", "support", "special", "heads", "groups",
        "order", "trainable", "training", "nonfinite",
    ],
)
def test_malformed_inputs_fail_closed(inputs, fault):
    model, layer, batch, support, cfg = inputs
    if fault == "gap":
        batch["targets"][0, 3, 2] = -1
    elif fault == "stop":
        batch["targets"][0, 0, 1] = 10
    elif fault == "earlier_stop":
        batch["targets"][0, 3, 1] = 11
    elif fault == "coverage":
        batch["targets"][0, 0, 1:3] = torch.tensor([3, 11])
    elif fault == "support":
        support[1] = support[0]
    elif fault == "special":
        support[0] = 9
    elif fault == "heads":
        cfg["head_chunk"] -= 1
    elif fault == "groups":
        cfg["micro_groups"] -= 1
    elif fault == "order":
        batch["shuffled"][1, 0] = 0
    elif fault == "trainable":
        model.embed.weight.requires_grad_(True)
    elif fault == "training":
        layer.train()
    else:
        model.table[0, 7] = torch.nan
    with pytest.raises(ValueError):
        bank.build(*inputs)


@pytest.mark.parametrize(
    "fault", ["offset", "normalizer", "support_drift", "position", "gold", "nan"]
)
def test_replay_must_cover_every_position_and_agree_with_cache(inputs, monkeypatch, fault):
    model, layer, batch, support, cfg = inputs
    parent = bank.roll.parent
    original = parent.teacher

    def changed(*args):
        cached = original(*args)
        if fault == "offset":
            cached.offsets[-1, 3, -1] = -1
        elif fault == "normalizer":
            cached.complement[-1] += 0.01
        elif fault == "support_drift":
            cached.base[-1, 0] += 1
        elif fault == "position":
            cached.positions[0] = -1
        elif fault == "gold":
            cached.gold[0] += 0.01
        else:
            cached.hidden[-1, 0] = torch.nan
        return cached

    monkeypatch.setattr(parent, "teacher", changed)
    with pytest.raises(ValueError):
        bank.build(*inputs)
