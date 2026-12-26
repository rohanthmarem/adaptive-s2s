from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F


@pytest.fixture
def job(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_dialogue_gpu

    return v6_dialogue_gpu


def test_compression_preserves_full_vocabulary_loss_greedy_and_derivative(job):
    gen = torch.Generator().manual_seed(4)
    raw = torch.randn(6, 13, generator=gen, requires_grad=True)
    delta = torch.randn(6, 3, generator=gen, requires_grad=True)
    with torch.no_grad():
        raw[0] = 0
        delta[0] = 0
    letters = [1, 4, 9]
    labels = torch.arange(6) % 3
    exact = raw.index_add(1, torch.tensor(letters), delta)
    loss = F.cross_entropy(exact, torch.tensor(letters)[labels])
    expected = torch.autograd.grad(loss, (raw, delta))
    compressed = job.collapse(raw, letters)
    candidate = job.adjust(compressed, delta)
    actual = F.cross_entropy(candidate[:, :4], labels)
    grads = torch.autograd.grad(actual, (raw, delta))
    torch.testing.assert_close(loss, actual)
    for a, b in zip(expected, grads, strict=True):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(job.greedy(candidate, letters), exact.argmax(1))


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(25, 8)
        self.output = nn.Linear(8, 25, bias=False)

    def forward(self, inputs_embeds, use_cache, logits_to_keep):
        hidden = self.model(inputs_embeds, use_cache).last_hidden_state
        return SimpleNamespace(logits=self.output(hidden[:, -logits_to_keep:]))

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.output

    def model(self, inputs_embeds, use_cache):
        return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))


def sample():
    x = np.random.default_rng(15).normal(size=(7, 10)).astype("f")
    return {"values": x, "lengths": np.array([1, 2, 1, 3]),
                "classes": np.array([0, 1, 2, 2]), "pairs": np.array([[0, 1]]),
                "audio_ids": np.array([[2, 14, 8, 0, 0], [1, 14, 14, 5, 0],
                                    [2, 14, 4, 1, 0], [1, 14, 14, 14, 4]]),
                "text_ids": np.array([[2, 8], [1, 5], [2, 4], [1, 4]])}


PLAN = {"pad": 0, "audio_start_pad_end": [13, 14, 15], "chunk_width": 10,
        "embedding_dimension": 8, "projector_hidden": 7, "choices": [6, 7, 8],
        "training": {"tokens": 24, "batch": 2, "head_batch": 3, "eval_batch": 4,
                     "choice_weight": .35, "prior_power": .35, "pair_weight": .30, "pair_batch": 1,
                     "head_epochs": 2, "head_warmup": .0015, "weight_decay": .005}}


def test_cached_then_joint_updates_change_only_head_and_soft_embeddings(job):
    torch.manual_seed(19)
    lm = TinyLM().requires_grad_(False)
    data = job.Training(sample(), PLAN)
    from v6_qwen_gpu import new_bridge

    bridge, stats = new_bridge(data, lm, PLAN)
    original = job.exported(bridge, stats)
    norm = job.restore(original, stats)
    for a, b in zip(job.exported(norm, stats).parameters(), original.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    stored = job.collect(lm, data, bridge, stats, PLAN)
    output, loss = job.fit_head(stored, data, PLAN)
    assert len(loss) == 2 and all(np.isfinite(loss))
    before = job.scored(stored, output, PLAN)
    optimizer = torch.optim.AdamW([*bridge.parameters(), *output.parameters()], lr=.002)
    job.fit_epoch(lm, data, bridge, stats, output, optimizer, PLAN)
    after = job.scored(job.collect(lm, data, bridge, stats, PLAN), output, PLAN)
    assert all(p.grad is None for p in lm.parameters())
    assert bridge.projector.fc2.weight.grad.abs().sum() > 0
    assert output.weight.grad.abs().sum() > 0
    assert before.shape == after.shape == (4, 4)
    assert not np.allclose(before, after)


def test_dev_swaps_donor_chunks_without_moving_text(job):
    data = sample()
    data["donor"] = np.array([2, 3, 0, 1])
    data["swapped"] = data["audio_ids"][[2, 3, 0, 1]]
    data["no_prior"] = data["audio_ids"]
    with pytest.raises(ValueError):
        job.development(data, PLAN)
    del data["pairs"], data["classes"]
    turns = job.development(data, PLAN)
    assert torch.equal(turns["permuted"].text, turns["audio"].text)
    assert turns["permuted"].lengths.tolist() == [1, 3, 1, 2]
    assert turns["permuted"].offsets.tolist() == [3, 4, 0, 1]
    assert turns["audio"].values.data_ptr() == turns["permuted"].values.data_ptr()


def test_three_class_loss_punishes_reversed_audio_and_respects_full_off_vocabulary(job):
    raw = torch.zeros(6, 6)
    raw[4, 0], raw[5, 1] = 3., 3.
    y = torch.tensor([0, 1, 2, 2])
    weights = torch.ones(3)
    correct = job.cost(raw, y, weights, PLAN["training"])
    reverse = job.cost(raw[[0, 1, 2, 3, 5, 4]], y, weights, PLAN["training"])
    raw[0, 3] = 15
    assert correct < reverse and correct < job.cost(raw, y, weights, PLAN["training"])


def test_three_way_training_and_reloading_preserves_abstentions_and_swaps(job, tmp_path):
    from v6_qwen_gpu import new_bridge

    torch.manual_seed(32)
    plan = PLAN | {"seed": 11, "training": PLAN["training"] | {"epochs": 2, "rate": .001, "head_rate": .001}}
    lm = TinyLM().requires_grad_(False)
    train = job.Training(sample(), plan)
    raw = sample()
    raw["donor"] = np.array([2, 3, 0, 1])
    raw["swapped"] = raw["audio_ids"][[2, 3, 0, 1]]
    raw["no_prior"] = raw["audio_ids"]
    del raw["pairs"], raw["classes"]
    dev = job.development(raw, plan)
    bridge, stats = new_bridge(train, lm, plan)
    result = job.transfer(lm, train, dev, job.exported(bridge, stats), plan, tmp_path)
    assert len(result["loss"]) == 2 and len(result["export_errors"]) == 3
    reloaded = job.Qwen35AudioBridge.load(tmp_path / "joint_2.pt")
    head = nn.Linear(8, 3)
    head.load_state_dict(torch.load(tmp_path / "joint_2_head.pt", weights_only=True))
    with np.load(tmp_path / "dev.npz") as data:
        assert len(data.files) == 11
        for tag, turns in dev.items():
            stored = job.collect(lm, turns, reloaded, None, plan)
            np.testing.assert_array_equal(job.scored(stored, head, plan), data["joint_2/" + tag])
