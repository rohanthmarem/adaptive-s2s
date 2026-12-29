from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from inkling_duplex.timed_bridge import TimedBridge
from inkling_duplex.utterance_bridge import SlotConfig
from scripts import run_v6_guidance as job
from scripts import v6_guidance_gpu as gpu


def fixture():
    torch.manual_seed(903)
    x = torch.randn(6, 3, 10)
    valid = torch.arange(3)[None, :] < torch.tensor((2, 1, 2, 3, 3, 2))[:, None]
    x[..., -3] = 0.32
    x[..., -4] = x[..., -3].cumsum(1)
    x[~valid] = 0
    net = (
        TimedBridge.from_chunks(SlotConfig(10, 1, 16, 32, 699), x, 0.13)
        .requires_grad_(False)
        .eval()
    )

    fields = {"small": x, "text": torch.tensor([[7], [8], [7], [8], [7], [8]])}
    bank = {k: torch.softmax(torch.randn(6, 5), -1) for k in gpu.parent.READERS}
    bank["hard"] = torch.eye(5)[torch.arange(6) % 5]
    bank.update(axes=torch.randn(4, 32), center=torch.randn(32))
    ids = torch.zeros(6, 5, dtype=torch.long)
    ids[:, 0] = fields["text"][:, 0]
    for i, n in enumerate(valid.sum(1).tolist()):
        ids[i, 1 : 1 + n] = 699
        ids[i, n + 1] = 4
    options = torch.tensor([[[11, 12, 0], [5, 6, 10], [9, 0, 0]]]).expand(6, -1, -1).clone()
    fields.update(audio=ids, candidates=options)
    return fields, net, bank


CFG = {"pad": 0, "stops": [12], "max_new_tokens": 6, "batch": 4, "vocab_chunk": 5}


class ToyModel:
    def __init__(self):
        self.emb = nn.Embedding(700, 32)
        self.head = nn.Linear(32, 700)
        self.routes = []

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.head

    def model(self, inputs_embeds, use_cache, cache=None):
        self.routes.append((len(inputs_embeds), inputs_embeds.shape[1], use_cache))
        if cache is None:
            cache = torch.zeros_like(inputs_embeds[:, :1])
        h = inputs_embeds.cumsum(1) + cache
        return SimpleNamespace(last_hidden_state=h, cache=h[:, -1:] if use_cache else None)


@pytest.mark.parametrize("name", job.PLAN["arms"])
@torch.no_grad()
def test_every_arm_preserves_row_count_padding_and_mixed_prefix_lengths(name):
    data, net, bank = fixture()
    before = {k: v.clone() for k, v in data.items()}
    lm = ToyModel()
    result = gpu.predict(lm, data, bank, CFG, net, name, gpu.guide.Rule())
    assert result["logp"].shape == (6, 3)
    assert result["generated"].shape == (6, 6)
    assert (result["logp"] <= 0).all() and np.isfinite(result["logp"]).all()
    assert np.all(result["generated"][np.arange(6)[None, :] >= result["lengths"][:, None]] == 0)
    assert all(torch.equal(data[k], x) for k, x in before.items())
    if name == "text":
        for key in result:
            assert np.array_equal(result[key][0], result[key][2])
    if name in ("wf_gated", "small_contrast", "isolated", "silent", "exchanged"):
        assert all(i == j for i, j in zip(lm.routes[::2], lm.routes[1::2], strict=True))


@torch.no_grad()
def test_zero_gain_exact_reduction_and_clock_only_ablation():
    data, net, bank = fixture()
    lm = ToyModel()

    def run(name, alpha=1):
        return gpu.predict(lm, data, bank, CFG, net, name, gpu.guide.Rule(alpha))

    def same(a, b):
        return all(np.array_equal(a[k], b[k]) for k in a)

    assert same(run("small_contrast", 0), run("legacy"))
    assert same(run("wf_gated", 0), run("direction"))
    assert not same(run("wf_gated"), run("direction"))
    assert not same(run("wf_gated"), run("silent"))
    clock = run("clock")
    data["small"][0, :2, :-4] += 100
    assert same(clock, run("clock"))
    with pytest.raises(ValueError):
        run("unknown")
    data["small"][0, 2, 0] = 1
    with pytest.raises(ValueError):
        run("clock")


def test_exchanged_moves_ids_and_frames_together_and_never_changes_candidates():
    data, _, _ = fixture()
    other = gpu.swap_audio(data)
    for key in ("audio", "small"):
        assert torch.equal(other[key], data[key].roll(-2, 0))
    for key in ("text", "candidates"):
        assert other[key] is data[key]
    data["candidates"][0, 0, 0] = 8
    with pytest.raises(ValueError):
        gpu.swap_audio(data)


def test_no_alpha_selection_and_no_extra_training():
    assert gpu.output_names(job.PLAN) == tuple(job.PLAN["arms"])
    for section, field, value in [
        ("inference", "alpha", 0.5),
        ("inference", "relative_probability", 0.2),
        ("execution", "training", True),
        ("execution", "batch", 16),
        ("decoding", "method", "beam"),
        ("decoding", "max_new_tokens", 64),
    ]:
        plan = deepcopy(job.PLAN)
        plan[section][field] = value
        with pytest.raises(ValueError):
            gpu.output_names(plan)
    with pytest.raises(ValueError):
        gpu.output_names(job.PLAN | {"arms": list(reversed(job.PLAN["arms"]))})
