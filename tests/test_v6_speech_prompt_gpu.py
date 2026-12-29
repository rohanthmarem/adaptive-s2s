import json
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from scripts import v6_speech_prompt_gpu as gpu

PLAN = json.loads(Path("experiments/encoder_v6/speech_prompt_plan.json").read_bytes())
BASE = json.loads(Path("experiments/encoder_v6/native_code_plan.json").read_bytes())
MANIFEST = json.loads(Path("experiments/encoder_v6/native_code_inputs.json").read_bytes())


class TinyEmbedding(nn.Embedding):
    def forward(self, ids):
        return super().forward(ids.remainder(self.num_embeddings))


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.word = TinyEmbedding(24, 12)
        self.output = nn.Linear(12, 24)

    def get_input_embeddings(self):
        return self.word

    def get_output_embeddings(self):
        return self.output

    def model(self, inputs_embeds, use_cache, cache=None):
        state = inputs_embeds.cumsum(dim=1)
        if cache is not None:
            state = state + cache
        return SimpleNamespace(
            last_hidden_state=state / 4, cache=state[:, -1:] if use_cache else None
        )


@pytest.fixture()
def tiny():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(907)
        model = TinyDecoder().eval().requires_grad_(False)
        source = torch.randn(5, 8, 12)
    data = {
        "audio": torch.tensor([[16, 248070, *([248076] * 8), 248071, 5]] * 5),
        "codes": torch.arange(5),
        "target": torch.tensor([[2, i + 4, 1] for i in range(5)]),
        "pairs": torch.tensor(list(combinations(range(5), 2))),
    }
    cfg = gpu.settings(PLAN, BASE, MANIFEST) | {
        "pad": 23,
        "stops": [1, 23],
        "epochs": 2,
        "embedding_dimension": 12,
        "parameters": 60,
        "shared": 12,
        "vocab_chunk": 7,
        "examples": {"train": [5, 10], "val": [5, 10]},
    }
    return model, source, data, cfg


def test_training_configuration_and_frozen_controls():
    cfg = gpu.settings(PLAN, BASE, MANIFEST)
    assert cfg["parameters"] == 5120 and cfg["shared"] == 1024
    assert cfg["max_new_tokens"] == 40 and cfg["batch"] == 8
    assert cfg["lr"] == 0.06 and cfg["beta"] == 4 and cfg["epochs"] == 10
    assert cfg["stops"] == MANIFEST["stops"]
    assert cfg["examples"] == BASE["training"]["examples"]
    assert gpu.conditions(PLAN) == [
        "transfer",
        "reverse",
        "pooled",
        "shared",
        "uniform",
        "initial",
        "zero",
        "text",
    ]


@pytest.mark.parametrize(
    ("section", "field", "bad"),
    [
        ("training", "parameters", 40960),
        ("training", "shared", 5120),
        ("training", "radius", 1.0),
        ("training", "arms", ["transfer"]),
        ("training", "epochs", 0),
        ("training", "batch_pairs", 1),
        ("training", "examples", {}),
        ("training", "lr", 0),
        ("training", "optimizer", "SGD"),
        ("backbone", "revision", "other"),
        ("decoding", "batch", 1),
        ("test_bank", "codes", 6),
        ("test_bank", "conditions", ["transfer", "oracle"]),
        ("test_bank", "rows", 4),
    ],
)
def test_guard_invalid_configuration(section, field, bad):
    broken = deepcopy(PLAN)
    broken[section][field] = bad
    with pytest.raises(ValueError):
        gpu.settings(broken, BASE, MANIFEST)


def test_smoke_has_finite_improvement_and_exact_reset(tiny):
    model, source, data, cfg = tiny
    original = source.clone()
    params = gpu.native.parameter_versions(model)
    smoke = gpu.smoke(model, source, data, cfg)
    assert smoke["final"] < smoke["initial"]
    assert smoke["before"] != smoke["after"]
    assert smoke["reset"] and smoke["steps"] == 8
    assert torch.equal(source, original)
    assert params == gpu.native.parameter_versions(model)
    assert all(p.grad is None for p in model.parameters())


def test_smoke_rejects_mutable_decoder(tiny):
    model, source, data, cfg = tiny
    model.output.requires_grad_(True)
    with pytest.raises(ValueError):
        gpu.smoke(model, source, data, cfg)


@pytest.mark.parametrize("variant", gpu.VARIANTS)
def test_training_reload_and_paired_schedule(tiny, tmp_path, variant):
    model, source, data, cfg = tiny
    original = source.clone()
    before = gpu.native.parameter_versions(model)
    record = gpu.fit(model, source, data, data, variant, cfg, tmp_path)
    assert before == gpu.native.parameter_versions(model)
    assert torch.equal(source, original)
    assert len(record["validation"]) == 3
    assert len(record["training"]) == 2
    assert record["swaps"] == [
        int(gpu.native.base.exchange(10, i, cfg["seed"]).sum()) if variant == "reverse" else 0
        for i in (1, 2)
    ]
    assert record["epoch"] == int(np.argmin(record["validation"]))
    assert record["greedy_identical"] and record["replay_error"] == 0
    assert record["parameters"] == (12 if variant == "shared" else 60)
    chosen = gpu.restore(tmp_path, source, variant)
    assert chosen.variant == variant
    assert torch.equal(chosen.source, source)
    scores = np.load(tmp_path / f"{variant}_dev.npy", allow_pickle=False)
    assert scores.shape == (3, 16)
    sample = gpu.native.dev_indices(data)
    anchor = gpu.SpeechPrompt(source, variant)
    assert np.array_equal(scores[0], gpu.native.measure(model, anchor, data, cfg, sample).numpy())
    assert np.array_equal(
        scores[record["epoch"]], gpu.native.measure(model, chosen, data, cfg, sample).numpy()
    )
    with pytest.raises(ValueError):
        gpu.restore(tmp_path, source + 1, variant)


def test_earliest_minimum_selects_unmodified_speech(tiny, tmp_path, monkeypatch):
    model, source, data, cfg = tiny
    monkeypatch.setattr(gpu.native, "measure", lambda *args: torch.full((16,), -3.0))
    result = gpu.fit(model, source, data, data, "transfer", cfg, tmp_path)
    assert result["epoch"] == 0
    layer = gpu.restore(tmp_path, source, "transfer")
    assert not layer.delta.count_nonzero()
    assert torch.equal(layer.values(), source)


def test_no_silent_fit_without_a_valid_development_risk(tiny, tmp_path, monkeypatch):
    model, source, data, cfg = tiny
    monkeypatch.setattr(gpu.native, "measure", lambda *args: torch.full((16,), float("nan")))
    with pytest.raises(FloatingPointError):
        gpu.fit(model, source, data, data, "transfer", cfg, tmp_path)
    assert not (tmp_path / "transfer.pt").exists()


def test_wrong_variant_cannot_be_reloaded(tiny, tmp_path):
    _, source, _, _ = tiny
    torch.save(gpu.SpeechPrompt(source, "reverse").export(), tmp_path / "transfer.pt")
    with pytest.raises(ValueError):
        gpu.restore(tmp_path, source, "transfer")


def test_template_projection_and_grid_are_the_same(tiny):
    model, _, data, cfg = tiny

    class Projector(nn.Module):
        def forward(self, x):
            return x[:, :, :12] * 2

    values = torch.randn(5, 8, 324)
    values[:, :, -3] = 0.32
    values[:, :, -4] = values[:, :, -3].cumsum(1)
    source = gpu.project(model, Projector(), values)
    assert source.shape == (5, 8, 12)
    assert torch.equal(source, values[:, :, :12] * 2)
    panel = {
        "audio": data["audio"][:2],
        "candidates": data["target"].expand(2, -1, -1),
        "text": torch.tensor([[16, 5], [16, 6]]),
    }
    held = gpu.native.cross(panel)
    for name in ("text", "zero", "initial"):
        pred = gpu.evaluate(model, source, held, cfg, name, None)
        assert pred["logp"].shape == (10, 5)
        if name in ("text", "zero"):
            for x in pred.values():
                assert np.array_equal(x[:1].repeat(5, axis=0), x[:5])
        else:
            assert np.ptp(pred["logp"][:5, 0]) > 0


def test_projection_fails_on_incomplete_or_wrong_width(tiny):
    model, _, _, _ = tiny
    for x in (torch.zeros(5, 8, 324), torch.ones(4, 8, 324), torch.ones(5, 8, 323)):
        with pytest.raises(ValueError):
            gpu.project(model, nn.Identity(), x)


@pytest.mark.parametrize("variant", gpu.VARIANTS)
def test_exact_selected_values_for_serving(tiny, tmp_path, variant):
    model, source, data, cfg = tiny
    record = gpu.fit(model, source, data, data, variant, cfg, tmp_path)
    chosen = gpu.restore(tmp_path, source, variant)
    saved = np.load(tmp_path / f"{variant}_slots.npy", allow_pickle=False)
    assert torch.equal(torch.from_numpy(saved), chosen.values())
    assert record["slots"] == gpu.audit.hash_tensors([("slots", chosen.values())])


def test_detects_a_restored_buffer_change_even_if_scores_and_tokens_tie(
    tiny, tmp_path, monkeypatch
):
    model, source, data, cfg = tiny
    stable = torch.zeros(16)

    def scores(*args):
        return stable

    original = gpu.restore

    def wrong_buffer(*args):
        layer = original(*args)
        layer.source[0, 0, 0] += 0.01
        return layer

    monkeypatch.setattr(gpu, "restore", wrong_buffer)
    monkeypatch.setattr(gpu.native, "measure", scores)
    with pytest.raises(ValueError, match="selected prompt values"):
        gpu.fit(model, source, data, data, "transfer", cfg, tmp_path)


def test_restore_places_weights_before_computing_slot_statistics(tiny, tmp_path, monkeypatch):
    _, source, _, _ = tiny
    torch.save(gpu.SpeechPrompt(source, "transfer").export(), tmp_path / "transfer.pt")
    seen = []
    loader = torch.load

    def read(*args, **kwargs):
        seen.append(kwargs["map_location"])
        return loader(*args, **kwargs)

    monkeypatch.setattr(torch, "load", read)
    gpu.restore(tmp_path, source, "transfer")
    assert seen == [source.device]
