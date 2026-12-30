from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from inkling_duplex.tone_memory import ToneAdapter
from scripts import v6_tone_memory_export as export


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-6
        self.weight = nn.Parameter(torch.linspace(-0.5, 0.5, 8))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return (y * (1 + self.weight.float())).to(x.dtype)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(30, 8)
        self.norm = Norm()
        self.head = nn.Linear(8, 30, bias=False)
        self.head.weight = self.embed.weight

    def get_output_embeddings(self):
        return self.head

    @property
    def model(self):
        return self

    def forward(self, input_ids, use_cache):
        assert not use_cache and input_ids.min() >= 0
        return SimpleNamespace(last_hidden_state=self.norm(self.embed(input_ids)))


def test_text_tap_drops_padding_restores_order_and_removes_hook(monkeypatch):
    torch.manual_seed(14)
    model = Toy().half().eval().requires_grad_(False)
    ids = np.asarray([[3, 4, 5, -1], [4, 2, -1, -1], [5, 6, 7, -1], [8, 9, 10, 11]])
    monkeypatch.setattr(export, "TOKENS", (7, 4))
    monkeypatch.setattr(export, "WIDTH", 8)
    raw, report = export.extract(model, ids, ToneAdapter(8))
    assert not model.norm._forward_pre_hooks
    assert np.array_equal(raw, model.embed.weight[[5, 2, 7, 11]].numpy())
    assert report["rows"] == 4 and report["tokens"] == 12
    assert report["zero"] == report["disabled"] == 0
    with pytest.raises((IndexError, RuntimeError, ValueError)):
        export.extract(model, np.array([[35, 4]]), ToneAdapter(8))
    assert not model.norm._forward_pre_hooks


def test_wrong_norm_cannot_certify(monkeypatch):
    model = Toy().half().eval().requires_grad_(False)
    monkeypatch.setattr(export, "TOKENS", (3, 4))
    monkeypatch.setattr(export, "WIDTH", 8)
    monkeypatch.setattr(model.norm, "forward", lambda x: x)
    with pytest.raises(ValueError):
        export.extract(model, np.asarray([[1, 2, 4]]), ToneAdapter(8))


def test_normalization_replay_checks_the_entire_native_grid(monkeypatch):
    model = Toy().half().eval().requires_grad_(False)
    monkeypatch.setattr(export, "TOKENS", (3, 4))
    monkeypatch.setattr(export, "WIDTH", 8)
    native = model.norm.forward

    def changed(x):
        result = native(x)
        if x.ndim == 3:
            result[:, 0, 0] += 0.25
        return result

    monkeypatch.setattr(model.norm, "forward", changed)
    with pytest.raises(ValueError, match="Native RMSNorm"):
        export.extract(model, np.asarray([[1, 2, 4]]), ToneAdapter(8))
    assert not model.norm._forward_pre_hooks


def test_return_contract():
    data = {k: np.ones((n, export.WIDTH), np.float16) for k, n in export.COUNTS.items()}
    data.update(
        norm=np.zeros(export.WIDTH, np.float16),
        head=np.ones((2, export.WIDTH), np.float16),
        eps=np.array(1e-6, dtype=np.float64),
    )
    export.validate(data)
    for bad in (
        {"raw": data["train"]},
        {"novel": data["p45"]},
        {"eps": np.array([1e-6])},
        {"eps": np.array(1e-5)},
        {"train": data["train"].astype("f4")},
        {"head": np.full_like(data["head"], np.inf)},
    ):
        with pytest.raises(ValueError):
            export.validate(data | bad)


def test_manifest_blocks_non_text_uploads(tmp_path):
    files = {name: "a" * 64 for name in export.NAMES}
    valid = export.header(files)
    assert {k for k in valid["files"] if not k.endswith(".py")} == {
        "train.npz",
        "p45.npz",
        "novel.npz",
    }
    for bad in ("grade.npy", "speech.wav", "prior.json", "keys", "ground_truth"):
        with pytest.raises(ValueError):
            export.header(files | {bad: "0" * 64})
    with pytest.raises(ValueError):
        export.header(files | {"train.npz": "unknown"})
    for name in ("", "../q", "0" * 33, "g" * 32):
        with pytest.raises(ValueError):
            export.folder(name)
