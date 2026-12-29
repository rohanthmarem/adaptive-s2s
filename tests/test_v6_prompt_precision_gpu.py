import numpy as np
import pytest
import torch
from torch import nn

from scripts import v6_prompt_precision_gpu as gpu


class Projector(nn.Module):
    def __init__(self, vary):
        super().__init__()
        self.vary = vary
        self.batches = []

    def forward(self, features):
        self.batches.append(len(features))
        return features[..., :4] + (len(features) / 5000 if self.vary else 0)


def example():
    groups = torch.arange(5).repeat(3)
    seq = torch.zeros(15, 13, dtype=torch.long)
    for k in range(3):
        seq[k * 5 : k * 5 + 5, : 11 + k] = 1
    return {"audio": seq, "codes": groups, "candidates": torch.ones(15, 5, 3, dtype=torch.long)}


def test_captures_both_greedy_and_teacher_forced_batch_layouts():
    result = gpu.geometry(example(), {"batch": 8, "pad": 0})
    assert [len(v) for v in result["greedy"]] == [5, 5, 5]
    assert [len(v) for v in result["scores"]] == [8] * 9 + [3]
    expected = torch.arange(5).repeat(3)
    assert torch.equal(torch.cat(result["greedy"]), expected)
    assert torch.equal(torch.cat(result["scores"]), expected.repeat_interleave(5))


@pytest.mark.parametrize("n", [1, 3, 5, 8])
@pytest.mark.parametrize("vary", [False, True])
def test_tracks_fp16_changes_before_language_model(n, vary):
    projector = Projector(vary)
    centers = torch.full((5, 8, 324), 0.4)
    template = projector(centers)
    ids = torch.arange(n) % 5
    info = gpu.difference(projector, centers, template, ids)
    assert info["size"] == n and info["values"] == n * 8 * 4
    assert projector.batches == [5, n]
    changed = vary and n != 5
    assert info["half_changed"] == (n * 8 * 4 if changed else 0)
    assert info["float_changed"] == info["half_changed"]
    assert bool(info["max_abs"]) == changed


@pytest.mark.parametrize("key", ["audio", "codes", "candidates"])
def test_no_ragged_script_batches(key):
    data = example()
    data[key] = data[key][:-1]
    with pytest.raises(ValueError):
        gpu.geometry(data, {"batch": 8, "pad": 0})


@pytest.mark.parametrize("kind", ["code", "choices", "order", "batch", "empty"])
def test_probe_rejects_mismatched_orders(kind):
    data = example()
    if kind == "code":
        data["codes"][3] = 7
    elif kind == "choices":
        data["candidates"][1, 2, 0] = 0
    elif kind == "order":
        data["codes"] = data["codes"].flip(0)
    elif kind == "empty":
        data["audio"][5] = 0
    with pytest.raises(ValueError):
        gpu.geometry(data, {"batch": 4 if kind == "batch" else 8, "pad": 0})


def test_expected_output_partition():
    names = gpu.names()
    assert len(names) == 25
    assert {"old_bridge.npz", "initial.npz", "cached_initial.npz", "repeat_initial.npz"} <= names
    for tag in ["transfer", "shared", "reverse", "pooled", "uniform", "text", "zero"]:
        assert {p + tag + ".npz" for p in ("", "cached_", "repeat_")} <= names


def test_device_enforces_exact_selected_weights(tmp_path):
    table = torch.ones(5, 8, 4)
    layer = gpu.previous.SpeechPrompt(table, "reverse")
    torch.save(layer.export(), tmp_path / "reverse.pt")
    with pytest.raises(ValueError):
        gpu.previous.restore(tmp_path, table + 1e-5, "reverse")


def test_only_finite_predictions(tmp_path):
    arrays = {
        "logp": np.ones((15, 5)),
        "generated": np.zeros((15, 20), dtype=np.int64),
        "lengths": np.ones(15, dtype=np.int64),
    }
    gpu.save(tmp_path, "transfer", arrays)
    with np.load(tmp_path / "transfer.npz", allow_pickle=False) as z:
        assert np.array_equal(z["logp"], arrays["logp"])
    with pytest.raises(FileExistsError):
        gpu.save(tmp_path, "transfer", arrays)
    arrays["logp"][0, 0] = np.nan
    with pytest.raises(ValueError):
        gpu.save(tmp_path, "initial", arrays)
    assert not (tmp_path / "initial.npz").exists()
