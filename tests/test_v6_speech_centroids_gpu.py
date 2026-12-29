from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts import v6_speech_centroids_gpu as work
from scripts.v6_speech_centroids_data import PLAN


def example():
    text = torch.tensor([[3], [2], [1], [2], [1], [3]])
    prompt = torch.cat((text, torch.full((6, 8), 248076, dtype=torch.long)), 1)
    options = (text.reshape(6, 1, 1).expand(-1, 5, 1) * 50 + torch.arange(5)[None, :, None]).clone()
    x = torch.zeros(6, 3, 324)
    x[:, :, -3] = 0.32
    x[:, :, -4] = x[:, :, -3].cumsum(1)
    x[:, :, -1] = torch.arange(6)[:, None]
    table = torch.zeros(5, 8, 324)
    table[:, :, -3] = 0.32
    table[:, :, -4] = table[:, :, -3].cumsum(1)
    table[:, :, 0] = torch.arange(5)[:, None]
    return {
        "text": text,
        "fixed_audio": prompt,
        "candidates": options,
        "small": x,
        "audio": prompt[:, :4],
    }, table


def test_grid_preserves_script_and_cue_order():
    data, table = example()
    grid, index = work.grid(data, table)
    assert set(grid) == {"audio", "candidates", "small"}
    assert grid["audio"][:, 0].tolist() == [1] * 5 + [2] * 5 + [3] * 5
    assert grid["candidates"][:, 2, 0].tolist() == [52] * 5 + [102] * 5 + [152] * 5
    assert torch.equal(grid["small"], table.repeat(3, 1, 1))
    assert index.tolist() == [10, 5, 0, 5, 0, 10]


@pytest.mark.parametrize(
    "change", ["count", "ids", "ragged", "rank", "candidates", "prompt", "slot", "collision"]
)
def test_no_extra_prompt_or_candidate_information(change):
    data, table = example()
    if change == "count":
        data["text"][0, 0] += 1
    if change == "ids":
        data["text"] = data["text"].float()
    if change == "ragged":
        data["fixed_audio"] = data["fixed_audio"][:-1]
    if change == "rank":
        data["candidates"] = data["candidates"][:, :, 0]
    if change == "candidates":
        data["candidates"][0, 0, 0] += 1
    if change == "prompt":
        data["fixed_audio"][0, 0] += 1
    if change == "slot":
        data["fixed_audio"][:, 1] = 0
    if change == "collision":
        data["fixed_audio"][:, 0] = 0
    with pytest.raises(ValueError):
        work.grid(data, table)


def test_physical_and_logical_arms():
    assert set(work.output_names(PLAN)) == {
        "grid",
        "legacy",
        "text",
        "uniform",
        "clocked",
        "time_reversed",
        "flattened",
        "energy_only",
        "soft",
    }
    assert "oracle" not in work.output_names(PLAN)
    assert set(work.NAMES) == set(PLAN["arms"])
    assert work.rows("grid") == 15
    assert work.rows("text") == 110
    with pytest.raises(ValueError):
        work.rows("oracle")


@pytest.mark.parametrize(
    "change",
    [
        "study",
        "arms",
        "primary",
        "bins",
        "training",
        "method",
        "batch",
        "seconds",
        "labels",
        "fixed",
    ],
)
def test_only_predeclared_arms(change):
    plan = deepcopy(PLAN)
    if change in ("study", "primary"):
        plan[change] = "different"
    if change in ("arms", "labels"):
        plan[change].reverse()
    if change == "bins":
        plan["inference"]["bins"] += 1
    if change == "seconds":
        plan["inference"]["seconds_per_slot"] = 1
    if change == "training":
        plan["execution"]["training"] = True
    if change == "method":
        plan["decoding"]["method"] = "sampling"
    if change == "batch":
        plan["decoding"]["batch"] = 16
    if change == "fixed":
        plan["backbone"]["audio_start_pad_end"][1] += 1
    with pytest.raises(ValueError):
        work.output_names(plan)


def test_each_intervention_uses_its_declared_path():
    data, table = example()
    q = torch.eye(5)[[0, 1, 2, 3, 4, 0]] * 0.6 + 0.08
    for name in work.output_names(PLAN):
        inputs, control = work.inputs(name, data, table, q)
        if name == "text":
            assert inputs is data and control == "text"
            continue
        assert control is None
        if name == "legacy":
            assert inputs is data
            continue
        if name in work.GRIDS:
            assert len(inputs["small"]) == 15
            assert inputs["small"].shape[1] == 8
            continue
        if name == "clocked":
            assert torch.equal(inputs["audio"], data["audio"])
            assert torch.equal(inputs["small"][:, :, -4:], data["small"][:, :, -4:])
            continue
        assert torch.equal(inputs["audio"], data["fixed_audio"])
        if name == "uniform":
            torch.testing.assert_close(inputs["small"][:, :, 0], torch.full((6, 8), 2.0))
        if name == "soft":
            torch.testing.assert_close(inputs["small"][:, 0, 0], q @ torch.arange(5.0))
    with pytest.raises(ValueError):
        work.inputs("oracle", data, table, q)


def test_archive_hash_check(tmp_path):
    _, x = example()
    p = tmp_path / "centroids.npy"
    np.save(p, x.numpy())
    record = {"file": "centroids.npy", "sha": work.gpu.qa.digest(p), "shape": [5, 8, 324]}
    assert torch.equal(work.table(tmp_path, record), x)
    with pytest.raises(ValueError):
        work.table(tmp_path, record | {"file": "../centroids.npy"})
    with pytest.raises(ValueError):
        work.table(tmp_path, record | {"shape": [8, 5, 324]})
    with p.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        work.table(tmp_path, record)


def test_uniform_repeated_script_is_physically_computed_once(monkeypatch):
    data, table = example()
    q = torch.eye(5)[[0, 1, 2, 3, 4, 0]]
    fixed, _ = work.inputs("uniform", data, table, q)
    calls = []

    def infer(model, fields, cfg, key, bridge):
        calls.append(fields["audio"][:, 0].tolist())
        assert key == "paired"
        return {
            "generated": fields["candidates"][:, 0].numpy(),
            "lengths": np.ones(3, dtype=np.int32),
            "logp": np.zeros((3, 5)),
        }

    monkeypatch.setattr(work.gpu, "predictions", infer)
    out = work.uniform(None, fixed, {}, None)
    assert len(calls) == 1 and sorted(calls[0]) == [1, 2, 3]
    assert np.array_equal(out["generated"], data["candidates"][:, 0].numpy())
    assert out["lengths"].shape == (6,)
    for key in ("small", "candidates", "audio"):
        other = fixed | {key: fixed[key].clone()}
        other[key][0].flatten()[0] += 1
        with pytest.raises(ValueError):
            work.uniform(None, other, {}, None)
    assert len(calls) == 1
