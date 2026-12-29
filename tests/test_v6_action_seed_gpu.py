from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest
import torch
from test_v6_native_code_gpu import fixture, prompt
from test_v6_speech_prompt_gpu import TinyDecoder

from scripts import v6_action_seed_data as study
from scripts import v6_action_seed_gpu as gpu


def population():
    entry = fixture()
    another = torch.tensor([prompt(8)] * 4)
    return {
        "audio": torch.cat([entry["audio"], another]),
        "codes": torch.cat([entry["codes"], torch.tensor([0, 1, 3, 4])]),
        "target": torch.cat([entry["target"], torch.tensor([[10, i, 3, 0] for i in [5, 7, 8, 9]])]),
        "pairs": torch.tensor(list(combinations(range(5), 2)) + list(combinations(range(5, 9), 2))),
    }


def arrange(root):
    cfg = deepcopy(study.settings())
    cfg["backbone"].update(pad=0, embedding_dimension=12)
    cfg["training"].update(
        parameters=480,
        examples={"train": [5, 10], "val": [9, 16]},
        epochs=2,
        batch_pairs=4,
        micro_pairs=2,
        wiring={"pairs": 4, "steps": 4},
    )
    cfg["decoding"].update(max_new_tokens=4)
    stamp = {"stops": [3, 0], "files": {}}
    for p, values in [("train", fixture()), ("val", population())]:
        payload = {
            k: v.numpy().astype(np.int64 if k in ("pairs", "codes") else np.int32)
            for k, v in values.items()
        }
        name = p + "_code.npz"
        np.savez(root / name, **payload)
        stamp["files"][p] = {
            "file": name,
            "sha": gpu.qa.digest(root / name),
            "shapes": {k: list(v.shape) for k, v in payload.items()},
        }
    ids = np.random.default_rng(47).integers(0, 12, (5, 3, 8, 1), dtype=np.int64)
    ids = np.stack([ids, ids + 12])
    np.savez(root / "initial.npz", ids=ids)
    stamp["initial"] = {
        "sha": gpu.qa.digest(root / "initial.npz"),
        "file": "initial.npz",
        "shapes": {"ids": list(ids.shape)},
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(907)
        model = TinyDecoder().eval().requires_grad_(False)
    return model, cfg, stamp


def test_each_prompt_crosses_all_codes_including_the_missing_class():
    sets = gpu.scenarios(population())
    assert [a["candidates"].shape for a in sets] == [(5, 5, 4), (5, 4, 4)]
    assert [a["audio"][:, 0].tolist() for a in sets] == [[6] * 5, [8] * 5]
    assert torch.equal(sets[1]["candidates"][2], population()["target"][5:])
    for a in sets:
        assert torch.equal(a["codes"], torch.arange(5))


@pytest.mark.parametrize(
    "invalid", ["giant", "count", "hidden", "pairs", "order", "prompt", "code"]
)
def test_missing_or_shuffled_references_fail(invalid):
    x = population()
    if invalid == "count":
        x["target"] = x["target"][:-1]
    if invalid == "giant":
        x["codes"][4] = 8
    if invalid == "hidden":
        x["actor"] = torch.tensor([1])
    if invalid == "pairs":
        x["pairs"] = x["pairs"].roll(1, 0)
    if invalid == "order":
        for k in ("target", "codes", "audio"):
            x[k] = x[k].roll(1, 0)
    if invalid == "prompt":
        x["audio"][6, 0] += 1
    if invalid == "code":
        x["codes"][-1] = 1
    with pytest.raises(ValueError):
        gpu.scenarios(x)


@pytest.mark.parametrize(
    "key",
    [
        "test",
        "unknown",
        "removed",
        "order",
        "split",
        "stop",
        "nlabels",
        "slots",
        "parameters",
        "pad",
        "marker",
        "rotate",
        "mismatch",
    ],
)
def test_mutating_spec_breaks_configuration(key, tmp_path):
    _, c, s = arrange(tmp_path)
    if key == "test":
        s["files"]["test"] = {}
    if key == "unknown":
        c["test_bank"] = {}
    if key == "removed":
        del c["decoding"]
    if key == "order":
        c["training"]["arms"].reverse()
    if key == "split":
        del s["files"]["val"]
    if key == "stop":
        s["stops"] = [0, 0]
    if key == "nlabels":
        c["labels"].reverse()
    if key == "slots":
        c["backbone"]["embedding_dimension"] += 1
    if key == "parameters":
        c["training"]["parameters"] += 1
    if key == "pad":
        c["backbone"]["pad"] = 2
    if key == "marker":
        c["backbone"]["audio_start_pad_end"].reverse()
    if key == "rotate":
        c["rotate"] = list(range(5))
    if key == "mismatch":
        c["study"] = "wrong"
    with pytest.raises(ValueError):
        gpu.settings(c, s)


def test_tiny_learning_crosses_and_reload(tmp_path):
    model, c, s = arrange(tmp_path)
    frozen = gpu.native.audit.model_hash(model)
    out = tmp_path / "result"
    out.mkdir()
    r = gpu.experiment(model, c, s, tmp_path, out)
    assert frozen == r["frozen"] == gpu.native.audit.model_hash(model)
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert r["wiring"]["final"] < r["wiring"]["initial"] and r["wiring"]["reset"]
    assert r["dev_pairs"] == 7 and r["crosses"] == 10
    assert (
        r["arms"]["action"]["initial"] == r["wiring"]["before"] == r["arms"]["exchange"]["initial"]
    )
    assert len({v["initial"] for v in r["arms"].values()}) == 4
    for arm, info in r["arms"].items():
        assert info["parameters"] == 480 and info["epoch"] == np.argmin(info["validation"]) + 1
        assert info["replay_error"] <= 1e-5 and info["greedy_identical"]
        assert np.load(out / f"{arm}_dev.npy").shape == (2, 28)
        assert (sum(info["swaps"]) > 0) == (arm == "exchange")
    for arm in gpu.OUTPUTS:
        with np.load(out / f"{arm}.npz") as f:
            assert set(f) == {"logp", "lengths", "generated"}
            assert (
                f["logp"].shape == (5, 9)
                and f["lengths"].shape == (2, 5)
                and f["generated"].shape == (2, 5, 4)
            )
            if arm == "zero":
                assert np.all(f["logp"] == f["logp"][:1])
                assert np.all(f["generated"] == f["generated"][:, :1])


def test_do_not_update_language_parameters(tmp_path):
    model, c, s = arrange(tmp_path)
    model.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        gpu.experiment(model, c, s, tmp_path, tmp_path)


def test_refuse_corrupt_seeds(tmp_path):
    model, c, s = arrange(tmp_path)
    with (tmp_path / "initial.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        gpu.experiment(model, c, s, tmp_path, tmp_path)
