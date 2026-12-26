import hashlib
import json

import pytest

from scripts.run_v6_nv import data_sources


def test_launcher_sends_only_fingerprinted_train_and_dev_shards(tmp_path):
    specs = {}
    for phase in ("train", "dev", "hold"):
        directory = tmp_path / phase
        directory.mkdir()
        part = directory / f"{phase}_000.npz"
        part.write_bytes(b"test")
        item = {"clips": 3, "ticks": 44, "name": part.name, "sha": hashlib.sha256(part.read_bytes()).hexdigest()}
        data = {"inputs": {"index": "id"}, "phase": phase, "shards": [item]}
        index = directory / "index.json"
        index.write_text(json.dumps(data))
        specs[phase] = {"sha": hashlib.sha256(index.read_bytes()).hexdigest(), "clips": 3, "ticks": 44, "shards": 1}
    with pytest.raises(ValueError, match="phase"):
        data_sources(tmp_path, specs, "id")
    del specs["hold"]
    inputs, files = data_sources(tmp_path, specs, "id")
    assert set(inputs) == {"train", "dev"}
    assert set(files) == {"dev_000.npz", "train_000.npz"}
    (tmp_path / "dev/dev_000.npz").write_bytes(b"other")
    with pytest.raises(ValueError, match="shard"):
        data_sources(tmp_path, specs, "id")


def test_references_train_on_the_same_ticks_and_keep_the_original_match():
    from scripts.run_v6_nv import SPEC

    assert SPEC["evaluation"]["primary"] == ["expand18", "partial12"]
    assert set(SPEC["arms"]) == set(SPEC["evaluation"]["primary"] + SPEC["evaluation"]["references"])
    assert SPEC["arms"]["v5"]["train_last"] == 0
    assert SPEC["arms"]["acoustic_frames"]["train_last"] == 0
    assert SPEC["initial"]["acoustic_frames"] is None
    assert len(SPEC["initial"]["v5"]) == 64
