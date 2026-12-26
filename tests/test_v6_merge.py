from pathlib import Path

import pytest
import torch


@pytest.fixture
def merge(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_merge import interpolate
    return interpolate


def sample(index):
    return {"config": {"width": 2, "layers": 1}, "init_sha": "original", "seed": index,
            "model": f"trial_{index}", "data_sha": "train", "epoch": 3,
            "weights": {key: torch.full((2,), float(index)).half()
                        for key in ("layers.0.norm.bias", "pool.score.0.weight", "head.1.bias", "listener.1.weight")}}


def test_mix_only_aligned_encoder_weights_and_retain_readout(merge):
    original, trained = sample(0), sample(4)
    mix = merge(original, "original", [trained], 0.25)
    assert mix["layers.0.norm.bias"].tolist() == [1.0, 1.0]
    for key in ("pool.score.0.weight", "head.1.bias", "listener.1.weight"):
        assert mix[key].tolist() == [4.0, 4.0]
    assert trained["weights"]["layers.0.norm.bias"].tolist() == [4.0, 4.0]
    assert original["weights"]["head.1.bias"].tolist() == [0.0, 0.0]


def test_equal_seed_average_uses_precise_intermediate(merge):
    original = sample(0)
    result = merge(original, "original", [sample(2), sample(4)], 0.5)
    assert result["head.1.bias"].tolist() == [3.0, 3.0]
    assert result["layers.0.norm.bias"].tolist() == [1.5, 1.5]
    assert result["head.1.bias"].dtype == torch.float16


@pytest.mark.parametrize("field,value", [
    ("init_sha", "wrong"), ("data_sha", "unexpected"), ("seed", 1), ("config", {}),
    ("rank_fusion", {}), ("calibration", {}), ("weights", {"wrong": torch.zeros(2)}),
])
def test_rejects_incompatible_or_already_packaged_models(merge, field, value):
    with pytest.raises(ValueError):
        merge(sample(0), "original", [sample(1), sample(3) | {field: value}], 0.5)
