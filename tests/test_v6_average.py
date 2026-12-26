import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def members():
    a = dict(model="a_17", init_sha="parent", config={"width": 2}, epoch=11, data_sha="train", seed=17,
             weights={"x": torch.tensor([0.1, -0.2]).half(), "scale": torch.ones(1), "center": torch.zeros(1)})
    b = copy.deepcopy(a)
    b.update(model="b_17", epoch=4, conversation={"unrelated": torch.ones(1)}, data_sha="train_with_gain")
    b["weights"]["x"] *= 3
    return [a, b]


def test_uniform_average_combines_only_shared_deployable_parameters():
    from v6_average import average

    a, b = members()
    a["calibration"] = {"bias": [0.1]}
    result = average("joint", [a, b])
    assert result["seed"] == 17 and result["model"] == "joint_17"
    assert result["weights"]["x"].dtype == torch.float16
    assert "calibration" not in result and "conversation" not in result
    assert result["parents"] == ["a_17", "b_17"]
    torch.testing.assert_close(result["weights"]["x"], torch.tensor([0.2, -0.4]).half())
    torch.testing.assert_close(a["weights"]["x"], torch.tensor([0.1, -0.2]).half())


@pytest.mark.parametrize("changes", [
    {"init_sha": "different"}, {"init_sha": None}, {"seed": 43}, {"model": "a_17"},
    {"config": {"width": 4}}, {"podcast": {"aux": True}}, {"rank_fusion": {}},
])
def test_average_rejects_incompatible_checkpoints(changes):
    from v6_average import average

    a, b = members()
    b.update(changes)
    with pytest.raises(ValueError):
        average("joint", [a, b])


def test_average_rejects_incompatible_feature_scales():
    from v6_average import average

    a, b = members()
    b["weights"]["scale"] *= 2
    with pytest.raises(ValueError, match="normalization"):
        average("joint", [a, b])
