import json

import numpy as np
import pytest

from scripts import v6_width_transfer as transfer
from scripts.v6_cache import digest


def test_trial_arm_lock_prevents_label_access_before_both_predictions(tmp_path):
    arrays = {}
    for arm, value in (("continued", 0.4), ("wide", 0.7)):
        arrays[arm] = np.full((4, 3), value)
        path = tmp_path / f"{arm}.npz"
        transfer.publish(path, arrays[arm], "index", {arm: "checkpoint"})
        assert np.array_equal(
            transfer.read(path, "index", {arm: "checkpoint"}, 4), arrays[arm]
        )
        for index, key, size in [
            ("other", arm, 4),
            ("index", arm, 5),
            ("index", "other", 4),
        ]:
            with pytest.raises(ValueError):
                transfer.read(path, index, {key: "checkpoint"}, size)
        old = digest(path)
        with pytest.raises(ValueError):
            transfer.publish(path, arrays[arm] + 1, "index", {arm: "checkpoint"})
        assert digest(path) == old
    seal = tmp_path / "seal.json"
    signature = {"predictions": {k: digest(tmp_path / f"{k}.npz") for k in arrays}}
    with pytest.raises(ValueError):
        transfer.check_seal(seal, signature, False)
    transfer.check_seal(seal, signature, True)
    assert json.loads(seal.read_bytes()) == signature
    transfer.check_seal(seal, signature, False)
    with pytest.raises(ValueError):
        transfer.check_seal(seal, {"predictions": {}}, False)


@pytest.mark.parametrize("shape", [(0, 3), (5, 2), (3, 5), (1, 3)])
def test_invalid_predictions_are_never_published(tmp_path, shape):
    path = tmp_path / "wide.npz"
    array = np.ones(shape, float)
    if shape == (1, 3):
        array[0, 0] = np.nan
    with pytest.raises(ValueError):
        transfer.publish(path, array, "index", {})
    assert not path.exists()


def test_committed_scope_binds_comparators_and_rejects_any_switch(tmp_path):
    plan = transfer.protocol()
    assert plan["primary"]["difference"] == ["wide", "continued"]
    (tmp_path / "width_transfer_plan.json").write_text(json.dumps(plan))
    with pytest.raises((FileNotFoundError, ValueError)):
        transfer.protocol(tmp_path / "width_transfer_plan.json")
