import numpy as np
import pytest

from scripts import v6_rav_ratings_predict as predict


def test_prediction_lock_accepts_every_condition_exactly_once():
    x = np.zeros((3, 8))
    arrays = {
        f"{model}.{task}": x for model in predict.keys(["tiny"]) for task in ("actor", "live")
    }
    predict.validate(arrays, ["tiny"], 3)
    with pytest.raises(ValueError):
        predict.validate(arrays, ["tiny"], 2)
    with pytest.raises(ValueError):
        predict.validate(arrays | {"untested": x}, ["tiny"], 3)
    damaged = x.copy()
    damaged[2, 3] = np.nan
    with pytest.raises(ValueError):
        predict.validate(arrays | {"tiny.fixed.live": damaged}, ["tiny"], 3)
    with pytest.raises(ValueError):
        predict.validate(arrays | {"tiny.fixed.actor": x + 1}, ["tiny"], 3)
    arrays.pop("tiny.fixed.live")
    with pytest.raises(ValueError):
        predict.validate(arrays, ["tiny"], 3)


def test_fixed_head_verifies_parameters_exactly_even_below_logit_tolerance():
    source = (np.ones((8, 1536), dtype="f"), np.zeros(8, dtype="f"))
    copy = tuple(x.copy() for x in source)
    predict.check_actor(source, copy)
    for index in (0, 1):
        broken = tuple(x.copy() for x in source)
        item = broken[index]
        item.flat[0] = np.nextafter(item.flat[0], np.float32(2))
        with pytest.raises(ValueError, match="actor head"):
            predict.check_actor(source, broken)


def test_legacy_receipt_is_bound_to_initial_panel(tmp_path):
    path = predict.fit.path("initial", "predictions")
    import json

    stamp = json.loads(path.read_bytes())["source"]
    assert predict.program_matches(path, stamp)
    assert not predict.program_matches(path, "0" * 64)
    changed = tmp_path / path.name
    changed.write_bytes(path.read_bytes() + b" ")
    assert not predict.program_matches(changed, stamp)
