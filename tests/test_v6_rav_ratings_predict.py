import numpy as np
import pytest

from scripts import v6_rav_ratings_predict as predict


def test_prediction_lock_accepts_every_condition_exactly_once():
    x = np.zeros((3, 8))
    arrays = {
        f"{model}.{task}": x
        for model in predict.keys(["tiny"])
        for task in ("actor", "live")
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
