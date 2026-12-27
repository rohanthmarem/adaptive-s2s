import numpy as np
import pytest
import torch

from scripts import v6_continuous_train as fit
from scripts import v6_detroit_train as train


def test_amplification_and_dev_selection_checks():
    record = {
        "scores": [0.1, 0.7, 0.7, 0.6, 0.31, 0.2],
        "by_team": {str(i): [0.6, 0.8] for i in range(5)},
        "selected_epoch": 2,
        "thresholds": [0.5, 0.5],
    }
    train.check_fit(record)
    for fields in [
        {"scores": record["scores"][:4]},
        {"by_team": {}},
        {"selected_epoch": 3},
        {"thresholds": [0.5, -1]},
    ]:
        with pytest.raises(ValueError):
            train.check_fit(record | fields)


def test_new_head_reloads_exactly_and_fails_closed_on_drift(tmp_path):
    net = fit.CueHead(14, "temporal", fit.TRAIN["channels"]).eval()
    with torch.no_grad():
        net.scale.fill_(1)
    before = fit.probabilities(net, np.ones((20, 14), np.float16))
    meta = {"arm": "joint", "encoder": "example", "protocol": "hash"}
    record = train.save_head(tmp_path, net, meta)
    after = fit.probabilities(
        train.reload(tmp_path, record), np.ones((20, 14), np.float16)
    )
    np.testing.assert_array_equal(before, after)
    for changes in [{"encoder": "other"}, {"sha": "other"}]:
        with pytest.raises(ValueError):
            train.reload(tmp_path, record | changes)


def test_labels_match_every_tick_and_omit_other_values():
    frames = np.zeros((5, 4), np.float16)
    y = np.array([[1, 0], [-1, 1], [0, 0], [1, 1], [0, 1]])
    row = {"ticks": 5, "team": "test", "meeting": "one"}
    np.testing.assert_array_equal(train.track(row, frames, y).target, y)
    for bad in [y[:-1], y.flatten(), y + 1]:
        with pytest.raises(ValueError):
            train.track(row, frames, bad)
