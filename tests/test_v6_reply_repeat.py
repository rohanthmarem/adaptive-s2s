import copy
import json
from pathlib import Path

import pytest
from test_v6_reply_replay import small_case

from scripts import v6_reply_repeat_gpu as repeat

PLAN = json.loads(Path("experiments/encoder_v6/reply_repeat_plan.json").read_bytes())


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    lm, data, cfg, options = small_case()
    dev = {**data, "pairs": data["pairs"][:3]}
    data = {**data, "pairs": data["pairs"][:3]}
    p = PLAN | {"train_pairs": 3, "val_pairs": 3, "batch_pairs": 2, "micro_pairs": 1}
    result = []
    before = repeat.audit.model_hash(lm)
    for i in range(2):
        folder = tmp_path_factory.mktemp("check")
        report = repeat.trial(lm, data, dev, cfg, options, folder)
        assert not list(folder.iterdir())
        assert repeat.audit.model_hash(lm) == before
        result.append(report)
    return p, result


def test_repeat_compares_all_epochs_drop_last_false_and_selected_state(sample):
    plan, records = sample
    summary = repeat.compare(records, plan)
    assert summary["exact"] and summary["first_mismatch"] is None
    assert records[0] == records[1]
    assert records[0]["updates"] == 8
    assert len(set(records[0]["scores"])) == 4
    assert records[0]["epoch"] == 1 + records[0]["validation"].index(min(records[0]["validation"]))
    assert records[0]["shape"] == [4, 12]
    assert records[0]["replay_error"] == 0.0


@pytest.mark.parametrize("field", ["training", "validation", "scores", "weights"])
def test_can_detect_mismatch_even_when_best_epoch_stays_unchanged(sample, field):
    plan, records = sample
    copies = copy.deepcopy(records)
    if field == "weights":
        copies[1][field] = "a" * 64
    else:
        index = (records[0]["epoch"]) % 4
        copies[1][field][index] = "9" * 64 if field == "scores" else copies[1][field][index] + 0.01
    summary = repeat.compare(copies, plan)
    assert not summary["exact"]
    assert summary["first_mismatch"] == (None if field == "weights" else index + 1)
    assert summary["matched"][field] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("updates", 7),
        ("replay_error", 0.008),
        ("shape", [4, 9]),
        ("epoch", 0),
        ("scores", ["abc"] * 4),
        ("training", [float("nan")] * 4),
        ("validation", [1.0]),
        ("weights", "F" * 64),
    ],
)
def test_rejects_invalid_replica(sample, field, value):
    plan, records = sample
    trial = copy.deepcopy(records)
    trial[0][field] = value
    with pytest.raises(ValueError):
        repeat.compare(trial, plan)


def test_strict_input_and_replica_count(sample):
    plan, records = sample
    with pytest.raises(ValueError):
        repeat.compare(records[:1], plan)
    with pytest.raises(ValueError):
        repeat.compare(records, plan | {"partitions": ["train", "test"]})
    with pytest.raises(ValueError):
        repeat.compare(records, plan | {"arm": "shuffled"})
    lm, data, cfg, options = small_case()
    with pytest.raises(ValueError):
        repeat.trial(lm, data, data, cfg, options, Path("."), arm="timing")
