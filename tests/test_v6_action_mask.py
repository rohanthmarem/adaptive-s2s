import json
from copy import deepcopy

import pytest

from scripts import v6_action_mask as blind


def simulated():
    cases = [f"row_{k:03d}" for k in range(96)]
    return (
        "a" * 64,
        cases,
        {
            name: {k: {"text": f"some reply {idx}", "length": 2, "truncated": False} for k in cases}
            for idx, name in enumerate(blind.NAMES)
        },
    )


def test_balanced_anonymous_releases(tmp_path):
    study, keys, models = simulated()
    payload, path = blind.release(study, keys, models, tmp_path)
    assert payload["study"] == study and len(payload["output"]) == 10
    assert sorted(payload) == ["output", "study"]
    assert path == tmp_path / "semantic.json"
    assert json.loads(path.read_bytes()) == payload
    assert blind.release(study, keys, models, tmp_path) == (payload, path)
    mapping = blind.allocation(study, tmp_path)
    assert set(mapping) == set(payload["output"])
    assert set(mapping.values()) == set(blind.NAMES)
    assert not set(mapping) & set(blind.NAMES)
    for key, name in mapping.items():
        assert len(payload["output"][key]) == 96
        assert payload["output"][key] == models[name]
    assert not any(k.encode() in path.read_bytes() for k in blind.NAMES)
    assert oct((tmp_path / "private" / "allocation.json").stat().st_mode & 0o777) == "0o600"
    with pytest.raises(ValueError):
        blind.release("b" * 64, keys, models, tmp_path)
    change = deepcopy(models)
    change[blind.NAMES[0]][keys[0]]["text"] = "changed"
    with pytest.raises(ValueError):
        blind.release(study, keys, change, tmp_path)


@pytest.mark.parametrize(
    "mutation",
    [
        "absent",
        "extra",
        "missing",
        "repeated",
        "identity",
        "truncated",
        "length",
        "text",
        "bool",
        "float",
        "empty",
    ],
)
def test_failed_export_leaves_no_evaluation(tmp_path, mutation):
    study, keys, models = simulated()
    last = models[blind.NAMES[-1]]
    row = last[keys[-1]]
    if mutation == "absent":
        models.pop(blind.NAMES[-1])
    elif mutation == "extra":
        models["remote"] = {}
    elif mutation == "missing":
        last.pop(keys[-1])
    elif mutation == "repeated":
        keys[-1] = keys[0]
    elif mutation == "identity":
        row["arm"] = "ce"
    elif mutation == "truncated":
        row["truncated"] = 1
    elif mutation == "length":
        row["length"] = 41
    elif mutation == "text":
        row["text"] = None
    elif mutation == "bool":
        row["length"] = True
    elif mutation == "float":
        row["length"] = 2.0
    else:
        study = ""
    with pytest.raises(ValueError):
        blind.release(study, keys, models, tmp_path)
    assert not (tmp_path / "semantic.json").exists()


def test_key_loss_does_not_reassign(tmp_path):
    args = simulated()
    blind.release(*args, tmp_path)
    key = tmp_path / "private" / "allocation.json"
    key.unlink()
    with pytest.raises(ValueError):
        blind.release(*args, tmp_path)
    assert not key.exists()


def test_changed_allocations_refused(tmp_path):
    args = simulated()
    blind.release(*args, tmp_path)
    key = tmp_path / "private" / "allocation.json"
    state = json.loads(key.read_bytes())
    ids = list(state["map"])
    state["map"][ids[0]] = state["map"][ids[-1]]
    key.write_text(json.dumps(state))
    with pytest.raises(ValueError):
        blind.release(*args, tmp_path)
