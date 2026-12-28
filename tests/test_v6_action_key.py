from copy import deepcopy
from pathlib import Path

import pytest

from scripts import v6_action_key as key
from scripts import v6_action_mask as mask


def panel():
    mapping = {f"{i:024x}": name for i, name in enumerate(mask.NAMES)}
    outputs = {
        k: {str(i): {"text": "Blue", "length": 3, "truncated": i == 1} for i in range(mask.COUNT)}
        for k in mapping
    }
    refs = {
        str(i): {
            "pair": str(i // 2),
            "family": "correction",
            "action": "answer",
            "value": "blue",
            "values": ["blue"],
            "accepted": ["Blue"],
            "reply": "Blue",
            "stale_values": [],
        }
        for i in range(mask.COUNT)
    }
    arms = {
        name: {"correct": mask.COUNT - 1, "both": 0, "same_reply": mask.COUNT // 2}
        for name in mapping.values()
    }
    return mapping, outputs, refs, arms


def test_masked_key_contains_only_reconciled_decisions():
    args = panel()
    snapshot = deepcopy(args)
    doc = key.assemble(*args)
    assert args == snapshot
    assert set(doc) == {"schema", "study", "export", "mapping", "strict", "comparisons"}
    assert doc["schema"] == "policy_action_mask_key_v1"
    assert len(doc["strict"]) == 10
    for label, row in doc["strict"].items():
        assert row["0"] is True and row["1"] is False
        assert len(row) == 96
        assert all(type(x) is bool for x in row.values())
        info = doc["mapping"][label]
        assert info["adapter"] + "." + info["history"] == args[0][label]
    contrasts = {(args[0][a], args[0][b]) for a, b in doc["comparisons"]}
    assert len(contrasts) == len(doc["comparisons"]) == 9
    assert ("token.full", "ce.full") in contrasts and ("ce.full", "ce.last") in contrasts
    assert sum(a == "token.full" and b.endswith(".full") for a, b in contrasts) == 4


@pytest.mark.parametrize(
    "defect",
    [
        "code",
        "adapter",
        "missing",
        "case",
        "paired",
        "total",
        "failed",
        "text",
        "different",
        "family",
    ],
)
def test_masked_key_does_not_accept_changed_study(defect):
    mapping, outputs, refs, arms = panel()
    label = next(iter(mapping))
    expected = arms[mapping[label]]
    if defect == "code":
        mapping["a"] = mapping.pop(label)
        outputs["a"] = outputs.pop(label)
    if defect == "adapter":
        mapping[label] = "made.up"
    if defect == "missing":
        outputs.pop(label)
    if defect == "case":
        outputs[label].pop("1")
    if defect == "paired":
        refs["2"]["pair"] = "0"
    if defect == "total":
        expected["both"] = 1
    if defect == "failed":
        expected["correct"] = mask.COUNT
    if defect == "text":
        outputs[label]["3"]["text"] = "   blue   "
    if defect == "different":
        expected["same_reply"] -= 1
    if defect == "family":
        refs["1"]["family"] = "ownership"
    if defect == "text":
        assert key.assemble(mapping, outputs, refs, arms)["strict"][label]["3"]
    else:
        with pytest.raises(ValueError):
            key.assemble(mapping, outputs, refs, arms)


def test_publication_waits_for_three_distinct_locks(tmp_path, monkeypatch):
    seen = []
    path = tmp_path / "private" / "semantic_key.json"
    path.parent.mkdir()
    path.write_bytes(b"{}")
    monkeypatch.setattr(key, "prepare", lambda: path)
    target = tmp_path / path.name

    def committed(p):
        seen.append(Path(p).name)
        if len(seen) == 3:
            raise ValueError("uncommitted")
        return str(len(seen)) * 64

    monkeypatch.setattr(key.ps, "committed", committed)
    with pytest.raises(ValueError, match="uncommitted"):
        key.publish(mask.digest(path))
    assert seen == ["content.json", "fulfillment.json", "inventory.json"]
    assert not target.exists()
    assert key.publish(mask.digest(path)) == mask.digest(path)
    assert target.read_bytes() == path.read_bytes()
    target.write_bytes(b"changed")
    with pytest.raises(ValueError):
        key.publish(mask.digest(path))
    assert target.read_bytes() == b"changed"
    with pytest.raises(ValueError):
        key.publish("0" * 64)
