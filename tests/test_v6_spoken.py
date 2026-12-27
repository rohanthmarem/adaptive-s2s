import copy
from collections import Counter

import pytest

from scripts import v6_spoken_panel as panel


def test_panel_has_absent_prior_or_ambiguous_items_and_keeps_region_pairs():
    rows = [
        {"prompt": f"Who invented thing {i}?", "reference": "A person"}
        for i in range(14)
    ]
    index = {
        r["prompt"]: ("dev" if i == 0 else "test", str(i)) for i, r in enumerate(rows)
    }
    speakers = {
        (split, k, r): [(r, k)]
        for split, k in index.values()
        for r in panel.source.REGIONS
    }
    anon = {s[0]: str(i) for i, s in enumerate(speakers.values())}
    speakers["test", "3", "kenya"] = []
    inputs = index, speakers, set(), anon
    rules = {"quota": {"who": 10}, "salt": "fixed"}
    data = panel.select(rows, inputs, {"1", "2"}, rules)
    assert {item["row"] for item in data} == set(range(4, 14))
    assert len({s for row in data for s in row["speakers"].values()}) == 30
    assert all(set(row["speakers"]) == set(panel.source.REGIONS) for row in data)
    more = copy.deepcopy(rules)
    more["quota"]["who"] += 1
    with pytest.raises(ValueError):
        panel.select(rows, inputs, {"1", "2"}, more)


def test_order_is_balanced_by_position_and_region_and_reproducible():
    questions = [{"row": i} for i in range(25)]
    runs = panel.order(questions)
    assert runs == panel.order(questions)
    arms = tuple(panel.PLAN["arms"])
    assert len({row["key"] for row in runs}) == len(runs) == 75
    assert all(set(row["arms"]) == set(arms) for row in runs)
    for r in panel.source.REGIONS:
        for i in range(len(arms)):
            assert Counter(
                row["arms"][i] for row in runs if row["key"].endswith("/" + r)
            ) == dict.fromkeys(arms, 5)
    with pytest.raises(ValueError):
        panel.order(questions[:-1])


def test_immutable_json_requires_identical_repeat(tmp_path):
    path = tmp_path / "test.json"
    panel.freeze(path, {"n": 3})
    panel.freeze(path, {"n": 3})
    with pytest.raises(ValueError):
        panel.freeze(path, {"n": 5})
    assert panel.source.read(path) == {"n": 3}
