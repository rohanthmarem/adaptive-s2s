import random
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rank_conversation import AXES, aggregate, assignments, clips


def test_overlap_is_excluded():
    events = [(i * 0.6, i * 0.6 + 0.5, "word", "a", "one") for i in range(4)]
    assert len(list(clips(events))) == 1
    events.insert(2, (0.9, 1.1, "word", "b", "yes"))
    assert not list(clips(events))


def test_swapped_repeats_are_not_extra_votes():
    tasks = assignments(random.Random(42))
    manifest = dict(key="demo", tasks=tasks)
    results = []
    for task, rows in tasks.items():
        assert len(rows) == 22 and len(set(i for i, _ in rows)) == 20
        answers = ["AB"[(i % 2) ^ f] for i, f in rows]
        results.append(dict(task=task, key="demo", answers=answers))
    report = aggregate(manifest, results)
    assert Counter(r["axis"] for r in report["labels"]) == {axis: 120 for axis in AXES}
    for row in report["labels"]:
        assert row["votes"] == {"AB"[row["pair"] % 2]: 5}
        assert row["winner"] == "AB"[row["pair"] % 2]
    with pytest.raises(ValueError):
        aggregate(manifest, results + results[:1])


def test_no_winner_on_ties_or_side_bias():
    tasks = assignments(random.Random(7))
    results = [dict(key="demo", task=t, answers=["tie"] * 22) for t in tasks]
    results[0]["answers"] = ["A"] * 22
    report = aggregate(dict(key="demo", tasks=tasks), results)
    assert report["quality"][results[0]["task"]]["flagged"]
    assert all(r["winner"] is None for r in report["labels"])
