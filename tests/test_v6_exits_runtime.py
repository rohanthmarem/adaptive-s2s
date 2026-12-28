from collections import Counter
from itertools import pairwise, permutations

import numpy as np
import pytest

from scripts import v6_exits_runtime as study


def test_balanced_six_way_rotations_cover_every_file_once():
    schedule = list(study.blocks(1776))
    assert len(schedule) == 222
    assert sorted(i for ix, _ in schedule for i in ix) == list(range(1776))
    for start in range(0, 222, 6):
        cycle = schedule[start : start + 6]
        assert all(len(ix) == 8 for ix, _ in cycle)
        positions = list(zip(*(order for _, order in cycle), strict=True))
        assert len(positions) == 6
        assert all(set(p) == set(study.ARMS) for p in positions)
        adjacent = Counter((a, b) for _, order in cycle for a, b in pairwise(order))
        assert adjacent == Counter(permutations(study.ARMS, 2))
    assert schedule == list(study.blocks(1776))


@pytest.mark.parametrize("size", [0, 8, 48, 1775, 1777, 3552])
def test_no_short_or_expanded_protocol(size):
    with pytest.raises(ValueError):
        list(study.blocks(size))


def test_clock_checks_before_output():
    rows = [
        {"id": str(i), "n_ticks": 33, "corpus": "cremad" if i < 1476 else "ravdess"}
        for i in range(1776)
    ]
    rows[-1]["n_ticks"] += 59874 - 33 * 1776
    assert sum(study.lengths(rows)) == 59874
    with pytest.raises(ValueError):
        study.lengths(rows[:-1] + [rows[0]])
    with pytest.raises(ValueError):
        study.lengths(rows[:-1] + [rows[-1] | {"n_ticks": 1}])
    with pytest.raises(ValueError):
        study.lengths(rows[:-1] + [rows[-1] | {"corpus": "cremad"}])
    with pytest.raises(ValueError):
        study.lengths(rows[:1] + [rows[1] | {"id": rows[0]["id"]}] + rows[2:])


def test_join_retains_original_order_and_rejects_mixed_views():
    rows = [
        {"id": str(i), "corpus": domain}
        for i, domain in enumerate(("ravdess", "cremad", "ravdess", "cremad"))
    ]
    logits = np.arange(32).reshape(4, 8)
    by_domain = {"cremad": logits[[1, 3]], "ravdess": logits[[0, 2]]}
    groups = {"cremad": ["1", "3"], "ravdess": ["0", "2"]}
    np.testing.assert_array_equal(study.rejoin(rows, groups, by_domain), logits)
    with pytest.raises(ValueError):
        study.rejoin(rows, groups | {"cremad": ["3", "1"]}, by_domain)
    with pytest.raises(ValueError):
        study.rejoin(rows, groups, by_domain | {"cremad": logits[:1]})
    with pytest.raises(ValueError):
        study.rejoin(rows, groups, by_domain | {"ravdess": np.full((2, 8), np.nan)})


def test_names_are_exactly_the_trained_seeds():
    assert study.location("mixed.matched") == ("mixed.matched.32677", None)
    assert study.location("continued.shared.12") == ("continued.shared.32677", 12)
    assert study.location("wide.shared.8") == ("wide.shared.32677", 8)
    for unregistered in ["wide.final.8", "wide.shared.12.51701", "wide.4", "wide.shared.7"]:
        with pytest.raises(ValueError):
            study.location(unregistered)


@pytest.mark.parametrize(
    "x,y,a,b,m,passed",
    [
        (0.40, 12, 0.019, 0.00, 0.00, True),
        (0.66, 12, 0.019, 0.00, 0.00, False),
        (0.40, 81, 0.019, 0.00, 0.00, False),
        (0.40, 12, 0.031, 0.00, 0.00, False),
        (0.40, 12, 0.019, -0.021, 0.05, False),
        (0.40, 12, 0.019, 0.05, -0.021, False),
        (0.65, 80, 0.03, -0.02, -0.02, True),
    ],
)
def test_joint_gate(x, y, a, b, m, passed):
    observed = {
        "source_risk": {"ci": [-0.09, a]},
        "cremad": {"majority_accuracy": {"value": b}},
        "ravdess": {"majority_accuracy": {"value": m}},
    }
    checks = study.gates({"interval": [0.25, x]}, {"tick_ms": {"max": y}}, observed)
    assert len(checks) == 5 and all(checks.values()) is passed


def test_restore_measured_clock_and_reject_changes(tmp_path, monkeypatch):
    import json

    from scripts import v6_rav_ratings_data as source

    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(study, "stamp", lambda: {"demo": "abc"})
    monkeypatch.setattr(source, "committed", lambda path: receipt)
    folder = tmp_path / "playback"
    folder.mkdir()
    counts = [1, 2, 3, 4] * 444
    schedule = list(study.blocks(len(counts)))
    costs = [sum(counts[i] for i in indices) + 2 * len(indices) for indices, _ in schedule]
    info = {"dependencies": study.stamp(), "order": study.schedule_id(schedule)}
    (folder / "begin.json").write_text(json.dumps(info))
    receipt = info | {"files": {}}
    data = {
        "costs": costs,
        "wall": np.array(costs) + 1,
        "times": np.ones(sum(counts)),
        "ends": np.full(len(counts), 2.0),
        "actor": np.zeros((len(counts), 8)),
        "live": np.zeros((len(counts), 8)),
    }
    for name in study.ARMS:
        path = folder / (name + ".npz")
        np.savez(path, **data)
        receipt["files"][name] = study.digest(path)
    replay = study.load_playback(counts)
    assert set(replay) == set(study.ARMS)
    assert replay[study.ARMS[1]].summary()["ticks"] == sum(counts)
    name = study.ARMS[0]
    path = folder / (name + ".npz")
    data["costs"][0] += 0.3
    np.savez(path, **data)
    with pytest.raises(ValueError, match="Changed timing"):
        study.load_playback(counts)
    receipt["files"][name] = study.digest(path)
    with pytest.raises(ValueError, match="Inconsistent"):
        study.load_playback(counts)
