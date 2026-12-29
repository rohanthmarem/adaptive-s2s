import numpy as np
import pytest

from scripts import v6_persian_probe as probe
from scripts.v6_persian import AXES, Entry


def corpus(n=87):
    return [
        Entry(
            f"{i}_{j}",
            str(i),
            AXES[j % 6],
            "train" if i < 66 else "validation" if i < 74 else "test",
        )
        for i in range(n)
        for j in range(2 + i % 9)
    ]


@pytest.mark.parametrize("mode", ["speaker", "clip"])
def test_disjoint_held_roster_and_next_validation_slices(mode):
    rows = corpus()
    folds = probe.folds(rows, mode)
    assert len(folds) == 10
    rng = np.random.default_rng(20261229)
    split = np.array_split(
        rng.permutation(len(rows) if mode == "clip" else sorted({r.speaker for r in rows})), 10
    )
    speakers = np.array([r.speaker for r in rows])
    for k, (train, valid, test) in enumerate(folds):
        np.testing.assert_array_equal(
            np.sort(np.concatenate([train, valid, test])), np.arange(len(rows))
        )
        np.testing.assert_array_equal(valid, folds[(k + 1) % 10][2])
        if mode == "speaker":
            assert set(speakers[test]) == set(split[k])
            assert not set(speakers[train]) & set(speakers[np.r_[valid, test]])
        else:
            np.testing.assert_array_equal(test, np.sort(split[k]))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([s[2] for s in folds])), np.arange(len(rows))
    )


def test_grouped_fold_membership_is_independent_of_label_and_input_order():
    rows = corpus()
    reversed_rows = [r._replace(label=AXES[2]) for r in reversed(rows)]
    for a, b in zip(
        probe.folds(rows, "speaker"), probe.folds(reversed_rows, "speaker"), strict=True
    ):
        for x, y in zip(a, b, strict=True):
            assert {rows[i].id for i in x} == {reversed_rows[j].id for j in y}


def test_public_split_respects_every_assignment():
    rows = corpus()
    (fold,) = probe.folds(rows, "provided")
    for ids, name, n in zip(fold, ("train", "validation", "test"), (66, 8, 13), strict=True):
        assert {rows[i].split for i in ids} == {name}
        assert len({rows[i].speaker for i in ids}) == n


@pytest.mark.parametrize(
    "problem", ["overlap", "duplicate", "unknown", "role", "count", "empty", "small"]
)
def test_groups_are_not_silently_repaired(problem):
    rows = corpus()
    if problem == "overlap":
        rows[0] = rows[0]._replace(split="test")
    if problem == "duplicate":
        rows[-1] = rows[-1]._replace(id=rows[0].id)
    if problem == "role":
        rows[0] = rows[0]._replace(split="transfer")
    if problem == "count":
        rows = [r for r in rows if r.speaker != "86"]
    if problem == "empty":
        rows = []
    if problem == "small":
        rows = corpus(8)
    with pytest.raises(ValueError):
        probe.folds(rows, {"unknown": "development", "small": "speaker"}.get(problem, "provided"))


def features():
    rng = np.random.default_rng(222)
    return {k: rng.normal(size=(59, d)).astype(np.float32) for k, d in (("a", 5), ("b", 13))}


def test_projected_training_and_test_match_direct_concat_svd():
    sources = features()
    train = np.r_[0:22, 31:45]
    scores = probe.project(sources, ["a", "b"], train, 7)
    assert scores.dtype == np.float32
    z = []
    for v in sources.values():
        x = v.astype(float)
        x = np.clip((x - x[train].mean(0)) / x[train].std(0), -6, 6)
        z.append((x - x[train].mean(0)) / np.sqrt(x.shape[1]))
    x = np.concatenate(z, axis=1)
    u, _, vt = np.linalg.svd(x[train], full_matrices=False)
    result = x @ vt[:7].T
    result *= np.sign(u[np.abs(u[:, :7]).argmax(axis=0), np.arange(7)])
    result /= np.sqrt(np.mean(result[train] ** 2))
    np.testing.assert_allclose(scores, result, rtol=2e-6, atol=2e-6)


def test_projector_cannot_see_changed_validation_and_test_features():
    views = features()
    train = np.arange(40)
    before = probe.project(views, ["a", "b"], train, 5)
    views["a"][-1] *= 100000
    views["b"][-2] = 42
    after = probe.project(views, ["a", "b"], train, 5)
    np.testing.assert_array_equal(before[:-2], after[:-2])
    assert not np.array_equal(before[-2:], after[-2:])
    np.testing.assert_allclose(after[train].mean(0), 0, atol=2e-7)
    assert np.mean(after[train] ** 2) == pytest.approx(1)


def test_repeated_channels_do_not_increase_a_views_budget():
    views = features()
    train = np.arange(35)
    reference = probe.project(views, ["a", "b"], train, 7)
    views["a"] = np.tile(views["a"], (1, 4))
    np.testing.assert_allclose(probe.project(views, ["a", "b"], train, 7), reference, atol=1e-6)


@pytest.mark.parametrize(
    "problem",
    [
        "nan",
        "nonfloat",
        "size",
        "duplicate",
        "missing",
        "empty",
        "repeated",
        "small",
        "bounds",
        "negative",
        "fraction",
        "rank",
        "constant",
    ],
)
def test_projection_refuses_rank_or_row_ambiguity(problem):
    x = features()
    train = np.arange(35)
    names = ["a", "b"]
    rank = 7
    if problem == "nan":
        x["a"][-1, 0] = np.nan
    if problem == "nonfloat":
        x["b"] = x["b"].astype(int)
    if problem == "size":
        x["b"] = x["b"][:-1]
    if problem == "duplicate":
        names = ["a", "a"]
    if problem == "missing":
        names = ["a", "c"]
    if problem == "empty":
        names = []
    if problem == "repeated":
        train[-1] = train[0]
    if problem == "small":
        train = train[:rank]
    if problem == "bounds":
        train[0] = 59
    if problem == "negative":
        train[-1] = -2
    if problem == "fraction":
        train = train.astype(float)
    if problem == "rank":
        rank = 0
    if problem == "constant":
        x["a"][:] = x["b"][:, :5] = 1
        x["b"][:] = 1
    with pytest.raises(ValueError):
        probe.project(x, names, train, rank)
