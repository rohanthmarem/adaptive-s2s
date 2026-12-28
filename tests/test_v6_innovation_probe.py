import numpy as np
import pytest

from scripts import v6_innovation_probe as probe


def fixture():
    rng = np.random.default_rng(625)
    rows = np.asarray(
        [(s, j, k) for s in range(4) for j in range(2 + s) for k in range(3)], dtype=np.int32
    )
    x = rng.standard_normal((len(rows), 9))
    x[:, 7] = 1.0
    x[-1, 0] = 1e6
    return x, rows


def test_ridge_matches_dimension_scaled_dual_with_training_only_statistics():
    x, rows = fixture()
    logits = probe.crossfit(x, rows, 4, 3)
    assert logits.shape == (len(rows), 3) and logits.dtype == np.float64
    for s in range(4):
        held = rows[:, 0] == s
        z = np.clip((x - x[~held].mean(0)) / np.maximum(x[~held].std(0), 1e-5), -6, 6)
        z -= z[~held].mean(0)
        design = z[~held]
        y = np.eye(3)[rows[~held, 2]]
        a = np.linalg.solve(
            design @ design.T + 0.015 * x.shape[1] * np.eye(len(design)), y - y.mean(0)
        )
        ref = z[held] @ design.T @ a + y.mean(0)
        np.testing.assert_allclose(logits[held], ref, atol=1e-12)
    changed = rows.copy()
    changed[held, 2] = (changed[held, 2] + 1) % 3
    contaminated = x.copy()
    contaminated[-1, :] = np.arange(9)
    trial = probe.crossfit(contaminated, changed, 4, 3)
    np.testing.assert_array_equal(logits[held][:-1], trial[held][:-1])


def test_constant_input_returns_training_frequencies_without_shrinkage():
    x, rows = fixture()
    rows[0, 2] = 1
    logits = probe.crossfit(x * 0, rows, 4, 3)
    for s in range(4):
        target = rows[rows[:, 0] != s, 2]
        predicted = np.bincount(target, minlength=3) / len(target)
        np.testing.assert_allclose(
            logits[rows[:, 0] == s], np.tile(predicted, (int((rows[:, 0] == s).sum()), 1))
        )


@pytest.mark.parametrize(
    "fault", ["dtype", "coverage", "bad_target", "unknown_actor", "row_missing", "nan", "nothing"]
)
def test_inconsistent_cohort(fault):
    x, rows = fixture()
    if fault == "dtype":
        rows = rows.astype(float)
    elif fault == "coverage":
        rows[rows[:, 0] == 0, 2] = 1
    elif fault == "bad_target":
        rows[1, 2] = 3
    elif fault == "unknown_actor":
        rows[-1, 0] = 5
    elif fault == "row_missing":
        rows = rows[:-1]
    elif fault == "nan":
        x[0, 0] = np.inf
    elif fault == "nothing":
        x = x[:, :0]
    with pytest.raises(ValueError):
        probe.crossfit(x, rows, 4, 3)


def test_all_interventions_are_declared():
    bank = probe.bank
    assert (
        set(bank.ARMS)
        == set(bank.WIDTH)
        == set(bank.SPEC["controls"] + bank.SPEC["interventions"] + list(probe.job.ARMS))
    )
    assert len(set(bank.ARMS)) == len(bank.ARMS) == 13
    for a in bank.ARMS:
        assert set(bank.parents(a)) <= set(bank.ARMS[: bank.ARMS.index(a)])
    with pytest.raises(ValueError):
        bank.path("late_arm")


def test_finite_shape_and_fold_join():
    x, rows = fixture()
    values = {"logits": probe.crossfit(x, rows, 4, 3), "speakers": rows[:, 0]}
    probe.check(values, rows, 3)
    for bad in (
        values | {"logits": values["logits"].astype("f4")},
        values | {"speakers": rows[::-1, 0]},
        values | {"logits": values["logits"][:-1]},
        values | {"logits": np.full((len(rows), 3), np.nan)},
        values | {"codes": rows},
    ):
        with pytest.raises(ValueError):
            probe.check(bad, rows, 3)


def cohort():
    return np.array(
        [
            (a, i, y)
            for a, counts in enumerate(probe.panel.registered()["counts"])
            for y, n in enumerate(counts)
            for i in range(n)
        ],
        dtype=np.int32,
    )


def test_retained_all_actors_and_full_output_classes():
    rows = cohort()
    estimated = probe.crossfit(np.zeros((len(rows), 3)), rows)
    assert estimated.shape == (4481, 6)
    absent = rows[:, 0] == 4
    assert not np.any(rows[absent, 2] == 5)
    prior = np.bincount(rows[~absent, 2], minlength=6) / np.sum(~absent)
    np.testing.assert_allclose(estimated[absent], np.tile(prior, (450, 1)))
    assert np.all(estimated[absent, 5] > 0)
    matrix = probe.panel.coverage(rows, 9, 6)
    np.testing.assert_array_equal(matrix, probe.panel.registered()["counts"])
    assert np.flatnonzero(matrix == 0).tolist() == [29]


def test_no_other_missing_or_redistributed_cell(monkeypatch):
    rows = cohort()
    a, b = (
        np.where((rows[:, 0] == 0) & (rows[:, 2] == 0))[0][0],
        np.where((rows[:, 0] == 7) & (rows[:, 2] == 4))[0][0],
    )
    rows[[a, b], 2] = rows[[b, a], 2]
    monkeypatch.setattr(probe, "fit", lambda *args: pytest.fail("Fit with changed release counts"))
    with pytest.raises(ValueError, match="coverage"):
        probe.crossfit(np.ones((len(rows), 1)), rows)


def test_training_class_missing_even_if_exact_matrix(monkeypatch):
    rows = cohort()
    keep = (rows[:, 0] == 0) | (rows[:, 2] != 1)
    rules = probe.panel.registered()
    for row in rules["counts"][1:]:
        row[1] = 0
    monkeypatch.setattr(probe.panel, "registered", lambda: rules)
    with pytest.raises(ValueError, match="training"):
        probe.crossfit(np.zeros((sum(keep), 2)), rows[keep])
