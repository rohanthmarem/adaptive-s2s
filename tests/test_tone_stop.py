import json
from pathlib import Path

import numpy as np
import pytest

from inkling_duplex import tone_stop as stop


def teacher(q=12, width=5, length=12):
    rng = np.random.default_rng(1209)
    lengths = np.full((q, 4), length, dtype=np.int64)
    rows = int(lengths.sum())
    h = rng.standard_normal((rows, width)).astype(np.float32)
    h[length - 1 :: length, 0] += 4
    return {
        "lengths": lengths,
        "hidden": stop.normalize_hidden(h),
        "d": np.full(rows, -3, dtype=np.float32),
        "stop_logit": np.full(rows, -2, dtype=np.float32),
        "nonstop_logit": np.zeros(rows, dtype=np.float32),
        "stop_id": np.full(rows, stop.STOPS[0], dtype=np.int64),
        "nonstop_id": np.full(rows, 6, dtype=np.int64),
    }


def constant(offset=0.0, bias=2.0):
    return {"arm": "constant", "weight": [], "bias": bias, "offset": offset, "ridge": 0.0}


def evidence():
    shape = (1, 5, stop.CAP)
    generated = np.full(shape, 6, dtype=np.int64)
    nonblank = np.ones(shape, dtype=bool)
    nonblank[..., 0] = False
    nonblank[0, 2, :13] = False
    nonblank[0, 4] = False
    data = {
        "hidden": np.ones((*shape, 4), dtype=np.float16),
        "generated": generated,
        "stop_logit": np.full(shape, -1, dtype=np.float32),
        "stop_id": np.full(shape, stop.STOPS[0], dtype=np.int64),
        "nonstop_logit": np.zeros(shape, dtype=np.float32),
        "nonstop_id": generated.copy(),
    }
    data["stop_logit"][0, 1] = -2
    data["stop_logit"][0, 3] = -9
    data["stop_logit"][0, 4, 3] = 1
    generated[0, 4, 3] = stop.STOPS[0]
    for value in data.values():
        value[0, 4, 4:] = -1 if value.dtype == np.int64 else 0
    return data, nonblank


def test_registration():
    folder = Path(__file__).resolve().parents[1] / "experiments" / "encoder_v6"
    plan = json.loads((folder / "tone_stop_plan.json").read_text())
    objective = plan["objective"]
    assert not plan["trace_dependency_for_fit"]
    assert objective["ridge"] == list(stop.RIDGES)
    assert objective["arms"] == list(stop.ARMS)
    assert objective["seed"] == stop.SEED
    assert objective["bin_edges"] == list(stop.EDGES)
    assert objective["options"] == stop.OPTIONS
    assert objective["rows_per_batch"] == stop.BLOCK
    assert objective["gradient_inf_max"] == stop.GRAD_MAX
    assert objective["refit_seed_offset"] == plan["selection"]["folds"] == stop.FOLDS
    assert plan["replay"]["stops"] == list(stop.STOPS)
    assert plan["replay"]["cap"] == stop.CAP
    assert plan["replay"]["minimum_content"] == stop.MIN_CONTENT
    assert plan["replay"]["maximum_boost"] == stop.MAX_BOOST
    assert plan["selection"]["offset_grid"] == {"start": -8, "stop_inclusive": 8, "step": 0.5}
    assert np.array_equal(stop.OFFSETS, np.arange(-8, 8.5, 0.5))
    for key, value in stop.RISK.items():
        assert plan["selection"][key] == value


def test_exact_quartet_sum_unbalanced_gradient_and_unpenalized_bias():
    rng = np.random.default_rng(42)
    n = stop.BLOCK + 13
    x = rng.standard_normal((n, 4))
    d = rng.standard_normal(n)
    d[:2] = [-1100, 1100]
    final = np.zeros(n, dtype=bool)
    final[[11, 16, 22, -1]] = True
    theta = rng.standard_normal(5)
    value, grad = stop.objective(theta, x, d, final, 7.5)
    s = d + theta[0] + x @ theta[1:]
    losses = np.logaddexp(0, np.where(final, -s, s))
    assert value == pytest.approx(losses.sum() / 4 + 3.75 * (theta[1:] @ theta[1:]), rel=1e-12)
    for j in range(len(theta)):
        step = np.eye(5)[j] * 1e-5
        hi, lo = (stop.objective(t, x, d, final, 7.5)[0] for t in (theta + step, theta - step))
        assert grad[j] == pytest.approx((hi - lo) / 2e-5, rel=1e-6, abs=1e-6)


def test_grouping_and_fold_local_shuffle_do_not_mix_strata():
    components = np.array([8, 3, 8, 6, 6, 3, 3, 5, 2, 2, 8, 14])
    folds = stop.component_folds(components)
    assert set(folds) == set(range(4))
    for k in np.unique(components):
        assert len(set(folds[components == k])) == 1
    assert np.array_equal(folds, stop.component_folds(components + 427))
    position = np.array([1, 1, 1, 1, 2, 1, 1, 1, 2])
    margin = np.array([-8, -8.01, -8, -9, 0, -2, -2, 1, 0])
    perm = stop.stratified_shuffle(position, margin, 3)
    assert np.array_equal(perm, [2, 3, 0, 1, 8, 6, 5, 7, 4])
    assert np.array_equal(perm, stop.stratified_shuffle(position, margin, 3))
    with pytest.raises(ValueError):
        stop.component_folds(np.array([1, 1, 2, 2]))


def test_training_cv_control_intercept_and_null_gate():
    train = teacher()
    groups = np.arange(12) // 2
    data = stop._prepare(train, groups)
    heads, audit = stop._fit(data)
    assert tuple(heads) == stop.ARMS
    assert heads["constant"]["bias"] == pytest.approx(3 - np.log(11), abs=1e-5)
    assert len(heads["log_position"]["weight"]) == 1
    assert len(heads["hidden"]["weight"]) == 5
    assert heads["constant"]["offset"] is None
    assert audit["arms"]["hidden"]["cv"]["nll"] < audit["arms"]["constant"]["cv"]["nll"]
    assert audit["arms"]["shuffled"]["refit"]["shuffled_rows"] == len(train["d"])
    assert sum(audit["fold_queries"]) == len(groups)
    json.dumps([heads, audit], allow_nan=False)
    with pytest.raises(ValueError):
        stop.fit(train, groups)


def test_final_labels_and_returned_weights_match_raw_objective_on_uneven_answers():
    batch = teacher()
    batch["lengths"][:] = [2, 3, 17, 26]
    data = stop._prepare(batch, np.arange(12))
    ends = batch["lengths"].cumsum() - 1
    assert np.array_equal(np.flatnonzero(data.final), ends)
    assert np.array_equal(data.position[ends], batch["lengths"].ravel() - 1)
    rows = np.arange(len(data.d))
    head, stats = stop._train(data, rows, "hidden", 4, (32.0,))[32.0]
    theta = np.array([head["bias"], *head["weight"]])
    value, gradient = stop.objective(theta, data.hidden.astype(float), data.d, data.final, 32)
    assert value == pytest.approx(stats["loss"], abs=1e-8)
    assert np.abs(gradient).max() == pytest.approx(stats["gradient_inf"], abs=1e-8)
    assert np.abs(gradient).max() < stop.GRAD_MAX


def test_prevent_one_held_component_from_influencing_any_fit_in_its_fold():
    groups = np.arange(12) // 2
    batch = teacher()
    first = stop._prepare(batch, groups)
    index = first.folds[first.query] == first.folds[0]
    kept = np.flatnonzero(~index)
    before = stop._train(first, kept, "shuffled", 2, (32.0,))
    batch["hidden"][index] *= -1
    batch["d"][index] -= 2
    after = stop._train(stop._prepare(batch, groups), kept, "shuffled", 2, (32.0,))
    assert before == after


def test_calibration_counts_answers_not_tokens_and_requires_independent_opportunity():
    batch = teacher(q=50)
    groups = np.arange(50)
    data = stop._prepare(batch, groups)
    score = np.where(data.final, 4.0, -8.0)
    measures = stop._assess(data, score, 0.0)
    assert measures["admissible"] and measures["opportunities"] == measures["rescues"] == 200
    score[(data.query == 0) & ~data.final] = 6
    measures = stop._assess(data, score, 0.0)
    assert measures["premature"] == 4 and measures["rescues"] == 196
    assert not measures["admissible"]
    batch["stop_logit"][data.query != 0] = -12
    rare = stop._assess(stop._prepare(batch, groups), np.where(data.final, 4.0, -8.0), 0.0)
    assert rare["opportunities"] == 4 and rare["opportunity_components"] == 1
    assert not rare["admissible"]


def test_stop_pair_shift_loss_delta_and_first_id_comparison_against_dense_softmax():
    z = np.array([[1, 2, 0, 0, 3], [-1, -2, -3, 3, 1], [1, 3, 2, 1, 3]], dtype=np.float32)
    extra = np.array([2, 3, 0], dtype=np.float32)
    shifted = z.astype(np.float64)
    shifted[:, [0, 2]] = stop.shifted_stops(z[:, [0, 2]], extra)
    assert np.array_equal(shifted[:, [1, 3, 4]], z[:, [1, 3, 4]])
    assert np.array_equal(shifted.argmax(1), [0, 3, 1])
    end = np.array([True, False, True])
    def total(x):
        return np.logaddexp.reduce(x.astype(np.float64), axis=1)

    d = total(z[:, [0, 2]]) - total(z[:, [1, 3, 4]])
    assert np.allclose(stop.nll_change(d, end, extra), total(shifted) - total(z) - end * extra)
    near = np.array([[0, 2**-24]], dtype=np.float32)
    assert (near + np.float32(8)).argmax(1).item() == 0
    assert stop.shifted_stops(near, [8]).argmax(1).item() == 1


def test_both_learned_heads_use_same_bounded_nonblank_minimum_position_rule():
    h = np.ones((5, 3), dtype=np.float16)
    h[3, 0] = 0
    pos = np.array([7, 8, 8, 9, 191])
    visible = np.array([True, False, True, True, True])
    learned = dict(constant(), arm="hidden", weight=[1, 2, 3], bias=-4)
    position = dict(constant(), arm="log_position", weight=[2], bias=0)
    delta = stop.stop_delta(h, pos, learned, visible)
    assert delta.dtype == np.float32
    assert np.array_equal(delta, [0, 0, 2, 1, 2])
    got = stop.stop_delta(h, pos, position, visible)
    assert np.allclose(got, [0, 0, 2 * np.log(9), 2 * np.log(10), 8])


def test_replay_retains_every_word_until_first_crossing_and_stops_even_with_blank_prefix():
    data, mask = evidence()
    original = data["generated"].copy()
    out = stop.replay(data, constant(), mask)
    assert np.array_equal(out["content_length"], [[8, 192, 13, 192, 3]])
    assert np.array_equal(out["assisted"], [[True, False, True, False, False]])
    assert np.array_equal(out["capped"], [[False, True, False, True, False]])
    assert np.array_equal(out["native"], [[False, False, False, False, True]])
    assert np.array_equal(out["opportunity"], [[True, True, True, False, False]])
    assert np.array_equal(data["generated"], original)
    for i, t in enumerate(out["content_length"][0]):
        assert np.array_equal(out["generated"][0, i, :t], original[0, i, :t])
        if t < 192:
            assert out["generated"][0, i, t] == stop.STOPS[0]
            assert np.all(out["generated"][0, i, t + 1 :] == -1)
    assert np.array_equal(stop.replay(data, constant(offset=None), mask)["generated"], original)
    assert np.array_equal(stop.replay(data, constant(bias=-1), mask)["generated"], original)
    assert stop.replay(data, constant(bias=50), mask)["capped"][0, 3]


def test_replay_tie_break_at_last_step_no_hidden_extrapolation():
    data, mask = evidence()
    data["stop_logit"][0, 0] = -4
    data["stop_logit"][0, 0, -1] = -2
    data["nonstop_id"][0, 0, -1] = stop.VOCAB - 1
    data["generated"][0, 0, -1] = stop.VOCAB - 1
    out = stop.replay(data, constant(), mask)
    assert out["content_length"][0, 0] == 191 and out["assisted"][0, 0]
    assert out["generated"][0, 0, -1] == stop.STOPS[0]


@pytest.mark.parametrize("bad", ["pad", "gap", "winner", "bad_id", "nan", "blank"])
def test_corrupt_evidence_rejected(bad):
    data, mask = evidence()
    if bad == "pad":
        data["hidden"][0, 4, 5] = 1
    if bad == "gap":
        data["generated"][0, 0, 4] = -1
    if bad == "winner":
        data["generated"][0, 1, 0] = 7
    if bad == "bad_id":
        data["nonstop_id"][0, 3, 3] = stop.STOPS[0]
    if bad == "nan":
        data["stop_logit"][0, 1, 9] = np.nan
    if bad == "blank":
        mask[0, 0, 0] = True
    with pytest.raises(ValueError):
        stop.replay(data, constant(), mask)
