from __future__ import annotations

import sys
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_conditioned_act as policy
from scripts import v6_semantic_act_data as source
from scripts import v6_support_act as reader
from scripts import v6_support_act_fit as trainer
from scripts import v6_support_act_run as run
from scripts import v6_support_act_score as grade


def test_source_and_aggregate_locks():
    plan, binding = run.preflight()
    assert plan["study"] == "P78"
    assert binding["receipts"] == {}
    assert len(binding["manifest"]) == len(binding["plan"]) == 64
    assert plan["deployment"] is plan["promotion"] is False


class Toy:
    def __call__(self, text, bank):
        values = np.zeros((3, 3))
        if bank in reader.INTENT:
            for i, word in enumerate(("ping", "pong", "stop")):
                if text.startswith(word):
                    values[i, 1] = 1
            return values
        subject = "lamp" if bank in reader.REQUIREMENTS[0] else "bell"
        for i, signal in enumerate(("up", "down")):
            if subject + " it " + signal in text:
                values[i, 1] = 1
                values[1 - i, 0] = 1
        return values


def toy():
    style = source.Style(
        "Background.", ("ping.", "pong.", "ping. stop."),
        (
            "lamp {0} up. bell {0} up.",
            "lamp {0} down. bell {0} up.",
            "lamp {0} up. bell {0} down.",
        ),
        False,
    )
    rows, labels, indices = [], [], []
    for index, (component, ready, reverse) in enumerate(product(range(2), repeat=3)):
        for mode, query in product(range(3), range(2)):
            rows.append(source.render("task", "received", ("west", "east"), style, style, component, ready, reverse, mode, query))
            verdict = int((query != ready) != (mode == 1))
            labels.append((1, verdict, 2) if mode != 2 else (3, 3, 3))
            indices.append((0, 1, 1, component, reverse, mode, index))
    return source.Panel(tuple(rows), np.array(labels), *np.asarray(indices).T)


@pytest.fixture()
def fitted():
    panel = toy()
    x = trainer.supervision(panel)
    features = reader.Features(Toy()), reader.Features(reader.p70.lexical)
    state, _ = trainer.subset(panel, x, np.ones(len(panel.messages), bool), features)
    return panel, state


def test_training_truth_transfers_across_override_and_inversion():
    panel = toy()
    x = trainer.supervision(panel)
    assert len(x.contrasts) == 8
    for i in range(0, len(x.local), 6):
        np.testing.assert_array_equal(x.factors[i:i + 6], np.tile(x.factors[i:i + 2], (3, 1)))
        assert x.factors[i:i + 2].sum() == 3
        assert x.factors[i:i + 2, panel.component[i]].sum() == 1
    labels = trainer.units(x.contrasts, set(x.contrasts))
    assert [labels[k] for k in ("ping.", "pong.", "stop.", "Background.")] == [0, 1, 2, 3]


def test_recombination_only_uses_disjoint_interventions():
    panel = toy()
    x = trainer.supervision(panel)
    all_bags, composed = trainer.evidence(panel, x, np.ones(len(panel.messages), bool))
    assert len(composed) == len(all_bags) == 8
    assert sum(bits == (0, 0) for _, bits in composed) == 2
    overlap = [(("u", "x"), (1, 1)), (("v", "x"), (1, 0)), (("w", "x"), (0, 1))]
    assert not trainer.recombine(overlap)


def test_partial_or_conflicting_supervision_fails():
    panel = toy()
    x = trainer.supervision(panel)
    with pytest.raises(ValueError, match="Partial"):
        trainer.subset(panel, x, np.arange(len(panel.messages)) > 0, ())
    panel.actions[0, 1] ^= 1
    with pytest.raises(ValueError, match="opposing"):
        trainer.supervision(panel)


def test_learned_table_does_not_fix_action_numbers(fitted):
    panel, state = fitted
    for row, labels in zip(panel.messages, panel.actions, strict=True):
        predicted = reader.predict(state, row, Toy())
        np.testing.assert_allclose(predicted.sum(axis=-1), 1)
        np.testing.assert_array_equal(policy.choose(predicted), labels)
    modified = state | {"emissions": state["emissions"][..., ::-1]}
    assert np.array_equal(policy.choose(reader.predict(modified, panel.messages[0], Toy())), 3 - panel.actions[0])


def test_independent_requirements_and_query_swap(fitted):
    _, state = fitted
    features = reader.Features(Toy())
    for left, right in product(("up", "down"), repeat=2):
        history = f"ping. lamp north {left}. bell north {right}. lamp south up. bell south up."
        row = (("system", "s"), ("user", history), ("assistant", "a"), ("user", "north"))
        view = reader.read(state, row, features)
        np.testing.assert_array_equal(view.facts > 0.5, [left == "up", right == "up"])
        other = reader.read(state, (*row[:-1], ("user", "south")), features)
        np.testing.assert_array_equal(other.mode, view.mode)
        assert other.facts.min() > 0.5
        assert policy.choose(view.scores(state))[1] == int(left != "up" or right != "up")


def test_no_mention_has_no_decision(fitted):
    panel, state = fitted
    row = (*panel.messages[0][:-1], ("user", "unknown name"))
    reading, scores = reader.predict_all(state, row, reader.Features(Toy()), reader.Features(reader.p70.lexical))
    assert not reading.available
    assert set(scores) == set(reader.ARMS)
    for result in scores.values():
        assert (policy.choose(result) == -1).all()


def test_invalid_probes_and_state_are_rejected(fitted):
    panel, state = fitted
    with pytest.raises(ValueError, match="features"):
        reader.predict(state, panel.messages[0], lambda *_: np.zeros((3, 4)))
    with pytest.raises(ValueError, match="state"):
        reader.validate(state | {"unexpected": np.ones(3)})
    with pytest.raises(ValueError, match="action"):
        reader.validate(state | {"emissions": np.full((3, 2, 3, 4), 0.25)})
    with pytest.raises(ValueError, match="probabilities"):
        reader.compose(state["emissions"], np.ones(3), 0.5)


def test_marginalization_matches_explicit_sum(fitted):
    _, state = fitted
    p = np.array([0.4, 0.55, 0.05])
    a, b = 0.8, 0.3
    table = state["emissions"]
    expected = sum(
        p[k] * (a if x else 1 - a) * (b if y else 1 - b) * table[k, x * y]
        for k, x, y in product(range(3), range(2), range(2))
    )
    np.testing.assert_allclose(reader.compose(table, p, a * b), expected)
    np.testing.assert_allclose(reader.without_polarity(p), [0.95, 0.0, 0.05])


def test_forecast_is_blind_and_preserves_missing_and_ties(fitted, monkeypatch):
    panel, state = fitted
    monkeypatch.setattr(run.nli, "rss", lambda: 1)
    for name in grade.baseline.KEYS:
        monkeypatch.delitem(sys.modules, name, raising=False)
    rows = panel.messages[:6]
    hashes = run.language.identities(rows)
    audio = np.vstack((np.eye(3), [0.5, 0.5, 0], [0, 0, 0])).astype(np.float32)
    blind = {"id": np.arange(160, dtype=np.uint8).reshape(5, 32), "full": audio, "light": audio}
    arrays, meta = run.forecast(rows, hashes, blind, state, Toy(), 2)
    assert meta["unmatched"] == 0
    assert meta["crossed"] == [5, 6]
    for arm in reader.ARMS:
        for route in run.ROUTES:
            assert (arrays[arm + "." + route][-1] == -2).all()
        assert (arrays[arm + ".hard_route"][-2] == -1).all()
    np.testing.assert_array_equal(arrays["factor.marginal"][:3], panel.actions[:6].T)
    with pytest.raises(ValueError, match="identity"):
        run.forecast(rows, hashes[::-1], blind, state, Toy(), 2)
    monkeypatch.setitem(sys.modules, grade.baseline.KEYS[0], object())
    with pytest.raises(ValueError, match="keys"):
        run.forecast(rows, hashes, blind, state, Toy(), 2)


def test_archives_bind_lineage_and_contents(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(run.store, "PRIVATE", root)
    monkeypatch.setattr(run, "ROOT", root / "toy")
    values = {"x": np.arange(3)}
    proof = run._archive("fit", values, {"line": 1}, None)
    record = {"archives": {"fit": proof}, "binding": {"line": 1}}
    np.testing.assert_array_equal(run.sealed("fit", record)["x"], values["x"])
    with pytest.raises(ValueError):
        run.sealed("fit", record | {"binding": {"line": 2}})
    with pytest.raises(ValueError):
        run._archive("fit", {"x": np.arange(4)}, {"line": 1}, proof)
    with pytest.raises(ValueError, match="blind"):
        run.join_banks({}, None, {}, {}, {})


def axes_fixture(table, extended):
    rng = np.random.default_rng(780)
    if extended:
        columns = rng.permutation(1536).reshape(4, 4, 4, 4, 2, 3)
        p, _, a, b, _, mode = np.indices(columns.shape)
        status = np.where(p % 2 == 0, a, b)
        truth = np.array([[0, 1], [0, 0], [1, 1], [1, 0]])[status]
        phrase, style, missing, active, order, request = np.indices((4, 4, 2, 2, 2, 3))
        denied = np.where(missing == 0, 0, 3)
        first, second = np.where(active == 0, 2, denied), np.where(active == 1, 2, denied)
        matched = columns[phrase, style, first, second, order, request]
    else:
        columns = rng.permutation(96).reshape(4, 2, 2, 2, 3)
        p, missing, active, _, mode = np.indices(columns.shape)
        truth = np.where((p % 2 == active)[..., None], 1, np.array([[0, 1], [1, 0]])[missing])
        matched = columns
    answers = table.argmax(axis=-1)[mode, truth.prod(axis=-1)]
    axes = grade.make_axes(columns, matched, answers, table)
    np.testing.assert_array_equal(axes.facts[columns], truth)
    np.testing.assert_array_equal(axes.mode[columns], mode)
    order = np.arange(24).reshape(2, 4, 3)
    observed = np.tile(answers.reshape(4, -1, 3).swapaxes(1, 2)[None], (2, 1, 1, 1)).reshape(24, -1)
    grid = SimpleNamespace(
        all_rows=columns.swapaxes(0, 1), all_targets=answers.swapaxes(0, 1),
        rows=matched.reshape(4, 4, -1).swapaxes(0, 1) if extended else matched,
        targets=np.concatenate([np.zeros((6, 24, 3), np.int64), answers.reshape(4, 24, 3)]) if not extended else None,
    )
    return axes, SimpleNamespace(order=order, phrases=np.arange(1, 5)), grid, observed


@pytest.mark.parametrize("extended", [False, True])
def test_group_alignment_matches_reference_and_swaps_odd_axes(fitted, extended):
    axes, data, grid, observed = axes_fixture(fitted[1]["emissions"], extended)
    selected = np.ones((2, 4), bool)
    selected[1, 2] = False
    observed[4, 0] = -1
    observed[6:9] = -2
    observed[12, 2] = -1
    observed[19, -2] = -1
    method = grade.grade.extended if extended else grade.grade.original
    expected, strict, joint = method(observed, data, grid, selected)
    bits = grade._local_hits(observed, axes, data.order)
    grade._check(expected, grade._measures(bits, selected), not extended)
    np.testing.assert_array_equal(bits["strict4"], strict)
    if extended:
        np.testing.assert_array_equal(bits["joint"], joint)
    assert axes.windows.shape[-1] == (8 if extended else 4)


def _item(axes, table):
    mode = np.eye(3)[axes.mode]
    facts = axes.facts.astype(float)
    return {
        "mode": mode, "facts": facts, "available": np.ones(len(facts), bool),
        "factor.conditional": reader.compose(table, mode, facts.prod(axis=1)),
    }


def test_postseal_oracle_detects_concept_drift_and_permuted_answers(fitted):
    table = fitted[1]["emissions"]
    axes, _, _, _ = axes_fixture(table, True)
    item = _item(axes, table)
    outcome = grade.oracle_tables(item, axes, table)
    for values in outcome.values():
        np.testing.assert_array_equal(policy.choose(values), axes.targets)
    item["facts"][:] = 0
    with pytest.raises(ValueError, match="consistency"):
        grade.oracle_tables(item, axes, table)
    answers = axes.targets[axes.columns].copy()
    answers[0, 0, 0, 0, 0, 1, 1] ^= 1
    with pytest.raises(ValueError, match="training|Training"):
        grade.make_axes(axes.columns, axes.matched, answers, table)


def test_known_act_partition_attributes_each_failed_window_once(fitted):
    table = fitted[1]["emissions"]
    axes, _, _, _ = axes_fixture(table, True)
    item = _item(axes, table)
    rows = axes.windows.reshape(-1, 8)
    a, b, c, d, e = rows[:5, 0]
    item["mode"][[a, c]] = np.array([0.0, 0.0, 1.0])
    item["facts"][[b, c]] = np.array([1.0, 1.0])
    item["available"][d] = False
    item["facts"][e] = np.array([0.49, 1.0])
    item["mode"][e] = np.array([0.51, 0.0, 0.49])
    item["factor.conditional"] = reader.compose(table, item["mode"], item["facts"].prod(axis=1))
    item["factor.conditional"][d] = 0.25
    tables = grade.oracle_tables(item, axes, table)
    good = policy.choose(tables["factor"])[:, 1] == axes.targets[:, 1]
    valid = np.ones((2, 4), bool)
    valid[1, 3] = False
    known = valid[:, :, None, None, None] & good[axes.windows].all(axis=-1)
    marginal = known.copy()
    marginal[0, 0, 0, 0, 0] = True
    marginal[0, 1, 0, 0, 0] = False
    selected = np.ones_like(valid)
    counts = grade.failure_partition(item, axes, known, marginal, valid, selected)
    assert counts["missing_audio"] == 32
    for key in ("mode_only", "support_only", "mode_and_support", "missing_evidence", "soft_composition"):
        assert counts[key] == 2
    assert counts["gained_after_routing"] == counts["lost_after_routing"] == 1
    assert counts["known_pass"] + 42 == counts["n"]
    interventions = grade._interventions(tables, axes, valid, selected)
    assert interventions["oracle_all"]["correct"] == counts["n"] - 32
    assert interventions["oracle_all"]["wins"] == 10
    with pytest.raises(ValueError, match="coverage"):
        grade.failure_partition(item, axes, ~known, marginal, valid, selected)


@pytest.mark.parametrize("extended", [False, True])
def test_aggregate_recounts_blind_controls_and_losses(fitted, extended, monkeypatch):
    table = fitted[1]["emissions"]
    axes, data, grid, truth = axes_fixture(table, extended)
    if extended:
        grid.all_rows = grid.all_rows.reshape(4, 4, -1)
        np.testing.assert_array_equal(grade.axes_for("transfer", grid, {}, table).facts, axes.facts)
    data.valid = np.ones(len(truth), bool)
    selected = np.ones((2, 4), bool)
    item = _item(axes, table)
    oracle = grade.oracle_tables(item, axes, table)
    measure = grade.grade.extended if extended else grade.grade.original
    info, _, _ = measure(truth, data, grid, selected)
    compact = {k: info[k] for k in ("strict4", "both_polarities_strict8", "override_accuracy")}
    if extended:
        compact["joint"] = info["truth"]["joint"]
    reference = {"arms": {
        "semantic": {"marginal": info, "true_act": compact},
        "p60": {"marginal": compact, "true_act": compact},
    }}
    decisions = {k: truth for k in ("true_act", "P74B", "P74B_true_act", "P60", "P60_true_act")}
    degraded = truth.copy()
    degraded[1, :] = -1
    decisions["factor"] = degraded
    groups = {k: grade._local_hits(v, axes, data.order) for k, v in decisions.items()}

    def deterministic(means):
        return {k: {"gain": float((means["continuous"] - v).mean()), "interval": [0, 0]}
                for k, v in means.items() if k != "continuous"}

    monkeypatch.setattr(grade.metrics, "_effects", deterministic)
    report = grade._summary(item, reference, axes, data, grid, decisions, oracle, groups, selected)
    assert report["paired"]["joint"]["P74B"]["losses"] == report["known_act_failures"]["lost_after_routing"]
    assert report["paired"]["strict8"]["P74B"]["gain"] < 0
    assert report["groups"]["joint"]["crossed"]["degraded"] > 0
    assert report["groups_known_act"]["joint"]["crossed"]["degraded"] == 0
    compact["strict4"] = {}
    with pytest.raises(ValueError, match="recount"):
        grade._summary(item, reference, axes, data, grid, decisions, oracle, groups, selected)
