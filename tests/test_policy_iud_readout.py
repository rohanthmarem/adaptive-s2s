import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from policy_iud.blocks import package
from policy_iud.predict import score_inputs, train_view
from policy_iud.readback import Readout, independently_check, train_scales
from policy_iud.ridge import Pairs, events, folds, normalized, objective, pairs, prepare, scale, swapped, utility
from policy_iud.score import asr_audit, readbacks, view
from policy_iud.uncertainty import bootstrap, inference, measurements, sign_flip, totals


def rectangular(speakers=4, families=3):
    labels = {}
    for a in range(speakers):
        for b in range(families):
            for orientation in range(2):
                labels[f"{a}.{b}.{orientation}"] = {
                    "speaker": f"s{a}", "family": f"f{b}", "word_id": f"w{b}", "correct": orientation,
                }
    return labels


def test_crossed_folds_keep_each_actor_and_template_out_and_cover_every_pair_once():
    labels = rectangular(7, 8)
    table = pairs(list(labels), labels)
    seen = []
    for training, held in folds(table, 12):
        assert not set(training.speaker) & set(held.speaker)
        assert not set(training.family) & set(held.family)
        seen.extend(held.indices())
    assert sorted(seen) == list(range(len(labels)))
    wrong = swapped(table, 1)
    assert (wrong.positive == table.negative).sum() == len(table) // 2
    assert set(wrong.indices()) == set(table.indices())
    incomplete = dict(labels)
    incomplete.pop("0.0.0")
    with pytest.raises(ValueError):
        pairs(list(incomplete), incomplete)


def test_holdout_outliers_cannot_change_fold_or_full_normalizers():
    labels = rectangular(4, 4)
    keys = ["unused", *labels]
    data = {
        "status": np.full(len(keys), "ok"),
        "keys": np.array(["outside", *[item["word_id"] for item in labels.values()]]),
        "signal": np.arange(len(keys), dtype=float)[:, None],
    }
    order, table, valid, x = train_view(keys, labels, data, ["signal"])
    assert order == list(labels)
    assert valid.all()
    data["signal"][0] = 1e12
    changed = train_view(keys, labels, data, ["signal"])[3]
    assert np.array_equal(scale(x["signal"]), scale(changed["signal"]))
    train, test = next(folds(table, 1))
    matrices, hashes = prepare(x, train, test)
    x["signal"][test.indices()] = 1e12
    new, other = prepare(x, train, test)
    assert hashes == other
    np.testing.assert_allclose(matrices["signal"][0], new["signal"][0])
    assert not np.array_equal(matrices["signal"][1], new["signal"][1])
    assert normalized(np.array([1e12]), np.ones(1)).tolist() == [6.]


def test_paired_kernel_equals_explicit_half_difference_without_using_a_test_mate():
    rows = np.array([[2., 3.], [1., 2.], [4., 6.], [5., -1.]])
    query = np.array([[4., 0.]])
    x = (rows[:2] - rows[2:]) / 2
    matrix, cross, targets = objective(rows @ rows.T, query @ rows.T, "paired")
    np.testing.assert_allclose(matrix, x @ x.T)
    np.testing.assert_allclose(cross, query @ x.T)
    np.testing.assert_array_equal(targets, np.ones(2))
    model = {"scale__timing": np.ones(2), "policy__timing": np.array([2., -.5])}
    data = {
        "timing": query, "keys": ["dummy"], "status": ["ok"],
        "pause_after_argument": np.zeros(1), "frozen_focus_score": np.zeros(1),
    }
    scores = score_inputs(data, model, np.ones(1), "policy", lexical=None)
    assert scores["policy"][0] == 8
    assert scores["component_clock"][0] == 8
    assert scores["component_rest"][0] == 0
    assert scores["drop_all_acoustic_input"][0] == scores["words"][0] == 0


def test_failed_audio_or_wrong_template_yields_zero_order_and_no_credit_for_missing_action():
    first = np.array([1., 1., .2, -1., 0., 1., 2.])
    second = np.array([-1., .5, .4, -2., 0., -1., -1.])
    values = events(first, second, np.array([True] * 5 + [False, True]), np.array([True] * 6 + [False]))
    assert values["both"].tolist() == [1., 0., 0., 0., 0., 0., 0.]
    assert values["order"].tolist() == [1., 1., 0., 1., .5, 0., 0.]
    assert values["correct"].tolist() == [2., 1., 1., 1., 1., 1., 1.]
    assert totals(values) == {"both": 1, "correct": 8, "order": 3.5, "coverage": 5, "tie": 1}
    gold = np.array(["goal", "goal"])
    data = {"recognized__keys": np.array(["other", "goal"]), "recognized__status": np.array(["ok", "timing"])}
    assert view(data, "recognized", gold)[3].tolist() == [False, False]


def test_selection_gives_families_equal_weight_even_when_wording_counts_differ():
    table = Pairs(np.arange(4), np.arange(4, 8), np.array(["a"] * 4), np.array(["f", "f", "f", "g"]))
    signal = np.array([1., 1., 1., -1.])
    utility_per_head = utility(table, np.ones(8, dtype=bool), np.r_[signal, -signal][:, None])
    assert utility_per_head.tolist() == [.5]


def test_crossed_interval_cannot_be_replaced_by_counting_clips_as_independent():
    labels = rectangular(4, 3)
    table = pairs(list(labels), labels)
    weights = bootstrap(table, 413, draws=250)
    np.testing.assert_allclose(weights.sum(axis=1), 1.)
    assert sign_flip(np.ones(len(table)), table.speaker) == 2 / 16
    assert sign_flip(np.ones(len(table)), table.family) == 2 / 8
    margins = np.tile([1., -1.], len(table))
    valid = np.ones(len(margins), dtype=bool)
    correct = measurements(table, margins, valid)
    baseline = measurements(table, 0. * margins, valid)
    assert inference(table, weights, correct, baseline)["joint_gate"]
    assert not inference(table, weights, baseline, baseline)["joint_gate"]
    swapped_arms = measurements(table, margins, valid, np.ones(len(table), dtype=bool))
    assert totals(swapped_arms)["order"] == 0


def test_observed_action_and_all_scripted_formats_use_identical_choice():
    catalog = {"w0": {"options": [{"plan": "Open the box."}, {"plan": "Close the box."}]}}
    labels = rectangular(1, 1)
    table = pairs(list(labels), labels)
    keys = np.array(["w0", "w0"])
    inputs = (np.ones(2), np.array([0, 1]), np.full(2, 3), [("box",), ("books",)])
    baseline = ({"primary": np.array([1., -1.])}, keys, np.array(["ok", "ok"]), np.ones(2, dtype=bool))
    recognized = ({"primary": np.array([1., 0.])}, keys, np.array(["ok", "timing"]), np.array([True, False]))
    checks = readbacks(table, catalog, keys, recognized, "primary")
    assert checks["rendered"] == checks["contradictory_choice"] == checks["no_action"] == 3
    assert checks["correct_choice_only"] == checks["correct_repeat"] == checks["correct_confirm"] == 1
    assert checks["unavailable"] == 1
    exposure = asr_audit(table, inputs, baseline, recognized, keys)
    assert exposure["exact"] == exposure["aligned_correct"] == 1
    assert exposure["exact_pairs"] == 0
    recognized[0]["primary"][0] = -1.
    with pytest.raises(ValueError, match="perfectly transcribed"):
        asr_audit(table, inputs, baseline, recognized, keys)


def test_exported_policy_works_one_recording_at_a_time_and_can_defer_or_obey_constraints(tmp_path):
    path = tmp_path / "weights.npz"
    checksum = package(path, scale__clock=np.array([1., 2.]), proposed__clock=np.array([1., -1.]))
    reader = Readout.load(path, checksum, "proposed")
    entry = {"options": [{"plan": "Move the phone."}, {"plan": "Move the buttons."}]}
    data = {"clock": np.array([[7., 2.], [-7., -2.]])}
    assert independently_check(reader, data, np.array([5., -5.])) == 2
    assert reader.answer(entry, {"clock": data["clock"][0]}) == (0, "Do you mean move the phone?")
    assert reader.answer(entry, {"clock": data["clock"][0]}, "choice_only", require="buttons") == (1, "Two.")
    assert reader.answer(None, None) == (None, "")
    with pytest.raises(ValueError):
        Readout.load(path, "changed", "proposed")
    with pytest.raises(ValueError):
        reader.answer(entry, data)


def test_fold_scale_evidence_is_recomputed_from_only_valid_fit_pairs():
    labels = rectangular(4, 5)
    ids = [*labels, "unseen"]
    data = {
        "keys": np.array([r["word_id"] for r in labels.values()] + ["unknown"]),
        "status": np.full(len(ids), "ok", dtype="<U8"),
        "x": np.linspace(-1., 2., len(ids) * 7, dtype=np.float32).reshape(len(ids), 7),
    }
    data["status"][0] = "timing"
    order, table, valid, x = train_view(ids, labels, data, ["x"])
    traces = []
    for train, held in folds(table, 2):
        fit = train.usable(valid)
        scales = prepare(x, fit, held)[1]
        traces.append({"train": fit.indices().tolist(), "held": held.indices().tolist(), "scales": scales})
    report = {"order": order, "crossed_folds": traces}
    model = {"scale__x": scale(x["x"][table.usable(valid).indices()])}
    data["x"][[0, 1, -1]] = -1000
    train_scales(report, data, ids, labels, 2, model)
    traces[0]["scales"]["x"] = "not the training subset"
    with pytest.raises(ValueError):
        train_scales(report, data, ids, labels, 2, model)
