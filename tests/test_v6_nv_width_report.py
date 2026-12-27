from copy import deepcopy

import numpy as np
import pytest

from scripts import v6_nv_extended as data
from scripts import v6_nv_width_report as evaluation


def sample():
    rows = np.zeros(6, dtype=data.COLUMNS)
    rows["phase"] = [0, 1, 2, 0, 1, 2]
    rows["show"] = np.arange(6) + 5
    rows["seconds"] = 1.22
    ledger = np.zeros(6, dtype=evaluation.FORMAT)
    ledger["row"] = [4, 5, 2, 1, 3, 0]
    ledger["ticks"] = 15
    ledger["pcm"] = [bytes([j + 1]) * 32 for j in ledger["row"]]
    return rows, ledger, np.empty(0, dtype="V32")


def test_rebuild_archive_order_after_excluding_prior_and_cross_split_audio():
    rows, ledger, previous = sample()
    ids, audit = evaluation.splits(rows, ledger, previous)
    assert [g.tolist() for g in ids.values()] == [[3, 0], [4, 1], [5, 2]]
    assert audit["dropped"] == 0
    ledger["pcm"][4] = ledger["pcm"][2]
    ids, audit = evaluation.splits(rows, ledger, ledger["pcm"][:1])
    assert [g.tolist() for g in ids.values()] == [[0], [1], [5]]
    assert audit["dropped"] == 3
    ledger["row"][3] = 5
    with pytest.raises(ValueError):
        evaluation.splits(rows, ledger, previous)


def test_no_reordering_or_partial_scores(tmp_path):
    path = tmp_path / "wide_dev.npz"
    rows = np.array([2, 1, 4])
    np.savez(path, rows=rows, pred=np.zeros((3, 3)))
    assert evaluation.read_prediction(path, rows).shape == (3, 3)
    with pytest.raises(ValueError):
        evaluation.read_prediction(path, rows[::-1])
    np.savez(path, rows=rows, pred=np.ones((3, 1)))
    with pytest.raises(ValueError):
        evaluation.read_prediction(path, rows)


def test_rebuild_labels_only_for_a_matching_blind_release():
    table, _, _ = sample()
    revealed = table[table["phase"] == 2]
    revealed["targets"] = np.arange(6).reshape(2, 3)
    result = evaluation.truth(table, revealed, np.array([5, 2]))
    np.testing.assert_array_equal(result, [[3, 4, 5], [0, 1, 2]])
    with pytest.raises(ValueError):
        evaluation.truth(table, revealed[::-1], np.array([5, 2]))
    with pytest.raises(ValueError):
        evaluation.truth(table, revealed, np.array([5, 3]))


def test_selection_requires_first_max_matching_orders_and_every_step():
    models = evaluation.PLAN["models"][1:]
    curve = [
        {"epoch": i + 1, "step": 2 * (i + 1), "dev": {"score": x}}
        for i, x in enumerate([0.56, 0.64, 0.64])
    ]
    base = {
        "updates": 6,
        "epoch": 2,
        "best": 0.64,
        "curve": curve,
        "batches": "a" * 64,
        "initial_max_abs": 0.0,
    }
    arms = {k: {"score": 0.64} for k in models}
    fits = {
        k: base | {"name": k, "weights": n, "trainable": n - 3}
        for k, n in zip(models, [100, 400], strict=True)
    }
    evaluation.check_fits(fits, 97, arms)
    for change in [
        {"updates": 5},
        {"epoch": 3},
        {"initial_max_abs": 1e-3},
        {"batches": "b" * 64},
        {"best": 0.71},
    ]:
        altered = deepcopy(fits)
        altered["wide"].update(change)
        with pytest.raises(ValueError):
            evaluation.check_fits(altered, 97, arms)


def test_duration_receipts_rechecked_before_offline_scoring():
    table, old, previous = sample()
    ledger = np.empty(len(old), dtype=evaluation.archive.AUDITED)
    for key in old.dtype.names:
        ledger[key] = old[key]
    ledger["samples"] = 19520
    ledger["rate"] = 16000
    ledger["samples"][0] = 19284
    ids, audit = evaluation.splits(table, ledger, previous)
    assert ids["dev"].tolist() == [1]
    assert audit["duration_shows"] == [9]
    assert audit["duration_rows"] == [4]
    ledger["ticks"][0] = 14
    with pytest.raises(ValueError, match="ticks"):
        evaluation.splits(table, ledger, previous)
    ledger["ticks"][0] = 15
    ledger["rate"][0] = 0
    with pytest.raises(ValueError):
        evaluation.splits(table, ledger, previous)


def test_scoring_rebuilds_quarantine_by_recording_in_archive_order():
    rows, ledger, previous = sample()
    audited = np.zeros(len(ledger), dtype=evaluation.archive.AUDITED)
    for k in ledger.dtype.names:
        audited[k] = ledger[k]
    audited["rate"] = 16000
    audited["samples"] = 19520
    rows = np.r_[rows, rows[:1]]
    rows["part"][-1] = 27
    with pytest.raises(ValueError):
        evaluation.splits(rows, audited, previous)
    with pytest.raises(ValueError):
        evaluation.splits(rows, ledger, previous, expected_missing=1)
    ids, audit = evaluation.splits(rows, audited, previous, expected_missing=1)
    assert audit["missing_rows"] == [6]
    assert audit["missing_shows"] == [5]
    assert [g.tolist() for g in ids.values()] == [[3], [4, 1], [5, 2]]
    audited["row"][1] = -1
    with pytest.raises(ValueError):
        evaluation.splits(rows, audited, previous, expected_missing=1)


def test_each_archive_must_match_the_pretraining_count_even_if_totals_match():
    import json

    plan = evaluation.launch.DESIGN
    counts = json.loads(plan.with_name("nv_width_inventory.json").read_bytes())[
        "counts"
    ]
    assert evaluation.missing_count(plan, data.CONFIG, counts) == 27
    for field in ("kept", "excluded"):
        changed = deepcopy(counts)
        changed["part_3.tar.gz"][field] -= 1
        changed["part_4.tar.gz"][field] += 1
        with pytest.raises(ValueError, match="coverage"):
            evaluation.missing_count(plan, data.CONFIG, changed)
    counts["part_4.tar.gz"]["source"] = "0" * 64
    with pytest.raises(ValueError, match="coverage"):
        evaluation.missing_count(plan, data.CONFIG, counts)
