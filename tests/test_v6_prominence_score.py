import numpy as np
import pytest

from scripts import v6_prominence_score as score


def test_gate_demands_every_margin_and_not_just_the_paper_number():
    branch = {"delta": 0.021, "wins": 12, "delta95": [0.00001, 0.04]}
    base = {name: branch.copy() for name in score.GATE["references"]}
    assert score.decision(base, 0.535)["pass"]
    assert not score.decision(base, 0.534)["pass"]
    for key, broken in (("wins", 11), ("delta", 0.01999), ("delta95", [0, 0.04])):
        for target in base:
            data = base | {target: branch | {key: broken}}
            result = score.decision(data, 0.542)
            assert not result["pass"]
            assert not result["controls"][target]
    with pytest.raises(ValueError):
        score.decision({"clock": branch}, 0.571)


def test_reader_paired_bootstrap_is_equal_weight_and_repeatable():
    a = {"a": 0.5, "b": 0.6, "c": 0.4}
    b = {"a": 0.4, "b": 0.75, "c": 0.3}
    d = score.paired(a, b)
    assert d["wins"] == 2
    assert d["delta"] == pytest.approx(1 / 60)
    assert d["delta95"] == pytest.approx([-0.15, 0.1])
    assert d == score.paired(a, dict(reversed(list(b.items()))))
    with pytest.raises(ValueError):
        score.paired(a, {"b": 0.2})


def test_sealed_forecasts_cover_only_their_own_test_rows():
    sizes = np.array([2, 3, 1, 2])
    panel = score.Panel(sizes, 2)
    panel.fill(
        np.array([True, False, False, True]), np.array([[0.1, 0.5, 0.2, 0.5], [0.1, 0.1, 0.1, 0.2]])
    )
    with pytest.raises(ValueError):
        panel.complete()
    with pytest.raises(ValueError):
        panel.fill(np.array([True, False, False, False]), np.array([[0.3, 0.2], [0.1, 0.2]]))
    for bad in [np.full((2, 4), np.nan), np.full((2, 4), -1), np.ones((1, 4))]:
        with pytest.raises(ValueError):
            panel.fill(np.array([False, True, True, False]), bad)
    panel.fill(
        np.array([False, True, True, False]), np.array([[0.2, 0.1, 0.3, 0.8], [0.8, 0.1, 0.3, 0.1]])
    )
    result = panel.complete()
    np.testing.assert_allclose(result.mean(0), [0.1, 0.3, 0.5, 0.1, 0.3, 0.45, 0.15, 0.35])


def test_bce_uses_individual_words_and_fractional_votes():
    y = np.array([0.0, 1.0, 0.5, 0.0, 1.0])
    p = np.array([0.3, 0.8, 0.4, 0.25, 0.7])
    data = score.summarize(y, p, [3, 2], [3, 6])
    expected = -(np.log(0.7) + np.log(0.8) + 0.5 * np.log(0.24) + np.log(0.75) + np.log(0.7)) / 5
    assert data["bce"] == pytest.approx(expected)
    assert data["top1_hit"] == 1.0
    assert data["four_plus_words"] == 2


def test_locked_panel_joins_varying_turn_lengths_and_rejects_new_predictions(tmp_path, monkeypatch):
    train = score.trial
    monkeypatch.setattr(train, "FIT", tmp_path)
    arm = "wide_fused"
    authors = np.array(["test", "valid", "train"] * 5)
    people = np.repeat(["9", "2", "4", "5", "7"], 3)
    lengths = np.arange(1, 16)
    values = np.arange(lengths.sum()) / lengths.sum()
    files = {}
    for path, stamp in train.conditions(arm, {}):
        path.parent.mkdir(exist_ok=True)
        select = np.repeat(train.partition(people, authors, stamp["regime"]) == "test", lengths)
        p = values[select]
        path.with_suffix(".pt").write_bytes(b"frozen")
        weight = train.digest(path.with_suffix(".pt"))
        meta = {
            "fit": stamp,
            "epoch": 1,
            "trace": [0.52] * train.SPEC["head"]["epochs"],
            "weights": weight,
        }
        train.save(path, meta, {"aligned": p, "rotated": 1 - p})
        files[path.stem] = {
            "selection": train.digest(path.with_suffix(".json")),
            "predictions": train.digest(path),
            "head": weight,
            "words": len(p),
            "dev": 0.52,
            "epoch": 1,
        }
    result = score.collect(arm, {}, files, lengths, people, authors)
    np.testing.assert_allclose(result["aligned"][1], values)
    np.testing.assert_allclose(result["rotated"][2], 1 - values)
    np.testing.assert_allclose(
        result["author_aligned"][0], values[np.repeat(authors == "test", lengths)]
    )
    train.save(path, meta, {"aligned": 1 - p, "rotated": p})
    with pytest.raises(ValueError, match="lock"):
        score.collect(arm, {}, files, lengths, people, authors)
