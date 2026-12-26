from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def include_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_target_grid_has_only_predeclared_points_and_discloses_dropped_edges():
    from v6_ivie_bench import grid

    marks = {"P": [.17, .8, 1.21, 2.08], "%": [1.92], "#": []}
    idx, labels, lost = grid(marks, 27, 0)
    assert idx.tolist() == list(range(8, 25))
    assert idx[labels["P"]].tolist() == [10, 15]
    assert lost == {"P": 2, "%": 0, "#": 0}
    assert idx[labels["%"]].tolist() == [24]
    assert not labels["#"].any()
    _, wide, _ = grid(marks, 27, 1)
    assert idx[wide["P"]].tolist() == [9, 10, 11, 14, 15, 16]
    with pytest.raises(ValueError):
        grid({"P": [4.1], "%": [], "#": []}, 30, 0)


def test_ivie_unit_features_are_aligned_not_future_or_missing_tokens():
    from v6_ivie_bench import token_grid

    units = [{"speech_id": 4, "delivery_id": 9, "tone_id": 4},
             {"speech_id": 9, "delivery_id": 8, "tone_id": 1, "event_id": 0}]
    x = token_grid(units)
    assert x.shape == (2, 1024)
    assert x[0].sum() == 3 and x[1].sum() == 4
    assert x[0, 4] == x[0, 265] == x[1, 768] == 1


def test_dialect_interval_skips_unscorable_calls_and_is_paired():
    from v6_ivie_bench import summary

    paired = {"a1": {"v5": .6, "alpha157": .7}, "a2": {"v5": .3, "alpha157": .4},
              "b1": {"v5": .5, "alpha157": .6}, "c2": {"v5": None, "alpha157": None}}
    result = summary(paired, "v5")
    assert result["n"] == 3
    assert result["groups"] == 2
    assert result["models"]["alpha157"]["delta_ci95"] == pytest.approx([.1, .1])
    paired["d1"] = {"v5": .9, "alpha157": None}
    with pytest.raises(ValueError):
        summary(paired, "v5")


def test_ctc_prominence_matching_counts_each_visible_point_once():
    from v6_ivie_bench import word_labels

    y, found, active = word_labels([(1, 6), (6, 14), (20, 25)], {"P": [.06, .12, .13], "%": [.54], "#": []})
    assert y.tolist() == [1, 1, 0]
    assert found == 3 and active.all()
