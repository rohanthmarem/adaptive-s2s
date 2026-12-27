import json

import numpy as np
import pytest

from scripts import speech_eq_score as score


def decisions():
    gold = np.zeros((4, 2), np.int8)
    a = np.array([[0, 0], [1, 0], [0, 0], [0, 1]], np.int8)
    b = np.array([[1, 1], [0, 1], [0, 0], [1, 1]], np.int8)
    return gold, np.stack([a, a, b]), np.stack([b, b, b])


def test_effective_sample_size_is_dialogues_even_when_seeds_change():
    gold, a, b = decisions()
    av, bv = score.matches(a, gold), score.matches(b, gold)
    result = score.outcome(av)
    assert result["trajectory"] == pytest.approx(5 / 12)
    assert result["turn6"] == pytest.approx(7 / 12)
    assert result["turn4"] == pytest.approx(8 / 12)
    assert result["dialogues"] == 4 and result["seed_hits"] == [2, 2, 1]
    assert result["turn6_if_turn4"] == pytest.approx(5 / 8)
    diff = score.compare(av, bv, draws=600)
    assert diff["n"] == 4
    assert diff["units"] == 4
    assert diff["wins"] == 1 and diff["losses"] == 0
    assert diff["delta"] == pytest.approx(1 / 6)
    assert diff["interval95"][0] == 0
    assert score.compare(av, bv, ["a"] * 4, draws=300)["interval95"] is None
    paired = score.compare(av, bv, ["a"] + ["b"] * 3, draws=600)
    assert paired["interval95"] == pytest.approx([0, 2 / 3])


def test_invalid_gold_and_missing_choices_cannot_reduce_divisor():
    gold, a, b = decisions()
    a[0, 2, 1] = -1
    with pytest.raises(ValueError):
        score.matches(a, gold)
    with pytest.raises(ValueError):
        score.matches(b[:, :2], gold)
    with pytest.raises(ValueError):
        score.matches(b, 1.0 - gold)
    gold[1, 1] = 2
    with pytest.raises(ValueError):
        score.matches(b, gold)


def test_direction_control_is_separated_from_policy_input():
    gold, a, b = decisions()
    active = np.zeros((4, 8))
    active[:, [4, 7]] = [[1, -1], [0, 1], [-0.05, 1], [0.5, -1]]
    split = score.direction(active, gold)
    assert split.tolist() == [[-1, 1], [0, -1], [0.05, -1], [-0.5, 1]]
    assert np.array_equal(score.direction(active, 1 - gold), -split)
    report = score.strata(score.matches(a, gold), score.matches(b, gold), split)
    assert report["higher"]["n"] == 3
    assert report["lower"]["n"] == 4
    assert report["weak"]["n"] == 2
    assert report["strong"]["n"] == 6
    assert report["equal"]["n"] == 1


def test_loading_rejects_changed_answer_key_and_requires_forecast_lock(
    tmp_path, monkeypatch
):
    key = tmp_path / "key"
    key.write_text("[[1,0]]")
    monkeypatch.setattr(score.data, "KEY", key)
    index = {"key_sha": score.digest(key), "recordings": [{}]}
    assert score.labels(index).tolist() == [[1, 0]]
    key.write_text("[[0,0]]")
    with pytest.raises(ValueError):
        score.labels(index)
    key.unlink()
    monkeypatch.setattr(score.data, "index", lambda: index)

    def blocked(*args, **kwargs):
        raise ValueError("unsealed")

    monkeypatch.setattr(score.pred, "locked", blocked)
    with pytest.raises(ValueError, match="unsealed"):
        score.run(False)


def test_missing_success_keeps_metrics_finite_and_json_serializable():
    gold, a, _ = decisions()
    result = score.outcome(score.matches(np.ones_like(a), gold))
    assert result["turn6_if_turn4"] is None
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("extra", [True, False])
def test_complete_recount_excludes_repeat_views_from_sample_count(
    monkeypatch, tmp_path, extra
):
    gold, a, b = decisions()
    index = {
        "recordings": [
            {
                "voice": "one",
                "scale": str(i % 2),
                "scenario": str(i // 2),
                "context": "x",
                "clips": [str(i * 8 + j) for j in range(8)],
            }
            for i in range(4)
        ],
        "shards": [{"stats": [[1, -20, 2, 10000]] * 32}],
    }
    doc = tmp_path / "receipt"
    doc.write_text("{}")
    monkeypatch.setattr(score.pred, "LOCK", doc)
    monkeypatch.setattr(score.pred, "EXTRA", doc)
    decisions_by_name = {
        arm: {
            key: a if arm in ("joint", "wide") else b for key in score.PLAN["policies"]
        }
        for arm in [*score.pred.BASE, *score.pred.EXPANDED]
    }
    decisions_by_name["probes"] = {key: b for key in score.PLAN["probes"]}
    result = score.summarize(index, decisions_by_name, gold, extra)
    assert result["trajectory"]["delta"] == pytest.approx(1 / 6)
    assert result["groups"]["scenario"]["clustered"]["units"] == 2
    assert result["groups"]["voice"]["repeated_rows"] == 4
    assert result["groups"]["voice"]["clustered"]["interval95"] is None
    assert result["active_index"]["equal"]["n"] == 8
    assert json.loads(json.dumps(result, allow_nan=False)) == result
