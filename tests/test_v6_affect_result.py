import numpy as np
import pytest

from scripts.v6_affect_result import average, paired_summary


def sample():
    def row(hits):
        return {
            "correct": sum(hits),
            "accuracy": sum(hits) / 7,
            "by_speaker": {"B": [hits[0], 3], "A": [hits[1], 4]},
        }

    return {
        "n": 7,
        "speakers": 2,
        "models": {"primary": row((3, 1)), "base": row((1, 3)), "other": row((2, 0))},
    }


def test_draw_order_and_paired_totals():
    stats, draws = paired_summary(
        sample(), "primary", ["base", "other"], np.random.default_rng(0)
    )
    assert stats["comparisons"]["base"]["delta"] == 0
    assert stats["comparisons"]["base"]["wins"] == 1
    assert np.unique(draws["primary"] - draws["other"]).min() == pytest.approx(0.25)
    assert stats["comparisons"]["other"]["ci95"] == pytest.approx([1 / 4, 1 / 3])
    combined = average([(stats, draws), (stats, draws)], "primary")
    assert combined["comparisons"]["other"]["ci95"] == pytest.approx([1 / 4, 1 / 3])


@pytest.mark.parametrize("field", ["unpaired", "mislabeled", "bad_count", "wrong_n"])
def test_reject_drift_before_credit(field):
    data = sample()
    r = data["models"]["base"]
    if field == "unpaired":
        r["by_speaker"]["C"] = r["by_speaker"].pop("A")
    elif field == "mislabeled":
        r["by_speaker"]["A"][1] = 3
        r["by_speaker"]["B"][1] = 4
    elif field == "bad_count":
        r["correct"] = 0
    else:
        data["n"] = 3
    with pytest.raises(ValueError):
        paired_summary(data, "primary", ["base"], np.random.default_rng(0))


def test_resume_requires_identical_baselines_and_disjoint_arms():
    from scripts.v6_affect_result import merge

    assert merge([{"runs": {"a": 2}, "v5": 4}, {"runs": {"b": 3}, "v5": 4}]) == {
        "runs": {"a": 2, "b": 3},
        "v5": 4,
    }
    with pytest.raises(ValueError):
        merge([{"runs": {"a": 2, "b": 4}, "v5": 3}, {"runs": {"b": 3}, "v5": 3}])
    with pytest.raises(ValueError):
        merge([{"runs": {"a": 2}, "v5": 1}, {"runs": {"b": 3}, "v5": 2}])
    with pytest.raises(ValueError):
        merge([{"runs": {"a": 2}, "v5": {"A": 1}}, {"runs": {"b": 3}, "v5": {"A": 2}}])
