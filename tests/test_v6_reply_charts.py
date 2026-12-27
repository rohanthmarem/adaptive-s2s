import json
from pathlib import Path

import pytest

from scripts import v6_reply_charts as charts


def fixture():
    return json.loads(Path("experiments/encoder_v6/reply_test.json").read_bytes())


def test_english_reply_measurements_separate_choice_generation_and_reversal():
    items = {item["id"]: item for item in charts.english(fixture())}
    assert set(items) == {
        "english_rank",
        "english_free",
        "english_reverse",
        "english_prompts",
        "english_pairs",
    }

    def values(key, name):
        panel = items["english_" + key]
        assert len(panel["rows"]) == 12
        return next(x["values"] for x in panel["rows"] if x["id"] == name)

    assert values("rank", "paired") == pytest.approx([20 / 71, 53 / 71, 31 / 71])
    assert values("rank", "timing")[0] == pytest.approx(19 / 71)
    assert values("free", "paired")[0] == pytest.approx(28 / 71)
    assert values("reverse", "continued") == pytest.approx([19 / 71, 0, 2 / 110])
    assert values("prompts", "paired") == pytest.approx([3 / 19, 0, 17 / 29])
    assert values("pairs", "paired") == pytest.approx(
        [8 / 44, 9 / 22, fixture()["arms"]["paired"]["timing"]["quieter"]["both"] / 14]
    )


@pytest.mark.parametrize(
    "path",
    [
        "primary.both",
        "primary.free_opposite",
        "script.cremad_DFA.pairs",
        "primary.actors",
        "timing.quieter.pairs",
        "unique.clips",
        "primary.hits",
        "unique.at_limit",
        "expressive.pairs",
    ],
)
def test_reject_corrupted_counts(path):
    record = fixture()
    target = record["arms"]["paired"]
    *prefix, key = path.split(".")
    for part in prefix:
        target = target[part]
    target[key] = 120
    with pytest.raises(ValueError):
        charts.english(record)


def test_reject_missing_control_or_bad_contrast():
    record = fixture()
    record["arms"].pop("timing")
    with pytest.raises(ValueError):
        charts.english(record)
    record = fixture()
    record["comparisons"]["paired_vs_shuffled"]["primary"]["both"]["delta"] = 0
    with pytest.raises(ValueError):
        charts.english(record)


def ratings():
    return json.loads(Path("experiments/policy/reply/score.json").read_bytes())


def test_wording_based_and_graded_measures_remain_distinct():
    panels = charts.masked(ratings(), fixture())
    assert [item["id"] for item in panels] == [
        "english_use",
        "english_ground",
        "english_supported",
        "english_usable_scripts",
    ]
    view = [{row["id"]: row["values"] for row in item["rows"]} for item in panels]
    assert view[0]["paired"][0] == 5 / 110
    assert view[0]["timing"][0] == 18 / 110
    assert view[1]["paired"][0] == 40 / 110
    assert view[1]["shuffled"][0] == 20 / 110
    assert view[2]["paired"] == [2 / 71, 0, 0]
    assert view[3]["timing"] == [17 / 31, 1 / 36, 0]


@pytest.mark.parametrize(
    "path",
    [
        "unique_graded",
        "logical_outputs",
        "arms.timing.primary.eligible",
        "arms.paired.unique.limited",
        "arms.shuffled.unique.generic",
        "arms.paired.unique_by_script.cremad_TIE.usable",
        "arms.wide.primary.hard_hit",
        "arms.text.primary.same_words",
        "arms.fixed.unique.actors",
        "comparisons.paired_vs_shuffled.unique.any_fact.higher",
        "comparisons.paired_vs_timing.unique.usable.delta",
    ],
)
def test_reject_misalignment_and_inconsistent_counts_in_masked_review(path):
    doc = ratings()
    row = doc
    *parents, key = path.split(".")
    for step in parents:
        row = row[step]
    row[key] += 1
    with pytest.raises(ValueError):
        charts.masked(doc, fixture())
