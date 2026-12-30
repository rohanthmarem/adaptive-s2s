import json
from pathlib import Path

import pytest

from scripts import v6_decision_charts as charts

ROOT = Path("experiments/encoder_v6")


@pytest.fixture(scope="module")
def pages():
    return {x["id"]: x for x in charts.panels(ROOT)}


def rows(pages, name):
    return {row["id"]: row["values"] for row in pages[name]["rows"]}


def test_each_registered_panel_is_unique_complete_and_exportable(pages):
    ids = [name for group in charts.SUITES.values() for name in group]
    assert len(pages) == len(ids) == 20
    assert set(ids) == set(pages)
    assert "/Users/" not in json.dumps(pages, allow_nan=False)
    for info in pages.values():
        data = rows(pages, info["id"])
        assert len(data) == len(info["rows"])
        assert info["baseline"] in data
        for row in info["rows"]:
            assert len(row["values"]) == len(row["intervals"]) == len(info["metrics"])
            assert all(0 <= x <= 1 for x in row["values"])
            for index, ci in enumerate(row["intervals"]):
                if ci is not None:
                    assert 0 <= ci[0] <= row["values"][index] <= ci[1] <= 1


def test_supplied_topics_are_distinct_from_learned_selection(pages):
    lookup = rows(pages, "p50_lookup")
    assert lookup["full"][0] == 3 / 128
    assert lookup["routed"][0] == 40 / 128
    assert lookup["matched"][0] == 82 / 128
    assert lookup["reader"][0] == 124 / 128
    assert rows(pages, "p50_alias")["routed"] == [10 / 128, 0]


def test_group_counts_do_not_mix_real_and_supplied_acts(pages):
    acts = rows(pages, "p54_acts")
    assert acts["continuous"][0] == 1304 / 2688
    assert acts["marginal"][0] == 1876 / 2688
    assert acts["parsed_full"][0] == acts["marginal"][0]
    assert rows(pages, "p70_oof")["semantic"] == [12932 / 15984]
    natural = rows(pages, "p81_natural")
    assert natural["P60"][0] == natural["P78"][0] == 0
    assert natural["P74B"][:3] == [4122 / 10752, 908 / 10752, 0]
    assert natural["factor"][:3] == [5626 / 10752, 2796 / 10752, 4440 / 21504]
    assert natural["shuffled"][2] == 8850 / 21504
    assert rows(pages, "p81_original")["factor"][0] == 1876 / 2688
    assert rows(pages, "p81_transfer")["P62"][-1] == 24484 / 64512
    assert natural["P60"][-1] == 23854 / 64512
    assert rows(pages, "p81_transfer")["P74B"][0] == 6530 / 10752
    assert rows(pages, "p81_oracles")["oracle_override"][0] == 1408 / 1536


def test_perception_and_rule_transfer_stay_separate(pages):
    assert rows(pages, "p57_cue")["matched"][0] == 30 / 36
    assert rows(pages, "p59_cue")["matched"][0] == 85 / 96
    assert rows(pages, "p79_original")["P58"][0] == 8 / 288
    assert rows(pages, "p79_novel")["P58"][0] == 960 / 1152
    assert rows(pages, "p79_original")["P68"][1] == 104 / 144
    assert rows(pages, "p79_original")["P79"][1] == 91 / 144
    shifted = rows(pages, "p79_transfer")
    assert shifted["P58"][0] == 594 / 5760
    assert shifted["P68"][:2] == [114 / 5760, 28 / 3840]
    assert shifted["matched"][:2] == [352 / 5760, 182 / 3840]
    assert shifted["oracle_support"][0] == 1530 / 5760


def test_grounded_and_missing_answers_have_separate_bases(pages):
    assert rows(pages, "p73_copy")["p63_contrast"][0] == 130 / 384
    assert rows(pages, "p73_copy")["span"][0] == 320 / 384
    assert rows(pages, "p77_missing")["true"][0] == 128 / 128
    assert rows(pages, "p77_missing")["p73"][0] == 120 / 128
    assert (
        rows(pages, "p82_transfer")["supported"] == rows(pages, "p82_transfer")["plain"]
    )
    assert rows(pages, "p82_transfer")["plain"][0] == 96 / 1728
    assert rows(pages, "p73_d38")["span"] == [1, 1]


def test_style_and_aeq_are_distinct_transfer_populations(pages):
    assert rows(pages, "p80_style")["full"][0] == 40 / 83
    assert rows(pages, "p80_style")["soft"][0] == 51 / 83
    assert rows(pages, "aeq_hear")["gated"][0] == 52 / 107
    assert rows(pages, "aeq_hear")["wide"][0] == 38 / 107
    assert rows(pages, "aeq_reply")["gated"] == [9 / 107, 14 / 107, 2 / 107]
    assert rows(pages, "aeq_reply")["true_cue"][0] == 15 / 107


@pytest.mark.parametrize("change", ["absent", "drift"])
def test_incomplete_and_changed_scores_cannot_substitute_for_controls(tmp_path, change):
    if change == "drift":
        (tmp_path / "topic_binding_validation.json").write_text("{}")
    with pytest.raises((FileNotFoundError, ValueError)):
        charts.panels(tmp_path)
