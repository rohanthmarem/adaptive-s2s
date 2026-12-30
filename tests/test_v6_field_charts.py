import json
from pathlib import Path

import pytest

from scripts import v6_field_charts as charts

ROOT = Path("experiments/encoder_v6")


@pytest.fixture(scope="module")
def pages():
    views = charts.panels(ROOT)
    by_id = {item["id"]: item for item in views}
    ids = [key for keys in charts.SUITES.values() for key in keys]
    assert sorted(ids) == sorted(by_id) and len(ids) == len(views)
    assert "/Users/" not in json.dumps(views, allow_nan=False)
    for view in views:
        assert view["baseline"] in {row["id"] for row in view["rows"]}
        assert len({row["id"] for row in view["rows"]}) == len(view["rows"])
        for row in view["rows"]:
            assert len(row["values"]) == len(view["metrics"])
            if view["unit"] == "percent":
                assert all(0 <= v <= 1 for v in row["values"])
    return by_id


def values(pages, view, model):
    return next(r["values"] for r in pages[view]["rows"] if r["id"] == model)


def test_speaker_means_do_not_use_pooled_pairs_or_clip_classification(pages):
    assert values(pages, "sina_pairs", "gated") == pytest.approx(
        [0.6562698863, 0.6480357143]
    )
    assert values(pages, "sina_pairs", "text") == [0.5, 0.5]
    assert values(pages, "sina_uar", "gated") == pytest.approx(
        [0.6783352294, 0.7303258145]
    )


def test_language_tests_keep_actors_and_clips_separate(pages):
    assert values(pages, "lang_hold", "gated") == pytest.approx(
        [
            0.9042395726937829,
            0.5935,
            0.9099065420560748,
            0.5934999999999999,
            0.9092118884705727,
            0.5662931455354082,
        ]
    )
    assert values(pages, "lang_random", "gated") != values(pages, "lang_hold", "gated")
    assert "teacher" in {r["id"] for r in pages["lang_hold"]["rows"]}


def test_readers_share_the_same_late_baseline(pages):
    assert pages["view_loss"]["unit"] == "loss"
    assert values(pages, "view_loss", "late")[0] == pytest.approx(1.111250923)
    assert values(pages, "view_hits", "discarded")[0] == pytest.approx(0.8213193)
    assert values(pages, "projection_far", "late")[0] == pytest.approx(0.5303497537)
    assert (
        values(pages, "view_loss", "consensus")[0]
        > values(pages, "view_loss", "late")[0]
    )


def test_no_missing_response_exclusion_or_swapped_pair_reversal(pages):
    assert values(pages, "p83b_match", "full")[:2] == pytest.approx([4 / 48, 10 / 48])
    assert values(pages, "p83b_match", "p40")[0] == 0
    assert values(pages, "p84_support", "shared") == pytest.approx(
        [406 / 1536, 31 / 768, 375 / 768, 74 / 768]
    )
    assert values(pages, "p84_support", "P77_P79")[-1] == pytest.approx(656 / 768)


def test_transfer_denominator_is_dialogue_weighted_and_a_new_panel(pages):
    assert values(pages, "native_four", "linked")[:2] == pytest.approx(
        [0.1623853211, 0.90]
    )
    assert values(pages, "native_four", "p87_shared")[:2] == [0, 0]
    assert values(pages, "donor_four", "linked")[:2] == pytest.approx(
        [0.0775229358, 0.44]
    )
    assert values(pages, "donor_four", "no_keys")[:2] == pytest.approx(
        [0.1165137615, 0.60]
    )
    assert values(pages, "donor_dev", "linked")[0] == pytest.approx(0.058139535)
    assert "oracle" not in {r["id"] for r in pages["donor_four"]["rows"]}


def test_refuse_changed_receipts_before_interpreting_scores(tmp_path):
    name = next(iter(charts.REPORTS))
    path = tmp_path / "encoder_v6" / name
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    with pytest.raises(ValueError, match="Changed"):
        charts.panels(tmp_path / "encoder_v6")
