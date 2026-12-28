import json
import shutil
from pathlib import Path

import pytest

from scripts import v6_dialogue_evidence as charts

ROOT = Path("experiments/encoder_v6")


@pytest.fixture(scope="module")
def values():
    results = charts.panels(ROOT)
    assert len(results) == len({p["id"] for p in results}) == 19
    for p in results:
        assert len({row["id"] for row in p["rows"]}) == len(p["rows"])
        assert any(row["id"] == p["baseline"] for row in p["rows"])
    return {panel["id"]: {r["id"]: r["values"] for r in panel["rows"]} for panel in results}


def test_greek_folds_and_followup_are_separate(values):
    assert values["greek_held"]["ordered"] == pytest.approx(
        [0.5400662, 0.5389618, 0.5312771], abs=1e-6
    )
    assert values["greek_design"]["ordered"] == pytest.approx([0.5380648, 0.79072848], abs=1e-6)
    assert "paper" not in values["greek_held"]
    assert "paper" not in values["greek_design"]
    assert values["greek_identity"]["ordered"][:2] == pytest.approx([0.326533, 0.287576], abs=1e-6)
    assert values["greek_center"]["ordered"] == pytest.approx(
        [0.5390997, 0.6257236, 0.4952404], abs=1e-6
    )


def test_balanced_listener_domains_and_earlier_turns(values):
    assert values["ref_history"]["ordered"][0] == pytest.approx(1.2590765, abs=1e-6)
    assert values["ref_history"]["ordered"][1] == values["ref_loss"]["ordered"][0]
    assert values["ref_history"]["ordered"][2] > values["ref_history"]["ordered"][0]
    assert values["ref_majority"]["ordered"][0] == pytest.approx(0.752923, abs=1e-6)


def test_fork_decisions_remain_distinct_from_forced_choices(values):
    assert values["fork_words"]["focus"][:2] == [706 / 2528, 654 / 2528]
    assert values["fork_words"]["uniform"][0] == 605 / 2528
    assert values["fork_words"]["pitch"][0] == 772 / 2528
    assert values["fork_words"]["text"][0] == 0
    assert values["fork_readers"]["focus"] == [399 / 1264, 307 / 1264]
    assert values["fork_quality"]["focus"][0] == pytest.approx(0.3231704481, abs=1e-8)


def test_choice_generation_and_masked_review_measure_different_things(values):
    assert values["reply_decision"]["paired"] == [46 / 71, 29 / 71, 4 / 71]
    assert values["reply_useful"]["paired"] == [28 / 110, 34 / 110, 0]
    assert values["reply_useful"]["shuffled"][0] == 37 / 110
    assert values["reply_generation"]["text"][0] == 54 / 110
    assert values["reply_scale"]["ordered"][:2] == [10 / 71, 9 / 71]
    assert values["reply_scale"]["mean"][:2] == [35 / 71, 21 / 71]


def test_native_speed_is_displayed_with_exact_output_counts(values):
    assert values["native_first"]["small_folded"][0] == pytest.approx(24.8, abs=0.1)
    assert values["native_whole"]["ordered_mlx"][0] == pytest.approx(280.0, abs=0.1)
    assert values["native_exact"]["small_folded"] == [1, 48 / 50]
    assert values["native_exact"]["ordered_mlx"] == [49 / 50, 48 / 50]
    assert values["cut_count"]["bounded"] == [10 / 12, 10 / 12, 4 / 12, 7 / 12]
    assert values["cut_speed"]["whisper"][0] == pytest.approx(1031.19, abs=0.01)


@pytest.mark.parametrize(
    "key",
    [
        "resolution_predictions",
        "listener_reference_predictions",
        "contrast_objective_predictions",
        "reply_lora_small_predictions",
        "resolution_reply_predictions",
        "../policy/reply_small/content",
    ],
)
def test_reject_changed_inputs(tmp_path, key):
    root = tmp_path / "encoder_v6"
    for source in charts.FILES:
        path = root / f"{source}.json"
        path.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / f"{source}.json", path)
    assert len(charts.panels(root)) == 19
    (root / f"{key}.json").write_text("{}")
    with pytest.raises(ValueError):
        charts.panels(root)


def test_prevent_losing_folds_in_interruption_panel(tmp_path):
    data = json.loads((ROOT / "overlap_recheck.json").read_bytes())
    data["conditions"]["bounded"]["ack"]["n"] -= 1
    (tmp_path / "overlap_recheck.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        charts.cuts(tmp_path)
