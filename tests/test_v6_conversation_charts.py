import json
from pathlib import Path
from shutil import copyfile

import pytest

from scripts import v6_conversation_charts as charts

ROOT = Path("experiments/encoder_v6")


@pytest.fixture(scope="module")
def view():
    panels = charts.panels(ROOT)
    assert {x["id"] for x in panels} == {
        key for keys in charts.SUITES.values() for key in keys
    }
    assert all(x["baseline"] in {r["id"] for r in x["rows"]} for x in panels)
    return {x["id"]: {r["id"]: r["values"] for r in x["rows"]} for x in panels}


def test_incomplete_pairs_stay_in_denominator(view):
    assert view["tone_dev"]["context"] == pytest.approx([281 / 438, 104 / 438])
    assert view["tone_later"]["context"][0] == 97 / 438
    assert view["tone_later"]["shuffled"][0] == 17 / 438
    assert view["tone_later"]["readout"][0] == 19 / 438
    assert view["tone_fusion_dev"]["p40"] == pytest.approx([125 / 438, 99 / 438])
    assert view["tone_stop_dev"]["p47"] == pytest.approx([244 / 292, 6543 / 30636])


def test_quartets_eight_way_and_twelve_way_remain_separate(view):
    assert view["reversal_dev"]["dpo"][0] == 2 / 32
    assert view["ground_dev"]["attention"] == pytest.approx(
        [28 / 36, 92 / 96, 131 / 192]
    )
    assert view["rule_dev"]["attention"][0] == pytest.approx(94 / 144)
    assert view["rule_dev"]["reader"][0] == pytest.approx(19 / 144)
    assert view["free_dev"]["attention"][:2] == pytest.approx([0.0, 128 / 384])


def test_oracle_and_recorded_separate(view):
    assert view["license_dev"]["gated"][0] == pytest.approx(12 / 288)
    assert view["license_dev"]["oracle"] == [0.0, 1.0, 0.5]


def test_prefix_reuse_charges_setup_once(view):
    assert view["decode_prefill"]["cached"] == pytest.approx([74.172611, 94.5681001])
    assert view["decode_cost"]["cached"] == pytest.approx([2.846195398, 3.766912137])


def test_missing_panel_and_tampering(tmp_path):
    root = tmp_path / "encoder_v6"
    root.mkdir()
    assert charts.panels(root) == []
    for key in ("predictions", "validation"):
        name = "grounded_" + key + ".json"
        copyfile(ROOT / name, root / name)
    assert len(charts.panels(root)) == 1
    data = root / "grounded_validation.json"
    raw = json.loads(data.read_bytes())
    raw["result"]["arms"]["attention"]["mean"]["slices"]["both"]["groups"] = 9
    data.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        charts.panels(root)
    copyfile(ROOT / data.name, data)
    (root / "grounded_predictions.json").write_text("{}")
    with pytest.raises(ValueError):
        charts.panels(root)
