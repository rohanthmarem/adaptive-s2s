import json
import shutil
from pathlib import Path

import pytest

from scripts import v6_scaling_charts as charts

ROOT = Path("experiments/encoder_v6")


@pytest.fixture(scope="module")
def charts_by_id():
    rows = charts.panels(ROOT)
    assert len(rows) == len({p["id"] for p in rows}) == 13
    for group in rows:
        keys = [r["id"] for r in group["rows"]]
        assert len(keys) == len(set(keys))
        assert group["baseline"] in keys
    return {p["id"]: {r["id"]: r["values"] for r in p["rows"]} for p in rows}


def test_shared_text_nested_split(charts_by_id):
    amounts = charts_by_id["savee_shared"]
    assert amounts["wide_delta"] == pytest.approx([96 / 252, 101 / 252, 106 / 252, 113 / 252])
    assert amounts["guided_medium232"] == pytest.approx([88 / 252, 88 / 252, 87 / 252, 126 / 252])
    assert amounts["emotion2vec_base"][0] == pytest.approx(69 / 252)
    assert charts_by_id["savee_actors"]["emotion2vec_base"][0] == pytest.approx(
        0.82778, abs=0.00001
    )
    assert charts_by_id["savee_clips"]["emotion2vec_base"][0] == pytest.approx(0.83472, abs=0.00001)


def test_listener_and_intended_class_stay_separate(charts_by_id):
    assert charts_by_id["polish_width"]["wide_delta"][0] == pytest.approx(0.558, abs=0.0001)
    assert charts_by_id["hearing_loss"]["adapted_fused"][0] == pytest.approx(1.202016, abs=0.00001)
    assert charts_by_id["hearing_controls"]["wide_delta"][0] == pytest.approx(1.195382, abs=0.00001)
    assert charts_by_id["hearing_controls"]["wide_delta"][1] > 1.208
    assert charts_by_id["hearing_agreement"]["adapted_fused"][0] < 1


def test_clocks_are_in_milliseconds(charts_by_id):
    assert charts_by_id["hearing_cost"]["live"] == pytest.approx(
        [18.588854, 23.05475, 27.930084, 35.074541]
    )
    assert charts_by_id["cpu_speech"]["stock"][0] == pytest.approx(5071.525917)
    assert charts_by_id["cpu_text"]["dot"][0] == pytest.approx(3584, abs=1)
    assert charts_by_id["cpu_first"]["speech_dot"][0] > charts_by_id["cpu_first"]["speech_stock"][0]


def test_rows_and_decision_units(charts_by_id):
    assert charts_by_id["korean_joint"]["joint"][0] == pytest.approx(2323 / 7584)
    assert charts_by_id["korean_joint"]["base"][0] == pytest.approx(2335 / 7584)
    assert charts_by_id["korean_joint"]["joint"][1] == pytest.approx(2445 / 7584)
    assert charts_by_id["stress_calibration"]["wide"][0] == pytest.approx(444 / 474)


@pytest.mark.parametrize(
    "name",
    [
        "surrey_predictions",
        "assignment_second_predictions",
        "chunk_listener_predictions",
        "innovation_predictions",
        "fused_listener_plan",
    ],
)
def test_source_change(tmp_path, name):
    root = tmp_path / "encoder_v6"
    for stem in charts.FILES:
        p = root / (stem + ".json")
        p.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / (stem + ".json"), p)
    assert len(charts.panels(root)) == 13
    (root / (name + ".json")).write_bytes(b"{}")
    with pytest.raises(ValueError):
        charts.panels(root)


def test_missing_clips_rejected(tmp_path):
    data = json.loads((ROOT / "surrey_test.json").read_bytes())
    data["modes"]["unseen"]["arms"]["wide_delta"]["shared"]["n"] -= 1
    (tmp_path / "surrey_test.json").write_text(json.dumps(data))
    for name in ("surrey_plan", "surrey_predictions"):
        shutil.copy(ROOT / (name + ".json"), tmp_path)
    with pytest.raises(ValueError):
        charts.surrey(tmp_path)
