import json
from pathlib import Path
from shutil import copyfile

import pytest

from scripts import v6_reasoning_progress as charts


ROOT = Path("experiments/encoder_v6")


@pytest.fixture(scope="module")
def pages():
    result = charts.panels(ROOT)
    return {panel["id"]: panel for panel in result}


def rows(pages, name):
    return {r["id"]: r for r in pages[name]["rows"]}


def test_registered_panels_have_complete_chart_fields(pages):
    ids = [name for names in charts.SUITES.values() for name in names]
    assert len(ids) == len(pages) == 20
    assert set(ids) == set(pages)
    assert {key.split("_")[0] for key in ids} == {
        "d36", "d37", "d38", "p48", "p49", "p51c", "p52", "p53", "p55"
    }
    for page in pages.values():
        keys = {row["id"] for row in page["rows"]}
        assert len(keys) == len(page["rows"])
        assert page["baseline"] in keys or page["unit"] == "pp"
        for row in page["rows"]:
            assert len(row["values"]) == len(page["metrics"]) == len(row["intervals"])
            if "paired" in row:
                assert len(row["paired"]) == len(page["metrics"])
            for interval in row["intervals"] + row.get("paired", []):
                if interval is not None:
                    assert -1 <= interval[0] <= interval[1] <= 1
    assert "/Users/" not in json.dumps(pages, allow_nan=False)


def test_replay_preserves_original_denominators_and_losses(pages):
    initial = rows(pages, "d36_saved")
    replay = rows(pages, "d38_repeat")
    extra = rows(pages, "d38_extra")
    assert initial["baseline"]["values"][0] == 5 / 48
    assert initial["pointer"]["values"] == [32 / 48, 37 / 48, 32 / 48, 14 / 16, 1 / 4]
    assert replay["baseline"]["values"] == initial["pointer"]["values"]
    assert replay["pointer"]["values"] == [44 / 48, 44 / 48, 44 / 48, 1, 3 / 4]
    assert extra["baseline"]["values"][0] == 38 / 48
    assert extra["pointer"]["values"] == [42 / 48, 43 / 48, 42 / 48, 1, 3 / 4]
    assert "6 losses" in extra["pointer"]["detail"]
    assert extra["swap"]["values"][0] == 0
    assert extra["flip"]["values"][0] == 1 / 48


def test_t4_latency_is_matched_within_each_run(pages):
    initial = rows(pages, "d36_time")
    replay = rows(pages, "d38_repeat_time")
    extra = rows(pages, "d38_extra_time")
    assert pages["d36_time"]["unit"] == "ms"
    assert initial["baseline"]["values"][:2] == pytest.approx([572.636563, 801.877098])
    assert initial["pointer"]["values"][:2] == pytest.approx([635.150489, 856.142860])
    assert replay["baseline"]["values"][:2] == pytest.approx([573.8939625, 790.9446569])
    assert "704 tokens" in replay["baseline"]["detail"]
    assert replay["pointer"]["values"][:2] == pytest.approx([558.459743, 737.8108684])
    assert extra["baseline"]["values"][3] == pytest.approx(102.7481257)
    assert extra["pointer"]["values"] == pytest.approx([555.6874915, 718.49676, 80.7089445, 122.583157, 50.283977])


def test_preview_is_text_eligibility_only(pages):
    preview = rows(pages, "d37_preview")
    assert pages["d37_preview"]["unit"] == "percent"
    assert preview["usable"]["values"] == [123 / 292, 123 / 260]
    assert preview["discard"]["values"] == [137 / 292, 137 / 260]
    assert "60/73 situations" in preview["usable"]["detail"]


def test_choices_are_clustered_separately_from_recorded_cues(pages):
    synthetic = rows(pages, "p48_scope")
    assert synthetic["attention"]["values"] == [3 / 128, 0, 0]
    assert synthetic["shuffled"]["values"][0] == 3 / 128
    assert "8 topic pairs" in synthetic["attention"]["detail"]
    assert "512/640" in synthetic["attention"]["detail"]
    recorded = rows(pages, "p48_actors")
    assert recorded["attention"]["values"][0] == 5 / 288
    assert recorded["p43_attention"]["values"][0] == 12 / 288
    assert recorded["p43_attention"]["paired"][0] == pytest.approx([0, 14 / 288])
    assert recorded["attention"]["intervals"][0] == pytest.approx([0, 10 / 288])


def test_prior_wording_reuses_the_same_recordings(pages):
    old, new = rows(pages, "p49_original"), rows(pages, "p49_wording")
    assert old["absolute"]["values"][:4] == [35 / 288, 6 / 144, 4 / 144, 1 / 144]
    assert old["hard"]["values"][0] == 6 / 288
    assert old["shuffled"]["values"][0] == 33 / 288
    assert old["shuffled"]["paired"][0] == pytest.approx([-21 / 288, 17 / 288])
    assert old["exchange"]["values"][0] == 31 / 288
    assert new["absolute"]["values"][:4] == [194 / 1152, 61 / 576, 38 / 576, 0]
    for group in (old, new):
        assert "18 reused actors · 72 recordings" in group["absolute"]["detail"]


def test_take_ties_duplicate_and_reused_five_actors(pages):
    pairs = rows(pages, "p51c_pairs")
    ordered = pairs["ordered"]
    assert ordered["values"] == pytest.approx([365.5 / 720, 365 / 719, 71.5 / 150])
    assert ordered["intervals"][1] is None
    assert pairs["literal"]["values"] == [0.5] * 3
    assert pairs["acted"]["paired"][0] == pytest.approx([-0.0069444444, 0.1013888889])
    transfer = rows(pages, "p52_five")
    assert transfer["ordered"]["values"] == [ordered["values"][2]] * 3
    assert transfer["gated"]["values"] == pytest.approx([89.5 / 150, 83.5 / 150, 74.5 / 150])
    assert transfer["gated"]["paired"][0] == pytest.approx([4 / 150, 28 / 150])
    assert transfer["gated"]["paired"][1:] == [None, None]
    assert "p=0.125" in transfer["gated"]["detail"]
    assert transfer["wave_only"]["values"][1] == pytest.approx(95.5 / 150)
    controls = rows(pages, "p52_controls")
    assert controls["ordered"]["paired"][0] == pytest.approx([-28 / 150, -4 / 150])
    assert controls["gated_permuted"]["values"][0] == pytest.approx(71.5 / 150)


def test_router_counts_all_eight_topic_pairs_and_stress_failures(pages):
    original, fresh = rows(pages, "p53_original"), rows(pages, "p53_fresh")
    assert original["routed"]["values"] == [40 / 128, 32 / 64, 20 / 64]
    assert original["outcome"]["values"][0] == 44 / 128
    assert fresh["routed"]["values"] == [76 / 128, 44 / 64, 34 / 64]
    assert fresh["routed"]["intervals"][0] == [0.421875, 0.765625]
    assert "70, 42, 74" in fresh["routed"]["detail"]
    assert fresh["outcome"]["paired"][0] == [-0.28125, -0.0625]
    stress = rows(pages, "p53_stress")
    assert stress["routed"]["values"] == [10 / 128, 0, 0, 0, 0, 0]
    assert stress["word_swap"]["paired"][3] == [0.0625, 0.53125]


def test_paired_binding_gain_changes_sign_on_reused_topics(pages):
    first, second = rows(pages, "p55_original"), rows(pages, "p55_reuse")
    assert first["linked"]["values"][:2] == [1, 576 / 1024]
    assert second["linked"]["values"][:2] == [456 / 1024, 272 / 1024]
    assert second["binder"]["values"][1] == 328 / 1024
    assert second["linked"]["values"][-1] == 22 / 128
    assert second["binder"]["paired"][-1] is None
    delta = rows(pages, "p55_change")
    assert pages["p55_change"]["unit"] == "pp"
    assert delta["p48"]["values"][1] == 288 / 1024
    assert delta["fresh"]["values"][1] == -56 / 1024
    assert delta["fresh"]["intervals"][1] == [-0.25, 0.15625]
    assert second["binder"]["paired"][1] == [-0.15625, 0.25]


def test_missing_and_modified_receipts(tmp_path):
    root = tmp_path / "encoder_v6"
    root.mkdir()
    assert charts.panels(root) == []
    folder = tmp_path / "decode" / "fact_pointer"
    folder.mkdir(parents=True)
    for name in ("result", "plan", "predictions", "inputs"):
        filename = name + ".json"
        copyfile(ROOT.parent / "decode" / "fact_pointer" / filename, folder / filename)
    assert {p["id"] for p in charts.panels(root)} == {"d36_saved", "d36_time"}
    for name in ("result", "predictions"):
        path = folder / (name + ".json")
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="Different chart source"):
            charts.panels(root)
        path.write_bytes(original)
