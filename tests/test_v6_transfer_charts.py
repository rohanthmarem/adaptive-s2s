import json
from pathlib import Path

import pytest

from scripts import v6_transfer_charts as panels

ROOT = Path("experiments/encoder_v6")


def sample(name):
    return json.loads((ROOT / f"{name}.json").read_bytes())


def by_key(items, key):
    target = next(section for section in items if section["id"] == key)
    return {r["id"]: r["values"] for r in target["rows"]}


def test_register_separate_populations_and_splits():
    pages = panels.charts(ROOT)
    assert len({s["id"] for s in pages}) == len(pages)
    assert by_key(pages, "pw_split")["continued"] == pytest.approx([0.854583333, 0.712361111])
    assert "published" not in by_key(pages, "pw_speakers")
    assert by_key(pages, "bn_transfer")["wide.shared.12"][0] == pytest.approx(0.5364176)
    assert by_key(pages, "bn_contrast")["wide.shared.12"] == pytest.approx(
        [0.961, 0.288], abs=0.0006
    )
    assert by_key(pages, "bn_cost")["wide.shared.4"][0] == pytest.approx(1.934368)
    assert by_key(pages, "exits_loss")["wide.shared.4"][0] == pytest.approx(1.2901, abs=0.0001)
    assert by_key(pages, "merged_loss")["wide.both.12"][0] == pytest.approx(1.1806037977)
    assert by_key(pages, "exits_time")["wide.shared.8"][0] == pytest.approx(1.34797335)
    assert by_key(pages, "exits_quality")["wide.shared.12"][0] == pytest.approx(0.7729566)


def test_keep_native_actors_and_eligible_groups_separate():
    doc = sample("subesco_test")
    doc["panel"]["eligible_pairs"] = 21000
    with pytest.raises(ValueError):
        panels.bengali(doc)


def test_missing_tick_and_split_mapping_are_detected():
    doc = sample("exits_runtime_test")
    doc["models"]["wide.shared.8"]["timing"]["ticks"] -= 1
    with pytest.raises(ValueError):
        panels.runtime(doc)
    doc = sample("paper_width_test")
    del doc["speaker"]["models"]["joint"]
    with pytest.raises(ValueError):
        panels.paper(doc)


def test_links_verified_before_publishing(tmp_path):
    doc = sample("subesco_test")
    (tmp_path / "subesco_listener_panel.json").write_text("{}")
    (tmp_path / "subesco_test.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="subesco_listener_panel"):
        panels.charts(tmp_path)
