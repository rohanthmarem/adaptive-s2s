import json
import shutil
from pathlib import Path

import pytest

from scripts import v6_listening_checks_charts as charts

ROOT = Path("experiments/encoder_v6")


def indexed():
    pages = charts.panels(ROOT)
    assert len({x["id"] for x in pages}) == len(pages)
    for page in pages:
        ids = [r["id"] for r in page["rows"]]
        assert page["baseline"] in ids and len(set(ids)) == len(ids)
    return {p["id"]: {r["id"]: r for r in p["rows"]} for p in pages}


def test_persian_uses_unweighted_recall_and_all_published_repetitions():
    shown = indexed()
    scores = shown["shemo_frozen"]
    assert scores["gated"]["values"] == pytest.approx([0.53333, 0.5355, 0.5828, 0.5274], abs=0.0001)
    assert scores["mv_wide"]["values"] == pytest.approx(
        [0.4496, 0.4044, 0.4623, 0.3913], abs=0.0001
    )
    assert "+8.37" in scores["mv_wide"]["detail"] and "+5.94" in scores["mv_wide"]["detail"]
    assert "+10.77" in scores["mv_wide"]["detail"]
    assert scores["guided_medium232"]["values"][0] == pytest.approx(0.4112, abs=0.0001)
    assert "paper" not in scores
    assert shown["shemo_recall"]["gated"]["values"] == pytest.approx(
        [0.6018, 0.6656, 0.3393, 0.5564, 0.3149, 0.7219], abs=0.0001
    )
    assert scores["foreign"]["values"][0] < scores["gated"]["values"][0]


def test_calm_and_neutral_keep_separate_populations():
    values = indexed()["calm_neutral"]
    assert values["gated"]["values"] == pytest.approx(
        [10 / 10800, 0.39861, 0.8484, 0.80483], abs=0.0001
    )
    assert values["anchor"]["values"] == pytest.approx([0.6844, 0.4933, 0.5936, 0.057], abs=0.0003)
    assert values["excess"]["values"] == pytest.approx([0.3052, 0.4976, 0.6562, 0.2323], abs=0.0002)
    assert values["foreign"]["values"][1] > values["excess"]["values"][1]


def test_contrastive_decoding_scores_paired_success_and_counts_changes():
    values = indexed()["reply_guidance"]
    assert values["small"]["values"] == [46 / 71, 29 / 71]
    assert values["wf_gated"]["values"] == [42 / 71, 25 / 71]
    assert "109/110" in values["wf_gated"]["detail"]
    assert values["permuted"]["values"] == [43 / 71, 34 / 71]
    assert values["silent"]["values"] == [48 / 71, 23 / 71]


@pytest.mark.parametrize(
    ("name", "path", "bad"),
    [
        ("persian_test", "predictions", "other"),
        ("persian_test", "previous_overlap", 0),
        ("persian_test", "speakers", 86),
        ("persian_test", "external_paper/ua", 0.66),
        ("persian_test", "models/mv_wide/self/uar", 0.9),
        ("persian_test", "models/gated/self/accuracy", 0.9),
        ("persian_test", "models/gated/self/recall/1", 0.4),
        ("persian_test", "models/gated/self/confusion/2/1", 2),
        ("persian_test", "models/gated/self/seed_uar/0", 0.9),
        ("persian_test", "contrasts/mv_wide/delta", 0.08),
        ("persian_test", "contrasts/raw/interval", [0.5, 0.4]),
        ("persian_test", "contrasts/foreign/seed/0", 0.5),
        ("calm_specialist_test", "listener/neutral/anchor/italian/clips", 232),
        ("calm_specialist_test", "gate/calm", 0.9),
        ("calm_history_test", "gate/neutral", 0),
        ("calm_history_test", "morgan/eight/foreign/mean", 0),
        ("calm_history_test", "morgan/actors", 8),
        ("guidance_test", "design", "other"),
        ("guidance_test", "arms/legacy/primary/both", 44),
        ("guidance_test", "effects/legacy/primary/free/wins", 15),
        ("guidance_test", "versus_legacy/wf_gated/identical_text", 111),
    ],
)
def test_reject_inconsistent_chart_inputs(tmp_path, name, path, bad):
    for key in charts.FILES:
        shutil.copy2(ROOT / (key + ".json"), tmp_path)
    file = tmp_path / (name + ".json")
    obj = json.loads(file.read_text())
    target = obj
    *fields, leaf = path.split("/")
    for key in fields:
        target = target[int(key) if isinstance(target, list) else key]
    target[int(leaf) if isinstance(target, list) else leaf] = bad
    file.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        charts.panels(tmp_path)


def test_acoustic_templates_require_unshuffled_listener_and_oracle_controls():
    values = indexed()["reply_centroids"]
    assert values["small"]["values"] == [46 / 71, 29 / 71]
    assert values["wf_gated"]["values"] == [45 / 71, 27 / 71]
    assert "108/110" in values["wf_gated"]["detail"]
    assert values["permuted"]["values"] == [18 / 71, 15 / 71]
    assert values["oracle"]["values"] == [57 / 71, 31 / 71]
    assert values["uniform"]["values"] == [0, 0]
    assert values["clocked"]["values"] == [39 / 71, 32 / 71]
    assert values["energy_only"]["values"] == [0, 1 / 71]
    assert values["time_reversed"]["values"] == [39 / 71, 34 / 71]


@pytest.mark.parametrize(
    ("path", "bad"),
    [
        ("lock", "different"),
        ("reference", "unknown"),
        ("design", "other"),
        ("recognition/oracle/correct", 109),
        ("versus_legacy/historical_small/identical_text", 109),
        ("arms/permuted/primary/pairs", 70),
        ("effects/legacy/primary/free/delta", 0.1),
        ("effects/legacy/expressive/free/delta", 0.1),
    ],
)
def test_reject_inconsistent_template_controls(tmp_path, path, bad):
    test_reject_inconsistent_chart_inputs(tmp_path, "speech_centroids_test", path, bad)
