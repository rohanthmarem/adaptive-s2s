import json
from pathlib import Path

import pytest

from scripts import v6_language_charts as charts


def receipt(name):
    return json.loads(Path("experiments/encoder_v6", name + ".json").read_bytes())


def test_italian_split_preserves_seed_averaging_and_the_chosen_contrast():
    trial = receipt("italian_probe_test")
    recall, actor, loss = charts.italian_probes(trial)
    assert len(recall["rows"]) == 7
    assert [p["baseline"] for p in (recall, actor, loss)] == ["continued"] * 3
    assert recall["rows"][0]["values"] == pytest.approx([0.60318235, 0.6164, 0.6183], abs=0.0001)
    assert (
        recall["rows"][0]["paired"][0]
        == trial["comparisons"][trial["primary"]]["uar_plurality"]["interval95"]
    )
    assert actor["rows"][1]["values"][-1] == pytest.approx(0.661, abs=0.0001)
    assert loss["rows"][1]["values"][0] == pytest.approx(1.2568, abs=0.0001)
    assert loss["unit"] == "loss"


@pytest.mark.parametrize(
    "broken", ["seed", "aggregate", "confusion", "contrast", "labels", "denominator"]
)
def test_italian_validation_rejects_partial_or_misaligned_runs(broken):
    trial = receipt("italian_probe_test")
    row = trial["arms"]["wide.distribution"]
    if broken == "seed":
        row["seeds"]["uar_plurality"].pop()
    if broken == "aggregate":
        row["mean"]["cross_entropy"] += 0.2
    if broken == "confusion":
        row["expressed_confusion_sum"][3][0] += 1
    if broken == "contrast":
        trial["comparisons"][trial["primary"]]["uar_plurality"]["delta"] *= -1
    if broken == "labels":
        trial["classes"].reverse()
    if broken == "denominator":
        trial["actors"] -= 1
    with pytest.raises(ValueError):
        charts.italian_probes(trial)


def test_intonation_isolates_pitch_and_reuses_the_preregistered_reference():
    doc = receipt("intonation_test")["result"]
    main, separate = charts.intonation(doc)
    assert main["baseline"] == "pq"
    assert separate["baseline"] == "pitch"
    assert main["rows"][0]["values"][0] == pytest.approx(611 / 2528)
    assert main["rows"][0]["paired"][0] == doc["comparisons"]["small_mix_vs_pq"]["both"]["ci95"]
    assert (
        separate["rows"][0]["paired"][0] == doc["comparisons"]["small_mix_vs_pitch"]["both"]["ci95"]
    )
    assert next(r for r in separate["rows"] if r["id"] == "pitch")["values"][0] == pytest.approx(
        833 / 2528
    )
    doc["criteria"]["credit_learned"] = True
    with pytest.raises(ValueError):
        charts.intonation(doc)


def test_translation_separates_the_free_output_from_candidate_scoring():
    doc = receipt("prosem_translation_test")
    words, ranking, content = charts.translations(doc)
    assert words["baseline"] == ranking["baseline"] == "randomized"
    assert words["rows"][0]["values"][:2] == pytest.approx([376 / 2528, 239 / 2528])
    assert ranking["rows"][0]["values"][0] == pytest.approx(291 / 2528)
    assert content["rows"][0]["values"][:2] == pytest.approx([0.33348, 0.47665], abs=0.00001)
    assert (
        words["rows"][0]["paired"][0] == doc["comparisons"]["pq_minus_randomized"]["global"]["ci"]
    )
    assert (
        ranking["rows"][0]["paired"][0]
        == doc["comparisons"]["pq_minus_randomized"]["likelihood"]["ci"]
    )


@pytest.mark.parametrize(
    "mutant", ["arm", "metric", "mean", "predicate", "shared", "control", "reader"]
)
def test_translation_rejects_inconsistent_counts_and_controls(mutant):
    doc = receipt("prosem_translation_test")
    if mutant == "arm":
        del doc["pooled"]["contour"]
    if mutant == "metric":
        doc["pooled"]["pq"]["likelihood"]["global"] += 1
    if mutant == "mean":
        doc["pooled"]["wide"]["free"]["mean_chrf"] += 0.1
    if mutant == "predicate":
        doc["comparisons"]["pq_minus_randomized"]["global"]["wins"] += 1
    if mutant == "shared":
        doc["pooled"]["small"]["free"]["shared_rows"] -= 1
    if mutant == "control":
        for group in (doc["speakers"]["FEMALE"], doc["pooled"]):
            group["text"]["free"]["global"] += 1
    if mutant == "reader":
        doc["speakers"]["MALE"]["continued"]["phrases"] -= 1
    with pytest.raises(ValueError):
        charts.translations(doc)


def test_two_independent_cpu_limits_and_all_prompts():
    import json
    from copy import deepcopy
    from pathlib import Path

    import pytest

    from scripts.v6_language_charts import apple_decode

    root = Path("experiments/encoder_v6")
    original = json.loads((root / "apple_dev.json").read_bytes())
    other = json.loads((root / "apple_threads_dev.json").read_bytes())
    speed, match = apple_decode(original, other)
    assert speed["unit"] == "ms"
    assert match["unit"] == "percent"
    assert len(speed["rows"]) == 4
    assert speed["rows"][0]["values"][0] == 1000 * original["result"]["all"]["full_s"]["torch"]
    assert speed["rows"][2]["values"][0] == 1000 * other["result"]["all"]["full_s"]["torch"]
    assert match["rows"][0]["values"][0] == original["result"]["same_tokens"] / 32
    assert match["rows"][1]["values"][0] == other["result"]["same_tokens"] / 32
    for mutate in (
        lambda x: x["original"].pop(),
        lambda x: x["result"].update(same_tokens=1),
        lambda x: x["result"]["all"]["full_s"].update(torch=0),
        lambda x: x["result"]["by_arm"]["audio"].update(pairs=10),
        lambda x: x["result"]["all"].update(count=31),
        lambda x: x["result"].update(passed=not x["result"]["passed"]),
        lambda x: x["result"]["all"]["cpu_s"].update(mlx=float("inf")),
    ):
        trial = deepcopy(other)
        mutate(trial)
        with pytest.raises(ValueError):
            apple_decode(original, trial)
