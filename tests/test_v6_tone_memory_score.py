import copy
import json
from unittest.mock import patch

import numpy as np
import pytest

from scripts import v6_licensed_choice as p45
from scripts import v6_tone_memory_capture as capture
from scripts import v6_tone_memory_data as data
from scripts import v6_tone_memory_fit as fit
from scripts import v6_tone_memory_score as score


def oracle(blocks):
    target = np.zeros((blocks, 21, 2, 2), np.int8)
    for h in range(16):
        topic = h // 8
        neutral = (h >> 2) & 1
        target[:, h, topic, :] = (neutral, 1 - neutral)
        target[:, h, 1 - topic, :] = (h >> 1) & 1
    target[:, 17:20:2] = 1
    target[:, 20] = -1
    return target


def prediction_grid(missing=0):
    grids = {}
    for name, blocks in (("p45", 1), ("novel", 4)):
        shape = (18, blocks, 21, 2, 2)
        available = np.ones(shape, bool)
        available[:missing] = False
        signed = np.where(oracle(blocks) > 0, 1, -1)
        gains = np.asarray([-1, -1, 4], np.float32).reshape(3, 1, 1, 1, 1, 1)
        base = np.broadcast_to(signed, shape).astype(np.float32) * gains
        base[:, ~available] = 0
        arms = {}
        for key in capture.ARMS:
            values = np.zeros_like(base)
            if key in ("absolute", "other_actor", "other_words"):
                values = base.copy()
            if key == "exchange":
                values = base[..., ::-1].copy()
            if key == "words_swapped":
                values = base[..., ::-1, :].copy()
            arms[key] = {"margins": values, "available": available.copy()}
        grids[name] = arms
    return grids


def coverage():
    return {
        "actors": 18, "actors_with_probes": 18, "probes": 72, "expected_probes": 72,
        "unpaired_probe_clips": 0, "missing_probe_clips": 0, "prefix_pairs": 36,
        "missing_prefix_clips": 0, "complete_prefix_actors": 18, "complete_ticks": 1000,
        "hard_abstentions": 0, "pairs_by_script": {"IOM": 18, "ITH": 18},
    }


@pytest.fixture(scope="module")
def ideal():
    with (
        patch.object(capture, "frozen", side_effect=AssertionError),
        patch.object(fit, "exported", side_effect=AssertionError),
        patch.object(fit.inputs, "load_bank", side_effect=AssertionError),
    ):
        return score.evaluate(prediction_grid())


@pytest.mark.parametrize("name,blocks", [("p45", 1), ("novel", 4)])
def test_actor_metrics_are_applied_after_the_mean_margin(ideal, name, blocks):
    panel = ideal["panels"][name]
    targets, frames = score._key(name)
    np.testing.assert_array_equal(targets, oracle(blocks))
    assert frames.all()
    assert panel["copy_both_frames"]["both_valid"] == 42 * blocks
    reader = panel["arms"]["absolute"]
    for key, total in (
        ("strict4", 288), ("joint8", 144), ("reversal4", 144), ("exception4", 72),
        ("checkerboard", 144), ("agreement", 144), ("licensed", 576), ("fixed", 576),
        ("exception", 288), ("scored", 1440),
    ):
        row = reader["metrics"][key]
        assert row == {"hits": total * blocks, "n": total * blocks, "rate": 1.0, "per_seed": [0, 0, total * blocks]}
        assert reader["actor_intervals"][key] == {"estimate": 1.0, "low": 1.0, "high": 1.0}
    assert reader["ties"]["hits"] == 0
    assert reader["availability"]["n"] == 1512 * blocks
    assert reader["sensitivity"]["licensed"]["conditional_rate"] == 1
    assert reader["sensitivity"]["fixed"]["conditional_rate"] == 0
    assert reader["sensitivity"]["exception"]["conditional_rate"] == 0
    assert reader["sensitivity"]["no_rule"]["conditional_rate"] == 0
    assert reader["unique_clips"] == 72 and reader["complete_pairs"] == 36
    for key in ("IOM", "ITH", "NEU", "SAD"):
        slices = reader["by_script_and_voice"][key]
        assert slices["scored"]["hits"] == 720 * blocks
        assert slices["licensed"]["hits"] == 288 * blocks
    assert set(panel["absolute_minus"]) == {"constant", "hard", "shuffled", "exchange", "neutral", "off", "words_swapped"}
    assert all(delta["strict4"]["low"] == 1 for delta in panel["absolute_minus"].values())
    assert ideal["evidence"]["passed"] and not ideal["promotion"]


def test_logical_baseline_fixed_voice_and_script_controls_have_distinct_signatures(ideal):
    arms = ideal["panels"]["p45"]["arms"]
    assert set(arms) == set(capture.ARMS) | {"neutral_rule"}
    logical = arms["neutral_rule"]
    assert logical["metrics"]["strict4"]["hits"] == 0
    assert logical["metrics"]["licensed"]["rate"] == 0.5
    assert logical["metrics"]["fixed"]["rate"] == logical["metrics"]["exception"]["rate"] == 1
    assert logical["metrics"]["scored"]["rate"] == 0.8
    assert not logical["metrics"]["scored"]["per_seed"]
    assert logical["sensitivity"]["no_rule"]["conditional_rate"] is None
    exchanged = arms["exchange"]["metrics"]
    assert exchanged["licensed"]["hits"] == 0 and exchanged["fixed"]["rate"] == 1
    assert exchanged["licensed_flip"]["rate"] == 1
    swapped = arms["words_swapped"]["metrics"]
    assert swapped["checkerboard"]["hits"] == 0 and swapped["agreement"]["rate"] == 1
    assert swapped["fixed_flip"]["rate"] == 1 and swapped["licensed_flip"]["hits"] == 0
    assert arms["off"]["ties"]["hits"] == 1512
    assert arms["off"]["metrics"]["fixed"]["rate"] == 0.5
    assert arms["off"]["metrics"]["reversal4"]["hits"] == 0


def test_paired_grouping_matches_independent_p45_scorer_on_sparse_noisy_decisions():
    rng = np.random.default_rng(139)
    decisions = rng.integers(-2, 2, (4, 18, 4, 21, 2, 2), dtype=np.int8)
    report, counts = score._measure(decisions, np.zeros_like(decisions, bool), oracle(4))
    for a in range(18):
        reference, _ = p45._measure(decisions[:, a])
        for key, panel in reference["metrics"].items():
            assert counts[key][a] == panel["per_seed"][0]
    grouped, _ = p45._measure(decisions.reshape(4, 72, 21, 2, 2))
    for key, original in grouped["metrics"].items():
        row = report["metrics"][key]
        assert [row["hits"], *row["per_seed"]] == original["per_seed"]
        assert row["n"] == original["n"]
    for key, original in grouped["sensitivity"].items():
        row = report["sensitivity"][key]
        assert [row["incomplete"], *row["per_seed_incomplete"]] == original["incomplete"]
        assert [row["conditional_rate"], *row["per_seed_conditional_rate"]] == original["per_seed_rate"]


def test_all_slots_count_when_actors_or_decisions_are_missing():
    grids = prediction_grid(2)
    for name, table in grids.items():
        hard = table["hard"]
        hard["margins"] = table["absolute"]["margins"].copy()
        hard["available"][2, :, :, 1, 1] = False
        hard["margins"][:, ~hard["available"]] = 0
    result = score.evaluate(grids)
    for name, blocks in (("p45", 1), ("novel", 4)):
        panel = result["panels"][name]
        absolute, hard = (panel["arms"][k] for k in ("absolute", "hard"))
        assert absolute["unique_actors"] == 16 and hard["unique_clips"] == 63
        assert absolute["metrics"]["strict4"]["n"] == blocks * 288
        assert absolute["metrics"]["strict4"]["hits"] == blocks * 256
        assert hard["metrics"]["strict4"]["hits"] == blocks * 240
        assert hard["sensitivity"]["licensed"]["incomplete"] == blocks * 40
        assert hard["sensitivity"]["licensed"]["conditional_rate"] == 1
        assert hard["ties"]["hits"] == 0
        assert panel["absolute_minus"]["hard"]["strict4"]["estimate"] == 1 / 18
        assert panel["absolute_minus"]["hard"]["strict4"]["low"] == 0
    assert not result["evidence"]["passed"]


def test_unscored_no_rule_flips_are_reported_without_changing_any_accuracy():
    target, frames = score._key("p45")
    item = prediction_grid()["p45"]["absolute"]
    item["margins"][:, :, :, -1, :, 1] = 1
    played, ties = score._play("absolute", item, target, frames)
    result, _ = score._measure(played, ties, target)
    assert result["metrics"]["scored"]["hits"] == 1440
    assert result["sensitivity"]["no_rule"]["flips"] == 36
    assert result["metrics"]["strict4"]["rate"] == 1


def test_fp32_cancellation_defaults_to_go_only_on_available_rows():
    item = prediction_grid(1)["p45"]["absolute"]
    index = (1, 0, 0, 0, 0)
    item["margins"][(slice(None), *index)] = (2**24, 1, -(2**24))
    values, ties = score._play("absolute", item, *score._key("p45"))
    assert values[(slice(None), *index)].tolist() == [0, 1, 1, 0]
    assert ties[(slice(None), *index)].tolist() == [True, False, False, False]
    assert not ties[:, 0].any()
    assert np.all(values[:, 0] == score.MISSING)


def test_registered_counts_match_masks_and_public_projection_excludes_identifiers():
    table = prediction_grid()["p45"]
    info = coverage()
    assert score._coverage(info | {"actor_id": "sensitive"}, table) == info
    for row in (
        {"hard_abstentions": 1}, {"missing_probe_clips": 1}, {"probes": 71},
        {"actors": 17}, {"actors_with_probes": 17}, {"complete_ticks": 1.5},
        {"pairs_by_script": {"IOM": 15, "ITH": 21}},
    ):
        with pytest.raises(ValueError):
            score._coverage(info | row, table)


def test_bad_number_counts_as_a_failure_even_if_the_action_is_right():
    render = data.reply

    def broken(prompt, ask):
        if ask:
            return "Would you like to collect folder 787?"
        return render(prompt, ask)

    with patch.object(data, "reply", side_effect=broken):
        target, frames = score._key("novel")
    assert frames[..., 0].all() and not frames[..., 1].any()
    item = prediction_grid()["novel"]["absolute"]
    played, ties = score._play("absolute", item, target, frames)
    result, _ = score._measure(played, ties, target)
    assert result["invalid_frame"]["hits"] == 2880
    assert result["metrics"]["scored"]["rate"] == 0.5
    assert result["metrics"]["strict4"]["hits"] == 0
    assert result["sensitivity"]["licensed"]["conditional_rate"] is None
    with patch.object(data.Example, "permission", return_value=False), pytest.raises(ValueError):
        score._key("p45")


def test_actor_draws_reproduce_integer_paired_resampling_without_seed_or_word_inflation():
    rng = np.random.Generator(np.random.PCG64(296501))
    sample = rng.integers(18, size=(10000, 18))
    weights = score._bootstrap()
    assert weights.shape == (10000, 18) and np.all(weights.sum(1) == 18)
    for i in (0, 3, 4999, 9999):
        np.testing.assert_array_equal(weights[i], np.bincount(sample[i], minlength=18))
    difference = np.arange(18) - 10
    summary = score._intervals(weights, {"strict4": difference}, {"strict4": 288})["strict4"]
    low, high = np.quantile(difference[sample].sum(1) / 288, (0.025, 0.975), method="linear")
    assert summary == {"low": low, "high": high, "estimate": difference.sum() / 288}
    with pytest.raises(ValueError):
        score._intervals(weights, {"strict4": difference[:-1]}, {"strict4": 288})


def test_evidence_requires_all_primary_contrasts_and_both_invariance_floors(ideal):
    primary = copy.deepcopy(ideal["panels"]["p45"])
    for key in score.CONTROLS:
        with patch.dict(primary["absolute_minus"][key]["strict4"], low=0):
            assert not score._gate(primary)["passed"]
    metrics = primary["arms"]["absolute"]["metrics"]
    for key in ("joint8", "reversal4"):
        with patch.dict(metrics[key], hits=0):
            assert not score._gate(primary)["passed"]
    for key in ("fixed", "exception"):
        with patch.dict(metrics[key], rate=0.875):
            assert score._gate(primary)["passed"]
        with patch.dict(metrics[key], rate=0.87499):
            assert not score._gate(primary)["passed"]
    assert ideal["evidence"]["panel"] == "p45"
    assert not ideal["promotion"]


def test_only_committed_capture_reaches_the_grader_and_score_only_reopens_unchanged(tmp_path, monkeypatch):
    path = tmp_path / "score.json"
    monkeypatch.setattr(score, "SCORE", path)
    with (
        patch.object(score, "signature", return_value={}),
        patch.object(capture, "frozen", side_effect=ValueError("unsealed")),
        patch.object(data, "panel", side_effect=AssertionError),
        pytest.raises(ValueError, match="unsealed"),
    ):
        score.main(["--score"])
    assert not path.exists()
    proof = {"seconds": 2.0, "process_peak_rss_bytes": 100}

    def committed(where):
        if where == capture.PRED:
            return proof | {"held_coverage": coverage()}
        if where == fit.FIT:
            return {"jobs": {"absolute": [proof]}}
        if where == score.inputs.PLAN:
            return score.SPEC
        assert where == path
        return json.loads(path.read_bytes())

    with (
        patch.object(score, "sha", return_value="f" * 64),
        patch.object(score, "committed", side_effect=committed),
        patch.object(capture, "frozen", side_effect=prediction_grid),
        patch.object(fit.inputs, "load_bank", side_effect=AssertionError),
    ):
        score.main(["--score"])
        score.main(["--verify"])
        raw = path.read_text()
        for forbidden in ("margins", "speaker", "clip_id", "actor_id", "messages", "out/"):
            assert f'"{forbidden}"' not in raw
        with pytest.raises(FileExistsError):
            score.main(["--score"])
        changed = json.loads(raw)
        changed["panels"]["novel"]["arms"]["hard"]["metrics"]["strict4"]["hits"] += 1
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="Changed P49"):
            score.main(["--verify"])
