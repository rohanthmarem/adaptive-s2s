from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scripts import v6_factor_choice_capture as capture
from scripts import v6_factor_choice_run as run
from scripts import v6_factor_choice_score as score
from scripts import v6_tone_memory_data as data
from scripts import v6_tone_memory_inputs as inputs
from scripts import v6_tone_memory_score as grade


def answers(blocks):
    key = np.zeros((blocks, 21, 2, 2), np.int8)
    for h in range(16):
        topic = h // 8
        first = h // 4 % 2
        key[:, h, topic] = (first, 1 - first)
        key[:, h, 1 - topic] = h // 2 % 2
    key[:, 17:20:2] = 1
    key[:, 20] = -1
    return key


def prompts(panel):
    return [
        SimpleNamespace(block=b, history=h, side=s, script=data.HELD[s])
        for b, h, s in reversed(list(np.ndindex(capture.p49.PANELS[panel], 21, 2)))
    ]


def bank(missing=False):
    actors = tuple(f"actor_{i}" for i in range(18))
    records, values, codes = [], [], []
    for i, actor in enumerate(actors):
        for j, script in enumerate(data.HELD):
            if missing and i == j == 0:
                continue
            for k, voice in enumerate(data.VOICES):
                records.append(data.Recording(actor, script, voice, len(records), 3))
                values.append(abs(k - 0.125 * (1 + j)))
                codes.append(k)
    if missing:
        codes[-1] = -1
    views = np.zeros((len(records), 5, 192), np.float32)
    views[:, 0, 0] = values
    inv = data.Inventory("cremad", actors, tuple(records), (), ())
    return inputs.Bank(inv, views, views[:0], np.asarray(codes, np.int8))


def policy():
    pairs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], np.float64)
    route = np.array([-1, 1, 1, -1])
    return {
        "center": np.zeros(4), "scale": np.ones(4), "basis": np.empty((0, 4)),
        "anchors": np.eye(4),
        "weights": np.column_stack((route, pairs, pairs, route, -pairs)),
    }


def cue(x):
    assert x.shape[1:] == (5, 192) and x.dtype == np.float32
    p = x[:, 0, 0]
    return {"matched": p, "wide": p, "small": np.full_like(p, 0.5), "shuffled": 1 - p}


def replay(missing=False):
    pack = {}
    for name, blocks in capture.p49.PANELS.items():
        target = answers(blocks).clip(min=0)
        pair = target[..., 0] * 2 + target[..., 1]
        pack[name] = np.eye(4, dtype=np.float16)[pair.ravel()[::-1]]
    with patch.object(data, "panel", side_effect=prompts):
        panels, joins = capture.replay(policy(), pack, bank(missing), cue)
    assert set(joins) == set(capture.p49.PANELS)
    return panels


def parent(table, key, frames):
    original, arms = {}, {}
    for name in score.PARENTS:
        item = table["hard_cue" if name == "hard" else "matched"]
        m = -np.ones((3, *item["available"].shape), np.float32)
        if name == "absolute":
            m[:, 0] = item["margins"][0, 0] * np.array([-1, -1, 4], np.float32)[:, None, None, None, None]
        m[:, ~item["available"]] = 0
        original[name] = {"margins": m, "available": item["available"].copy()}
    for name in (*score.PARENTS, "neutral_rule"):
        item = original["absolute" if name == "neutral_rule" else name]
        arms[name] = grade._measure(*grade._play(name, item, key, frames), key)[0]
    counts = {
        "prompts": key.size // 2, "both_valid": int(frames.all(axis=-1).sum()),
        "surfaces": frames.size, "valid": int(frames.sum()),
    }
    return original, {"arms": arms, "copy_both_frames": counts}


def panel(table, name="p45"):
    key = answers(capture.p49.PANELS[name])
    frames = np.ones_like(key, bool)
    original, baseline = parent(table, key, frames)
    with patch.object(grade, "_key", return_value=(key, frames)):
        return score._panel(name, table, original, grade._bootstrap(), baseline)


@pytest.fixture(scope="module")
def ideal():
    return panel(replay()["p45"])


def test_replay_changes_one_axis_at_a_time_and_handles_incomplete_pairs():
    panels = replay(True)
    arrays = capture.flatten(panels)
    assert len(arrays) == 56
    reloaded = capture.unpack(arrays)
    for name, blocks in capture.p49.PANELS.items():
        table = reloaded[name]
        assert table["matched"]["available"].sum() == 70 * 21 * blocks
        assert table["hard_cue"]["available"].sum() == 69 * 21 * blocks
        assert table["other_words"]["available"].sum() == 68 * 21 * blocks
        assert not table["matched"]["margins"][:, 0, :, :, 0].any()
        np.testing.assert_array_equal(
            table["matched"]["margins"][0, 1, 0, 0], [[-0.75, 0.75], [-1, -1]],
        )
        np.testing.assert_array_equal(
            table["other_words"]["margins"][0, 1, 0, 0], [[-0.5, 0.5], [-1, -1]],
        )
        np.testing.assert_array_equal(
            table["words_swapped"]["margins"][0, 1, 0, 0], [[-1, -1], [-0.5, 0.5]],
        )
    with pytest.raises(ValueError):
        capture.unpack(arrays | {"labels": np.ones(1)})


@pytest.mark.parametrize("arm", ["exchange", "other_words", "words_swapped", "inverse", "uniform", "hard_cue"])
def test_blind_seal_rejects_asymmetric_or_contaminated_controls(arm):
    grids = replay()
    grids["novel"][arm]["margins"].flat[0] += 0.25
    with pytest.raises(ValueError):
        capture.validate(grids)


def test_rejects_invalid_scores_and_target_bearing_joins():
    with pytest.raises(ValueError, match="delivery output"):
        capture._audio(bank(), lambda x: cue(x) | {"matched": np.ones(len(x))})
    with pytest.raises(ValueError, match="delivery output"):
        capture._audio(bank(), lambda x: cue(x) | {"wide": np.full(len(x), np.nan, np.float32)})
    with pytest.raises(ValueError, match="labels"):
        capture.scatter({}, {"target": np.zeros(1)}, {})


def test_actor_bootstrap_preserves_original_seeds_and_detects_joint_instruction_and_tone(ideal):
    arms = ideal["arms"]
    assert score._gate(ideal)["passed"]
    assert arms["matched"]["metrics"]["strict4"] == {"n": 288, "rate": 1, "hits": 288, "per_seed": []}
    assert arms["p49_absolute"]["metrics"]["strict4"]["per_seed"] == [0, 0, 16]
    assert arms["p49_absolute"]["metrics"]["strict4"]["hits"] == 16
    for arm in score.CONTROLS:
        expected = 17 / 18 if arm == "p49_absolute" else 1.0
        assert ideal["matched_minus"][arm]["strict4"]["estimate"] == expected
    assert arms["neutral_rule"]["metrics"]["strict4"]["hits"] == 0
    assert arms["neutral_rule"]["metrics"]["exception"]["rate"] == 1
    assert arms["oracle_cue"]["metrics"]["joint8"]["hits"] == 144
    assert arms["matched"]["metrics"]["override8"]["hits"] == 36
    assert arms["matched"]["metrics"]["override16"]["hits"] == 18
    for key in ("strict4", "strict4_ties_fail"):
        with patch.dict(ideal["matched_minus"]["p49_hard"][key], low=0.0):
            assert not score._gate(ideal)["passed"]
    for metric in ("fixed", "exception", "fixed_ties_fail", "exception_ties_fail"):
        with patch.dict(arms["matched"]["metrics"][metric], rate=0.8749):
            assert not score._gate(ideal)["passed"]


def test_denominators_do_not_shrink_on_abstentions_or_missing_clips():
    result = panel(replay(True)["novel"], "novel")
    arms = result["arms"]
    assert arms["matched"]["metrics"]["strict4"]["n"] == 1152
    assert arms["matched"]["metrics"]["strict4"]["hits"] == 17 * 64
    assert arms["hard_cue"]["metrics"]["strict4"]["hits"] == 16 * 64
    assert arms["matched"]["metrics"]["override16"]["hits"] == 17 * 4
    assert arms["matched"]["sensitivity"]["no_rule"]["incomplete"] == 4
    assert result["matched_minus"]["hard_cue"]["strict4"]["low"] == 0


def test_older_rule_cannot_replace_both_opposite_latest_overrides_and_ties_are_auditable():
    table = replay()["p45"]
    key = answers(1)
    frames = np.ones_like(key, bool)
    m = table["matched"]["margins"]
    m[0, 0, 0, 16, 1, 1] = 0
    m[0, 1, 0, 17] = m[0, 1, 0, 16]
    m[0, 2, 0, 0, 0, 0] = 0
    report, _ = score._measure(*grade._play("matched", table["matched"], key, frames), key)
    assert report["ties"]["hits"] == 2
    metrics = report["metrics"]
    for name, hits in (("strict4", 288), ("override8", 35), ("override16", 17)):
        assert metrics[name]["hits"] == hits
        assert metrics[name + "_ties_fail"]["hits"] == hits - 1
    frames[0, 0, 0, 1] = False
    values, ties = grade._play("matched", table["matched"], key, frames)
    report, _ = score._measure(values, ties, key)
    assert report["invalid_frame"]["hits"] == 18
    assert report["metrics"]["strict4"]["hits"] == 270


def test_no_grading_before_commit_and_exact_p49_parity_required():
    with (
        patch.object(run, "frozen_predictions", side_effect=ValueError("uncommitted")),
        patch.object(grade, "_key", side_effect=AssertionError),
        patch.object(capture.p49, "read", side_effect=AssertionError),
        pytest.raises(ValueError, match="uncommitted"),
    ):
        score._grade()
    table = replay()["p45"]
    key = answers(1)
    frames = np.ones_like(key, bool)
    original, expected = parent(table, key, frames)
    original["absolute"]["margins"][:, 0] = 0
    with patch.object(grade, "_key", return_value=(key, frames)), pytest.raises(ValueError, match="parity"):
        score._panel("p45", table, original, np.ones((1, 18), int), expected)
