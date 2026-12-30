from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_contrast_choice as base
from scripts import v6_contrast_choice_capture as previous
from scripts import v6_update_choice as model
from scripts import v6_update_choice_capture as capture
from scripts import v6_update_choice_fit as fit
from scripts import v6_update_choice_score as score


def symbols():
    result = {}
    for i in range(64):
        word = f"symbol{i}"
        result.setdefault(base.local._letters(word)[1], word)
        if len(result) == 7:
            return tuple(result.values())
    raise AssertionError("Need independent synthetic lexical coordinates")


LEFT, RIGHT, YES, NO, FIRST, SECOND, NOTE = symbols()
CORE = ((NOTE,), (LEFT, YES), (RIGHT, NO))
CHANGE = ((NOTE,), (LEFT, RIGHT, NO), (FIRST, SECOND, YES))
ASSISTANT = " ".join((FIRST, SECOND, YES))


def prompt(history, subject):
    text = ". ".join(" ".join(s) for s in history)
    return (("system", "ignored"), ("user", text), ("assistant", ASSISTANT), ("user", subject))


def training_pairs():
    return [
        SimpleNamespace(sentences=history, request=(subject,))
        for history in (CORE, CHANGE) for subject in (LEFT, RIGHT)
    ]


@pytest.fixture
def state():
    primary = {k: np.zeros(shape) for k, shape in base.LAYOUT.items()}
    primary["idf"][:] = 1
    primary["route"][0, 0] = -1
    primary["shared"][1, 0] = 1
    primary["contrast"][0] = 2
    for token, evidence in (
        (YES, (1, 0, 0)), (NO, (-1, 0, 0)), (FIRST, (0, 0, 1)), (SECOND, (0, 0, 1)),
    ):
        bucket = base.local._letters(token)[1]
        primary["projection"][base.local.DIM - 1024 + bucket] = np.asarray(evidence) * np.sqrt(10)
    texts, labels = fit.histories(training_pairs(), [1, 2, 2, 2])
    return model.State(primary, fit.learn(primary, texts, labels, rows=None))


def test_only_identical_support_for_distinct_requests_can_be_positive():
    pairs = training_pairs()
    texts, labels = fit.histories(pairs, [1, 2, 2, 2])
    assert dict(zip(texts, labels, strict=True)) == {CORE: -1, CHANGE: 2}
    other, y = fit.histories(pairs[::-1], [2, 2, 2, 1])
    assert texts == other
    np.testing.assert_array_equal(y, labels)
    targets = fit.targets(texts, labels)
    np.testing.assert_array_equal(targets.sum(axis=0), [1, 1])
    np.testing.assert_array_equal(targets, fit.targets(other, y))
    assert targets[3 * texts.index(CHANGE) + 2, 0]
    with pytest.raises(ValueError, match="duplicate"):
        fit.histories(pairs + pairs[:1], [1, 2, 2, 2, 1])
    with pytest.raises(ValueError, match="two requests"):
        fit.histories(pairs[:-1], [1, 2, 2])
    with pytest.raises(ValueError, match="stable and switched"):
        fit.histories(pairs, [1, 1, 2, 2])


def test_class_mass_intercept_and_feature_scaling():
    y = np.array([True, False, False, False])
    constant = fit._ridge(np.ones((4, 3)), y)
    np.testing.assert_allclose(constant, [0, 0, 0, -1 / 3], atol=1e-12)
    design = np.array([[3.0], [-3.0], [-3.0], [-3.0]])
    w = fit._ridge(design, y)
    predictions = design @ w[:-1] + w[-1]
    np.testing.assert_array_equal(predictions > 0, y)
    duplicate = fit._ridge(design[[0, 0, 1, 2, 3]], y[[0, 0, 1, 2, 3]])
    np.testing.assert_allclose(w, duplicate)
    with pytest.raises(ValueError):
        fit._ridge(design, np.ones(4, bool))


def test_gate_masks_relative_and_absolute_channels(state):
    _, scores = base.project(state.base, symbols(), None)
    scores[NOTE] = np.array([0.0, 0.0, -1.0])
    complete = model.signals(state.base, CHANGE, scores)
    occluded = model.signals(state.base, CHANGE, scores, mask_peak=True)
    np.testing.assert_allclose(complete[:, :2], [[0, 1], [0, 0], [np.sqrt(2), 0]])
    np.testing.assert_allclose(occluded[:, :2], [[0, 1], [0, 0], [1, 0]])
    for i, row in enumerate(complete):
        absolute = row[:model.CHANNELS]
        rival = np.delete(complete, i, axis=0).max(axis=0)[:model.CHANNELS]
        np.testing.assert_allclose(row[model.CHANNELS:], absolute - rival)
    alone = model.signals(state.base, (CHANGE[-1],), scores)
    np.testing.assert_array_equal(alone[:, :model.CHANNELS], alone[:, model.CHANNELS:])
    paired = ((NOTE, LEFT), (NOTE, RIGHT))
    assert model.signals(state.base, paired, scores)[:, 8].min() > 0
    assert not model.signals(state.base, paired, scores, mask_parallel=True)[:, 8].any()
    state.weights[model.CHANNELS + 9, model.GATES.index("no_priority")] = 1
    with pytest.raises(ValueError, match="ablation"):
        model.validate(state)


def test_learned_correction_follows_sentence_across_all_positions_and_requests(state):
    for history in permutations(CHANGE):
        left = model.resolve(state, prompt(history, LEFT), rows=None)
        right = model.resolve(state, prompt(history, RIGHT), rows=None)
        np.testing.assert_allclose(left.scores, right.scores)
        for result in (left, right):
            assert result.update_index == result.index == history.index(CHANGE[-1])
            assert result.base_index == history.index(CHANGE[1])
            assert result.logits.dtype == np.float64 and (result.logits > 0).all()


def test_abstention_preserves_query_choice_exactly_and_excludes_assistant_text(state):
    for history in permutations(CORE):
        for i, topic in enumerate((LEFT, RIGHT)):
            messages = prompt(history, topic)
            result = model.resolve(state, messages, rows=None)
            assert result.index == result.base_index == history.index(CORE[i + 1])
            assert result.update_index is None
            np.testing.assert_array_equal(result.logits, base.endpoints(state.base, messages, rows=None))
            assert model.predict(state, messages, 0.25, rows=None) == base.predict(state.base, messages, 0.25, rows=None)
    assert model.winner(np.array([0.0, -1.0])) is None
    assert model.winner(np.array([1.0, 1.0, 0.0])) is None
    assert model.resolve(state, (("user", LEFT),), rows=None).index is None
    tie = prompt((CORE[1], CORE[1]), LEFT)
    assert not model.endpoints(state, tie, rows=None).any()
    with pytest.raises(ValueError):
        model.resolve(state, prompt(CHANGE, "[actor: n]"), rows=None)
    for invalid in (True, -1, 2, np.nan, "1"):
        with pytest.raises(ValueError):
            model.predict(state, tie, invalid, rows=None)


def test_capture_rejoins_blind_reordered_slots_and_detects_corruption(state):
    requests = [prompt(CHANGE[::-1], subject) for subject in (LEFT, RIGHT)]
    join = {
        "slots": np.array([[[[[2, 0], [3, 1]]]]]),
        "text": np.array([0, 1, 0, 1]), "audio": np.array([1, 3, 0, 2]),
        "words_swapped": np.array([1, 0, 1, 0]),
    }
    probabilities = np.array([0.2, 0.8, 0.9, 0.1], np.float32)
    audio = {"matched": (probabilities, np.ones(4, bool))}
    rank = np.zeros(12)
    rank[0] = 1
    old, evidence = previous.replay(state.base, state.base, rank, requests, join, audio, None)
    table, audit = capture.replay(state, state, requests, join, audio, None, old, evidence)
    np.testing.assert_array_equal(audit["posterior"].ravel(), probabilities)
    np.testing.assert_array_equal(table["p61_matched"]["margins"], old["matched"]["margins"])
    assert (table["p61_matched"]["margins"] < 0).all() and (table["matched"]["margins"] > 0).all()
    for name in ("last_only", "update_last"):
        assert not table[name]["margins"].any()
    labels = np.array([0, 0])
    oracle = score._oracle(audit, labels, table["matched"]["available"])
    np.testing.assert_array_equal(oracle["margins"], table["matched"]["margins"])
    audit_report = score._audit(audit, labels, np.array(["exception"] * 2), np.ones((2, 2), np.int8))
    for arm in ("p61_matched", "last_only"):
        for key in ("support_matched_minus", "endpoints_matched_minus"):
            counts = audit_report["selectors"][arm][key]
            assert counts["wins"]["exception"] == 2 and counts["losses"]["exception"] == 0
    corrupt = {k: v.copy() for k, v in audit.items()}
    corrupt["indices"][0, 0] = 1
    with pytest.raises(ValueError, match="index"):
        capture.validate_audit(corrupt, table)
    corrupt = {k: v.copy() for k, v in audit.items()}
    corrupt["endpoints"][0, 0] *= -1
    with pytest.raises(ValueError, match="common action head"):
        capture.validate_audit(corrupt, table)
    with pytest.raises(ValueError, match="Blind joins"):
        capture.replay(state, state, requests, join | {"label": labels}, audio, None, old, evidence)


def test_oracle_changes_only_identified_rows_and_preserves_missing_recordings():
    audit = {
        "offsets": np.array([0, 2, 4]), "indices": np.zeros((2, len(capture.SELECTORS)), np.int64),
        "candidates": np.array([[1, 1], [-1, 1], [-2, -2], [2, 2]], np.float64),
        "prompt": np.array([[[1, 0]]]),
        "posterior": np.array([[[[[0, 1], [0.25, 0.75]]]]], np.float32),
    }
    available = np.ones_like(audit["posterior"], bool)
    available[..., 0, 1] = False
    result = score._oracle(audit, np.array([1, -1]), available)
    np.testing.assert_array_equal(result["margins"].ravel(), [-2, 0, -0.5, 0.5])


def test_postseal_identification_uses_changed_sentences_not_position(monkeypatch):
    rows = []
    for history, token in enumerate((YES, NO)):
        for side, topic in enumerate((LEFT, RIGHT)):
            rows.append(SimpleNamespace(
                block=0, history=history, side=side, mode="exception",
                messages=prompt(((FIRST, SECOND, token), (LEFT, RIGHT, NO)), topic),
            ))
    key = np.array([[[[1, 1], [1, 1]], [[0, 0], [0, 0]]]], np.int8)
    monkeypatch.setattr(score.grade, "_key", lambda name: (key, None))
    monkeypatch.setattr(score.run.inputs.data, "panel", lambda name: rows[::-1])
    audit = {"offsets": np.arange(0, 10, 2), "prompt": np.array([[[3, 2], [1, 0]]])}
    gold, roles, targets = score._labels("synthetic", audit)
    np.testing.assert_array_equal(gold, np.zeros(4, np.int64))
    assert set(roles) == {"exception"}
    np.testing.assert_array_equal(targets, key.reshape(4, 2)[::-1])
    with pytest.raises(ValueError, match="misaligned"):
        score._labels("synthetic", audit | {"prompt": audit["prompt"][..., ::-1]})


def test_paired_actions_count_full_overrides_and_ties_separately(monkeypatch):
    targets = np.zeros((1, 21, 2, 2), np.int8)
    targets[:, -1] = -1
    monkeypatch.setattr(score.grade, "_key", lambda name: (targets, np.ones_like(targets, bool)))
    mask = np.ones((2, *targets.shape), bool)
    primary = {"available": mask, "margins": -np.ones((1, *mask.shape), np.float32)}
    control = {"available": mask, "margins": primary["margins"].copy()}
    control["margins"][0, 0, 0, 16, 1, 0] = 1
    control["margins"][0, 1, 0, 17, 0, 0] = 0
    table = dict.fromkeys((*capture.SELECTORS, "oracle_support"), control) | {"matched": primary}
    paired = score._paired_actions("synthetic", table)
    for arm in ("last_only", "p61_matched", "shuffled_gate"):
        assert paired[arm]["override16"] == {"wins": 1, "losses": 0}
        assert paired[arm]["override16_ties_fail"] == {"wins": 2, "losses": 0}
        assert paired[arm]["joint8"] == {"wins": 0, "losses": 0}


def test_gate_vetoes_either_tie_convention_and_core_support_loss():
    fields = [k + suffix for k in score.METRICS for suffix in ("", "_ties_fail")]
    deltas = {
        arm: {k: {"low": 0.01} for k in fields} for arm in ("p61_matched", "last_only", "shuffled_gate")
    }
    for arm in ("p61_matched", "shuffled_gate"):
        for metric in ("strict4", "joint8", "fixed"):
            deltas[arm][metric]["low"] = 0
    metrics = {k: {"rate": 0.875} for k in fields}
    report = {"matched_minus": deltas, "arms": {"matched": {"metrics": metrics}}}
    paired = {"wins": {"exception": 1}, "losses": {"exception": 0, "licensed": 0, "fixed": 0}}
    diagnostics = {"selectors": {"p61_matched": {"support_matched_minus": paired}}}
    assert all(score._checks(report, diagnostics).values())
    deltas["p61_matched"]["joint8_ties_fail"]["low"] = -0.01
    deltas["shuffled_gate"]["exception"]["low"] = 0.0
    metrics["override16"]["rate"] = 0.874
    paired["losses"]["fixed"] = 1
    checks = score._checks(report, diagnostics)
    assert not checks["p61_joint8_ties_fail"] and not checks["minimum_override16"]
    assert not checks["shuffle_exception"] and not checks["no_core_support_loss"]
