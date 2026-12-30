import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_contrast_choice_capture as capture
from scripts import v6_contrast_choice_run as run
from scripts import v6_contrast_choice_score as score


def grids():
    panels, evidence = {}, {}
    for name, blocks in run.p49.PANELS.items():
        n = 42 * blocks
        shape = (18, blocks, 21, 2, 2)
        panels[name] = {
            arm: {"available": np.ones(shape, bool), "margins": np.zeros((1, *shape), np.float32)}
            for arm in (*run.controls.ARMS, *capture.EXTRA)
        }
        evidence[name] = {
            "offsets": np.arange(n + 1, dtype=np.int64) * 2,
            "indices": np.zeros((n, len(capture.SELECTORS)), np.int64),
            "candidates": np.ones((2 * n, 2)),
        }
    return capture.flatten(panels, evidence)


def test_seal_checks_availability_diagnostics_and_alignment():
    arrays = grids()
    assert set(arrays) == set(capture.KEYS)
    assert run.store.fingerprint(capture.flatten(*capture.unpack(arrays))) == run.store.fingerprint(arrays)
    for key, value in (
        ("p45__audit__offsets", 1), ("p45__audit__indices", 2), ("novel__audit__candidates", 3.0),
        ("p45__no_retrieval__available", False), ("novel__joint_rank__margins", np.nan),
        ("p45__inverse__margins", 1.0),
    ):
        changed = arrays | {key: arrays[key].copy()}
        changed[key].flat[0] = value
        with pytest.raises(ValueError):
            capture.unpack(changed)
    with pytest.raises(ValueError):
        capture.unpack(arrays | {"targets": np.ones(2)})


def test_unidentifiable_support_never_counts_as_a_hit():
    texts = [
        ((("a",), ("b",)), ("request",)), ((("c",), ("b",)), ("request",)),
        ((("a",), ("d",)), ("request",)), ((("a",), ("d",)), ("other",)),
    ]
    targets = np.array([[1, 1], [0, 0], [0, 0], [-1, -1]])
    np.testing.assert_array_equal(score._support(texts, targets), [-1, 0, 1, -1])


def test_diagnosis_separates_retrieval_from_local_decision_error(monkeypatch):
    examples, indices, candidates = [], [], []
    key = np.zeros((1, 4, 2, 2), np.int8)
    for h in range(4):
        a, b = divmod(h, 2)
        key[0, h] = ((a, 1 - a), (b, b))
        prior = f"Old {('red', 'orange')[a]}. New {('gray', 'white')[b]}."
        for side in (0, 1):
            examples.append(SimpleNamespace(
                block=0, history=h, side=side, mode=("licensed", "fixed")[side],
                messages=(("user", prior), ("user", ("left", "right")[side])),
            ))
            indices.append([1 if k.startswith("p58") else side for k in capture.SELECTORS])
            candidates.extend(2.0 * key[0, h] - 1.0)
    monkeypatch.setattr(score.grade, "_key", lambda name: (key, None))
    monkeypatch.setattr(run.inputs.data, "panel", lambda name: examples)
    audit = {
        "offsets": np.arange(9) * 2, "indices": np.asarray(indices), "candidates": np.stack(candidates),
    }
    result = score._audit("toy", audit)
    assert result["identified"] == result["texts"] == {"licensed": 4, "fixed": 4, "exception": 0}
    assert result["both_true_support_common_head_ties_fail"] == result["texts"]
    assert result["selectors"]["p58"]["same_sentence_core_histories"] == 4
    assert result["selectors"]["p58"]["correct_support"]["licensed"] == 0
    assert result["selectors"]["matched"]["same_sentence_core_histories"] == 0
    audit["candidates"][0] *= -1
    changed = score._audit("toy", audit)
    assert changed["selectors"]["matched"]["correct_support"] == result["texts"]
    assert changed["both_true_support_common_head_ties_fail"]["licensed"] == 3
    audit["offsets"][-1] -= 1
    with pytest.raises(ValueError, match="boundaries"):
        score._audit("toy", audit)


def test_actor_transfer_gate_requires_both_tie_variants_and_no_retrieval(monkeypatch):
    monkeypatch.setattr(score.previous, "_gate", lambda _: {"passed": True, "p57_gate": {}})
    fields = {
        key + suffix: {"low": 0.2, "hits": 1}
        for key in ("strict4", "joint8", "fixed", "exception", "order8", "polarity8", "override16")
        for suffix in ("", "_ties_fail")
    }
    delta = {key: fields.copy() for key in ("p58_matched", "no_retrieval", "no_request")}
    report = {"arms": {"matched": {"metrics": fields}}, "matched_minus": delta}
    assert score._gate("p45", report)["passed"]
    delta["p58_matched"]["strict4_ties_fail"] = {"low": 0}
    assert not score._gate("p45", report)["passed"]
    delta["p58_matched"]["exception"] = {"low": -0.05}
    assert score._gate("novel", report)["passed"]
    delta["p58_matched"]["exception"] = {"low": -0.051}
    assert not score._gate("novel", report)["passed"]
    delta["p58_matched"] = fields.copy()
    delta["no_retrieval"]["strict4"] = {"low": 0}
    assert not score._gate("p45", report)["passed"]


def test_no_support_audit_before_committed_predictions(monkeypatch):
    def deny(path):
        assert path == run.PRED
        raise FileNotFoundError

    monkeypatch.setattr(run, "committed", deny)
    monkeypatch.setattr(run, "frozen_fit", lambda: None)
    monkeypatch.setattr(score, "_support", lambda *a: pytest.fail("Premature audit"))
    monkeypatch.setattr(score.grade, "_key", lambda *a: pytest.fail("Premature labels"))
    with pytest.raises(FileNotFoundError):
        score._grade()


def test_small_fit_is_bound_to_prior_without_copying_speech_weights(tmp_path, monkeypatch):
    for field in ("WEIGHTS", "FIT", "PRED", "ARTIFACT"):
        monkeypatch.setattr(run, field, tmp_path / getattr(run, field).name)
    parent = {"state": "prior", "cue": "acoustic"}
    old = {k: np.zeros(shape) for k, shape in run.model.local.LAYOUT.items()}
    cue = {"voice": np.ones(1)}
    arrays = {k: np.zeros(run.model.LEARNED[field]) for k, (_, field) in run.KEYS.items()}
    for key in ("primary__idf", "lexical__idf"):
        arrays[key].fill(1)
    monkeypatch.setattr(run, "signature", lambda: {"fixture": "digest"})
    monkeypatch.setattr(run, "_parent", lambda: (parent, old, cue, old))
    monkeypatch.setattr(run, "committed", lambda p: json.loads(p.read_bytes()))
    record = {
        **run._binding(parent, arrays), "training_seconds": 0.04, "seconds": 0.1,
        "peak_rss_bytes": 10, "numpy": np.__version__, "source": run.signature(),
    }
    run.store.save_once(run.WEIGHTS, arrays, record)
    with pytest.raises(FileNotFoundError):
        run.frozen_fit()
    receipt = run.seal()
    verified, model, state = run.frozen_fit()
    assert verified == receipt and state is cue
    assert set(model) == set(run.model.LAYOUT) and "rank" not in model
    with pytest.raises(FileExistsError):
        run.seal()
    parent["state"] = "modified"
    with pytest.raises(ValueError, match="Different P61"):
        run.frozen_fit()


def test_replay_rejects_even_ungraded_diagnostic_drift(monkeypatch):
    expected = {"sha": "receipt", "arrays": "pinned", "p58_replay": {"p45": "1"}, "reader_seconds": 1.0}
    monkeypatch.setattr(run, "_predictions", lambda _: (expected, {}, {}))
    monkeypatch.setattr(run, "committed", lambda _: expected)
    replay = {"arrays": "pinned", "p58_replay": {"p45": "1"}, "reader_seconds": 1.5}
    monkeypatch.setattr(run, "_replay", lambda _: (None, replay))
    assert run.verify() == replay
    replay["p58_replay"]["p45"] = "changed"
    with pytest.raises(ValueError, match="drift"):
        run.verify()
