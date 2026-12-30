import json

import numpy as np
import pytest

from scripts import v6_local_choice_run as run
from scripts import v6_local_choice_score as score


def grids():
    return {
        key: np.ones((18, run.p49.PANELS[panel], 21, 2, 2), bool)
        if field == "available" else np.zeros((1, 18, run.p49.PANELS[panel], 21, 2, 2), np.float32)
        for key, (panel, _, field) in run.FIELDS.items()
    }


def test_blind_capture_cannot_discard_trials_or_add_labels():
    arrays = grids()
    result = run._unpack(arrays)
    assert set(result["p45"]) == set(run.capture.ARMS) | set(run.EXTRA)
    with pytest.raises(ValueError, match="Incomplete"):
        run._unpack(arrays | {"target": np.zeros(1)})
    for key, change in (
        ("p45__lexical__available", False), ("novel__no_binding__margins", 1),
        ("p45__no_request__margins", np.nan), ("p45__inverse__margins", 1),
    ):
        broken = arrays.copy()
        broken[key] = arrays[key].copy()
        broken[key].flat[0] = change
        with pytest.raises(ValueError):
            run._unpack(broken)


def test_blind_scatter_keeps_query_and_delivery_axes_separate(monkeypatch):
    probability = np.asarray([0.25, 0.75, 0.875, 0.125], np.float32)
    delivery = {"matched": (probability, np.ones(4, bool))}
    join = {
        "slots": np.array([[[[[2, 0], [3, 1]]]]]),
        "text": np.array([0, 1, 0, 1]), "audio": np.array([1, 3, 0, 2]),
        "words_swapped": np.array([1, 0, 1, 0]),
    }
    requests = [(("user", "earlier"), ("user", word)) for word in ("first", "second")]
    seen = []

    def variants(state, prompt, *, rows):
        assert state == "primary" and rows is reader
        seen.append(prompt)
        endpoints = np.array([-1.0, 1.0]) if prompt == requests[0] else np.ones(2)
        return {k: endpoints if k != "no_binding" else np.zeros(2) for k in run.model.VARIANTS}

    def lexical(state, prompt, *, rows):
        assert state == "lexical" and rows is None
        return np.full(2, -2.0)

    reader = object()
    monkeypatch.setattr(run.model, "variants", variants)
    monkeypatch.setattr(run.model, "endpoints", lexical)
    table = run._scatter("primary", "lexical", requests, join, delivery, reader)
    assert seen == requests
    np.testing.assert_array_equal(table["matched"]["margins"].ravel(), [-0.5, 0.5, 1, 1])
    np.testing.assert_array_equal(table["words_swapped"]["margins"].ravel(), [1, 1, 0.75, -0.75])
    assert not table["no_binding"]["margins"].any()
    assert (table["lexical"]["margins"] == -2).all()
    with pytest.raises(ValueError, match="Blind joins"):
        run._scatter("primary", "lexical", requests, join | {"target": np.ones(4)}, delivery, reader)


def test_both_orders_and_both_polarities_cover_all_four_action_cells():
    hit = np.ones((1, 1, 1, 21, 2, 2), bool)
    hit[..., 5, 0, 1] = False
    hit[..., 13, 1, 0] = False
    hit[..., 16:, :, :] = False
    events = score._crossings(hit)
    assert events["order8"].sum() == 6
    assert events["order16"].sum() == 3
    assert events["polarity8"].sum() == 6
    assert not events["order16"][0, 0, 0, 1, 0]
    assert not events["polarity8"][0, 0, 0, 1, 0, 1]
    hit[..., 13, 1, 0] = True
    hit[..., 1, 1, 0] = False
    assert score._crossings(hit)["polarity8"].sum() == 7


def test_existing_gate_alone_cannot_suffice(monkeypatch):
    monkeypatch.setattr(score.prior, "_gate", lambda p: {"passed": True})
    delta = {"strict4": {"low": 0.1}, "strict4_ties_fail": {"low": 0}}
    panel = {"matched_minus": {"p57_matched": delta}}
    assert not score._gate(panel)["passed"]
    delta["strict4_ties_fail"]["low"] = 0.2
    assert score._gate(panel)["passed"]
    monkeypatch.setattr(score.prior, "_gate", lambda p: {"passed": False})
    assert not score._gate(panel)["passed"]


def test_uncommitted_predictions_never_reach_answer_keys(monkeypatch):
    class Uncommitted(Exception):
        pass

    def deny(path):
        assert path == run.PRED
        raise Uncommitted

    monkeypatch.setattr(run, "committed", deny)
    monkeypatch.setattr(run, "frozen_fit", lambda: None)
    monkeypatch.setattr(score.grade, "_key", lambda _: pytest.fail("Early scoring"))
    with pytest.raises(Uncommitted):
        score._grade()


def test_two_stage_fit_and_changed_state_are_detected(tmp_path, monkeypatch):
    for name in ("WEIGHTS", "FIT", "PRED", "ARTIFACT"):
        monkeypatch.setattr(run, name, tmp_path / getattr(run, name).name)
    state = {key: np.zeros(shape) for key, shape in run.model.LAYOUT.items()}
    lexical = {key: x.copy() for key, x in state.items()}
    state["projection"][0] = 1.0
    cue = {"only": np.ones(1)}
    arrays = run._bundle(state, lexical)
    monkeypatch.setattr(run, "signature", lambda: {"fixture": "1"})
    monkeypatch.setattr(run.parent, "frozen_fit", lambda: (None, None, cue))
    monkeypatch.setattr(run, "sha", lambda _: "parent")
    monkeypatch.setattr(run, "committed", lambda p: (
        {"state": run.store.fingerprint(cue)} if p == run.CUE else json.loads(p.read_bytes())
    ))
    record = {
        "source": run.signature(), "study": "P58", "parent": "parent", "training_texts": 640,
        "state": run.store.fingerprint(arrays), "cue": run.store.fingerprint(cue),
        "bytes": sum(x.nbytes for x in arrays.values()), "numpy": np.__version__,
        "text_seconds": 0.2, "seconds": 0.3, "peak_rss_bytes": 100,
    }
    run.store.save_once(run.WEIGHTS, arrays, record)
    with pytest.raises(FileNotFoundError):
        run.frozen_fit()
    receipt = run.seal()
    assert run.frozen_fit()[0] == receipt
    with pytest.raises(FileExistsError):
        run.seal()
    with run.WEIGHTS.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        run.frozen_fit()


def test_independent_replay_tolerates_only_runtime_changes(monkeypatch):
    receipt = {"arrays": "pinned", "seconds": 0.2, "reader_seconds": 0.05, "replay_seconds": 0.12}
    monkeypatch.setattr(run, "_predictions", lambda _: (receipt, {}))
    monkeypatch.setattr(run, "committed", lambda path: {})
    replay = receipt | {"seconds": 0.3}
    monkeypatch.setattr(run, "_replay", lambda t: (None, replay))
    assert run.verify() == replay
    replay["arrays"] = "drift"
    with pytest.raises(ValueError, match="differs"):
        run.verify()
