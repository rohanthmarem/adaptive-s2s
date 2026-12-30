from __future__ import annotations

import json
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_copy_reply as surface
from scripts import v6_delivery_reply_inputs as inputs
from scripts import v6_span_reply as model
from scripts import v6_span_reply_capture as capture
from scripts import v6_span_reply_fit as trainer
from scripts import v6_span_reply_run as run
from scripts import v6_span_reply_score as grade


PRIOR = "we may wrap token 17 or 59"


@pytest.fixture
def state():
    common = frozenset(("wrap", "token", "or"))
    vocab = model.Vocabulary(common, {}, {}, {})
    model.features(vocab, (surface.tokens((PRIOR,)),), build=True)
    params = {k: np.zeros(size) for k, size in vocab.shapes().items()}
    params["document"][vocab.document["bias"], 1] = 4
    params["token"][vocab.token["w2:=wrap"], 0] = 2
    params["length"][2, 0] = 1
    lexicon = surface.SPECIAL + ("=If", "=Then")
    contexts = surface.index(("bias", "ready:-1/-1", "p5", "p6", "inside"))
    weights = np.zeros((2 * len(contexts), len(lexicon)))
    weights[0, 0] = 0.1
    weights[6, 5:7] = (-2.0, 2.0)
    weights[2:5, 2] = 1.0
    features = surface.index(("bias", "w2:wrap", "w2:token", "w1:token"))
    old = surface.State(common, features, np.array([-1., 2., 2., 2., 0.]), lexicon, contexts, weights)
    return model.State(model.Selector(vocab, params), old)


@pytest.mark.parametrize("sign,continuous,copy", [(-1, False, True), (1, False, True), (0, True, True), (1, False, False)])
def test_same_evidence_preserves_original_free_surface_exactly(state, sign, continuous, copy):
    args = ((PRIOR,), sign)
    before = surface.realize(state.decoder, *args, continuous=continuous, copy=copy)
    after = model.realize(state, *args, continuous=continuous, copy=copy)
    assert after.selected == (2, 3, 4)
    assert replace(after, timings_ns=before.timings_ns) == before
    assert surface.audit(state.decoder, (PRIOR,), after) == sum(pos >= 0 for pos in after.sources)


def test_forecast_controls_replay_and_reject_corrupt_source(state):
    rows = (PRIOR, PRIOR.replace("17", "87"))
    table = capture.predict_panel(state, "p46", rows)
    outputs = capture.read_panel(state, "p46", table, rows, replay=True)
    assert outputs["span", -1][0].text == "If wrap token 17"
    assert outputs["swap", 1][0].text == "Then wrap token 59"
    assert outputs["no_lexical", 1][0].selected == (0, 1, 2)
    assert outputs["no_copy", -1][0].text == "If"
    assert capture.summary("p46", table, rows)["forecasts"] == 22
    assert len(capture.views("novel")) == 9
    for key, j, change in (("selected", 0, True), ("sources", 1, 0), ("timing_ns", 0, 0), ("operations", 47, 1)):
        broken = dict(table)
        broken[key] = table[key].copy()
        broken[key][0, 0, j] = change
        with pytest.raises(ValueError):
            capture.read_panel(state, "p46", broken, rows, replay=True)
    with pytest.raises(ValueError):
        capture.read_panel(state, "p46", table, rows[::-1], replay=True)
    with pytest.raises(ValueError, match="replay"):
        state.selector.weights["length"][2, 0] = -1
        capture.read_panel(state, "p46", table, rows, replay=True)


def test_selection_audit_distinguishes_possible_required_chosen_and_missing():
    rows = (PRIOR, PRIOR, PRIOR, "keep 7")
    facts = ("wrap token 17", "wrap token 59", None, "keep 7")
    targets = ((2, 3, 4), (2, 3, 6), (), (0, 1))
    records = {}
    for arm in grade.SELECTORS:
        paths = list(targets)
        if arm == "no_gap":
            paths[1] = ()
        elif arm == "p63_contrast":
            paths[1] = (1, 3, 6)
        elif arm == "no_lexical":
            paths[2] = (0,)
        for sign in (-1, 1):
            records[arm, sign] = [SimpleNamespace(selected=p) for p in paths]
    groups = {"all": np.arange(4), "missing": [2], "second": [1]}
    result = grade.selection_audit(rows, facts, records, groups)
    primary = result["span"]["all"]
    assert primary["structurally_gap_eligible"] == primary["gap_enabled"] == 3
    assert primary["gold_requires_gap"] == primary["gap_required_exact"] == primary["selected_gap"] == 1
    assert primary["null_rate"] == 0.25 and primary["exact_evidence"] == 4
    assert result["p63_contrast"]["all"]["multiple_gaps"] == 1
    assert result["no_gap"]["second"]["gap_enabled"] == result["no_gap"]["second"]["gold_reachable"] == 0
    assert result["no_gap"]["all"]["false_null"] == 1
    assert result["no_lexical"]["missing"]["false_copy"] == 1
    with pytest.raises(ValueError, match="stratum"):
        grade.selection_audit(rows, facts, records, {"duplicate": [0, 0]})
    records["span", 1][0].selected = ()
    with pytest.raises(ValueError, match="sign"):
        grade.selection_audit(rows, facts, records, groups)


def test_text_diagnostic_requires_both_original_comparators_and_null_success():
    arms = {
        arm: {"groups": {
            "saved": {"extra_number": int(arm != "span"), "distractor": 0},
            "neither": {"strict": 4, "hallucination": 0},
        }} for arm in ("span", "p63_contrast", "p63_ce", "p46")
    }
    deltas = {k: {"rows": {"low": 0.1}, "min_net_after_drop": 1} for k in arms}
    assert all(grade.text_screen(arms, deltas).values())
    arms["p63_ce"]["groups"]["saved"]["extra_number"] = 0
    arms["p63_contrast"]["groups"]["neither"]["strict"] = 5
    deltas["p63_contrast"]["rows"]["low"] = 0
    checks = grade.text_screen(arms, deltas)
    assert not checks["fewer_extra_vs_p63_ce"] and not checks["neither_nondecreasing_vs_contrast"]
    assert not checks["saved_lower95_vs_p63_contrast"]


def test_matched_speech_pairing_keeps_ties_missing_and_both_prior_signs(monkeypatch):
    speech = grade.speech
    actors = speech.grade.ACTORS
    n = speech.corpus.NO_RULE + 1
    targets = np.broadcast_to(np.arange(2, dtype=np.int8), (1, n, 2, 2)).copy()
    targets[:, -1] = -1
    monkeypatch.setattr(speech.grade, "_key", lambda name: (targets, np.ones_like(targets, bool)))
    prior = "we may wrap token 317 or 359"
    fact = "wrap token 317"
    monkeypatch.setattr(speech.corpus, "saved_fact", lambda messages: fact)
    examples = tuple(
        SimpleNamespace(block=0, history=h, side=s, messages=(("system", "toy"), ("user", prior)))
        for h in range(n) for s in range(2)
    )
    codec = SimpleNamespace(
        encode=lambda text, **kwargs: SimpleNamespace(ids=list(map(ord, text))),
        decode=lambda ids, **kwargs: "".join(map(chr, ids)),
    )
    first = surface.Reply("Wrap token 317.", True, (2, 3, 4), (3, 2, 2, 5, 0), (2, 3, 4, -1, -1), (1, 2, 3))
    second = replace(first, text="Ready to wrap token 317?")

    def forecasts(views):
        return {(arm, s): (first if s <= 0 else second,) * len(examples) for arm, s in views}

    past = forecasts(capture.legacy.views("p45"))
    fresh = forecasts(capture.views("p45"))
    logits = np.broadcast_to(np.array([-1., 1.], np.float32), (1, actors, 1, n, 2, 2)).copy()
    active = np.ones(logits.shape[1:], bool)
    active[1] = False
    logits[:, 1] = 0
    logits[0, 0, 0, 0, 0, 0] = 0
    counts = grade.delivery.groups(active & (targets >= 0))
    metrics = {k: grade.delivery.tally(x) for k, x in counts.items()}
    for k in ("strict4", "joint8"):
        metrics[k + "_ties_fail"] = {"n": counts[k].size, "hits": int(counts[k].sum()) - 1}
    ref = {"availability": {"hits": int(active.sum())}, "ties": {"hits": 1}, "metrics": metrics}
    common = (
        {"wrap token"}, grade.base._vocab(["try again 6"], ["try 6"]), (), codec,
        {k: {"margins": logits, "available": active} for k in speech.ROUTES},
        {k: ref for k in speech.ROUTES}, np.ones((2, actors), np.int64),
    )
    old = speech._panel("p45", examples, past, *common)
    vocab, train, demos, _, routes, references, weights = common
    result = grade.speech_panel(
        "p45", (prior,) * len(examples), examples, grade.combine(fresh, past), codec,
        vocab, train, demos, routes, references, weights, old,
    )
    assert result["passed"]
    assert result["selector"]["span"]["rule"]["exact_evidence"] == 2 * (n - 1)
    assert result["selector"]["span"]["no_rule"]["rows"] == 2
    assert result["arms"]["matched"]["diagnostics"]["unavailable"] == 4 * (n - 1)
    assert result["matched_minus"]["p63_contrast"]["paired"]["strict4"]["loss"] == 0
    assert result["arms"]["no_gap"]["metrics"]["ties_fail_joint8"]["hits"] == int(counts["joint8"].sum()) - 1


@pytest.fixture
def pipeline(state, tmp_path, monkeypatch):
    tmp_path = tmp_path.resolve()
    paths = {"FIT": "fit.json", "PRED": "pred.json", "SCORE": "grade.json", "STATE": "state.npz", "FORECASTS": "out.npz"}
    for field, file in paths.items():
        monkeypatch.setattr(run, field, tmp_path / file)
    usage = SimpleNamespace(ru_maxrss=32 * 1024 ** 2 if run.store.sys.platform == "darwin" else 32 * 1024)
    monkeypatch.setattr(run.store, "resource", SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda _: usage))
    for field in ("PRED", "SCORE"):
        path = tmp_path / ("old_" + field + ".json")
        path.write_text("{}")
        monkeypatch.setattr(run.store, field, path)
    authorized = {run.store.PRED, run.store.SCORE}

    def sha(path):
        if path not in authorized:
            raise ValueError("Uncommitted artifact")
        return run.digest(path)

    source = {"p63": {}, "antecedents": {"predictions": sha(run.store.PRED), "score": sha(run.store.SCORE)}}
    monkeypatch.setattr(run, "sha", sha)
    monkeypatch.setattr(run, "registration", lambda: source)
    monkeypatch.setattr(run, "committed", lambda path: json.loads(path.read_bytes()) if sha(path) else None)
    monkeypatch.setattr(run.legacy, "frozen_fit", lambda _: {"contrast": state.decoder})
    monkeypatch.setattr(trainer, "fit", lambda: (model.arrays(state.selector), {"toy": True}))
    monkeypatch.setattr(inputs, "tokenizer", lambda: None)
    monkeypatch.setattr(run.legacy, "_priors", lambda _: {k: (PRIOR,) for k in capture.PANELS})

    def past(*args, **kwargs):
        assert run.PRED in authorized and kwargs["replay"]
        return "old", {}

    def score(rows, outputs, previous, codec):
        assert previous == "old" and set(outputs) == set(rows) == set(capture.PANELS)
        assert outputs["p46"]["span", -1][0].text == "If wrap token 17"
        return {"passed": True, "promotion": False}

    monkeypatch.setattr(run.legacy, "_read", past)
    monkeypatch.setattr(grade, "evaluate", score)
    return source, authorized


def test_sealed_recovery_order_grade_and_byte_replay(pipeline):
    source, authorized = pipeline
    run.fit(source, time.perf_counter(), False)
    with pytest.raises(ValueError, match="Uncommitted"):
        run.predict(source, time.perf_counter(), False)
    run.FIT.unlink()
    run.fit(source, time.perf_counter(), True)
    authorized.add(run.FIT)
    assert model.realize(run.load(), (PRIOR,), 1).text == "Then wrap token 17"
    run.predict(source, time.perf_counter(), False)
    with pytest.raises(ValueError, match="Uncommitted"):
        run.score(source, time.perf_counter(), False)
    run.PRED.unlink()
    run.predict(source, time.perf_counter(), True)
    authorized.add(run.PRED)
    _, result = run.score(source, time.perf_counter(), False)
    assert not result["promotion"] and result["result"]["passed"]
    authorized.add(run.SCORE)
    assert run.score(source, time.perf_counter(), True)[1] == result
    with pytest.raises(FileExistsError):
        run.fit(source, time.perf_counter(), False)
    run.FORECASTS.write_bytes(run.FORECASTS.read_bytes() + b"x")
    with pytest.raises(ValueError, match="Changed"):
        run.score(source, time.perf_counter(), True)


def test_source_change_and_wrong_legacy_seal_stop(pipeline, monkeypatch):
    source, authorized = pipeline
    run.fit(source, time.perf_counter(), False)
    authorized.add(run.FIT)
    run.predict(source, time.perf_counter(), False)
    authorized.add(run.PRED)
    run.store.PRED.write_text('{"wrong":true}')
    with pytest.raises(ValueError, match="Changed P63"):
        run.score(source, time.perf_counter(), False)
    monkeypatch.setattr(run, "registration", lambda: {**source, "protocol": "different"})
    with pytest.raises(ValueError, match="mid-stage"):
        run.publish(run.SCORE, {"binding": run.binding(source, "fit")})
