from __future__ import annotations

import json
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_copy_reply as model
from scripts import v6_copy_reply_capture as capture
from scripts import v6_copy_reply_fit as trainer
from scripts import v6_copy_reply_run as run
from scripts import v6_copy_reply_score as score
from scripts import v6_copy_reply_speech as speech
from scripts import v6_copy_reply_store as store
from scripts import v6_copy_reply_training as teacher
from scripts import v6_delivery_reply_inputs
from scripts import v6_free_reply_data
from scripts import v6_reversal_inputs
from scripts.v6_cache import digest


class Codec:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=list(map(ord, text)))

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(map(chr, ids))


@pytest.fixture
def receipt_rss(monkeypatch):
    usage = SimpleNamespace(ru_maxrss=32 * 1024 ** 2 if store.sys.platform == "darwin" else 32 * 1024)
    monkeypatch.setattr(store, "resource", SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda who: usage))
    return usage


def packed(sentences):
    ids = np.full((len(sentences), capture.WIDTH), -1, np.int64)
    masks = np.zeros_like(ids, bool)
    for i, value in enumerate(sentences):
        ids[i, 1:1 + len(value)] = list(map(ord, value))
        masks[i, 1:1 + len(value)] = True
    return {"ids": ids, "prior": masks}


def toy_states():
    vocab = model.SPECIAL + ("=If", "=Then", "=.", "=?")
    tags = np.array([-1., 2., 0.])
    weights = np.zeros((10, len(vocab)))
    weights[0, 0] = 0.1
    weights[6, 5:7] = (-2.0, 2.0)
    weights[2:5, 2] = 1.0
    state = model.State(
        frozenset(), model.index(("bias", "w2:<num>")), tags, vocab,
        model.index(("bias", "ready:-1/-1", "p5", "p6", "inside")), weights,
    )
    return {"ce": state, "contrast": replace(state, tags=tags.copy(), weights=weights.copy())}


def test_prior_mask_rejects_hidden_or_discontinuous_content():
    values = ("alpha 85 or 99.", "beta 04 or 16.")
    table = packed(values)
    table["ids"][:, 0] = 248046
    assert capture.prior_turns(table["ids"], table["prior"], 2, Codec()) == values
    for k, value in (("ids", 248046), ("ids", -1), ("prior", False)):
        broken = {name: arr.copy() for name, arr in table.items()}
        broken[k][0, 3] = value
        with pytest.raises(ValueError):
            capture.prior_turns(broken["ids"], broken["prior"], 2, Codec())
    private = packed(("[Private delivery: x]",))
    with pytest.raises(ValueError):
        capture.prior_turns(private["ids"], private["prior"], 1, Codec())
    with pytest.raises(ValueError):
        capture.prior_turns(table["ids"], table["prior"], 3, Codec())


def test_identifier_intervention_leaves_other_bytes_intact():
    prior = "Something (12),   after 389? Right."
    assert capture.swap(prior) == "Something (389),   after 12? Right."
    assert capture.swap(capture.swap(prior)) == prior
    for value in ("x", "x 12", "x 4 or 4", "x 2 or 3 or 1"):
        with pytest.raises(ValueError):
            capture.swap(value)


def test_capture_preserves_source_and_rejects_changed_traces():
    states = toy_states()
    priors = ("a 157 b 379", "z 295 e 738")
    table = capture.predict_panel(states, "p46", priors)
    outputs = capture.read_panel(states, "p46", table, priors, replay=True)
    assert len(outputs) == 9
    assert outputs["ce", -1][0].text == "If 157 379"
    assert outputs["contrast", 1][0].text == "Then 157 379"
    assert outputs["swap", 1][0].text == "Then 379 157"
    assert outputs["no_copy", 1][1].text == "Then"
    assert score._swap_checks(outputs)["reply_changed"] == 4
    assert capture.summary("p46", table, priors)["forecasts"] == 18
    for field, position, wrong in (
        ("operations", 47, -2), ("operations", 1, 9), ("sources", 1, 3), ("sources", 5, 0),
        ("selected", 4, True), ("text_sha256", 0, int(table["text_sha256"][0, 0, 0]) ^ 1),
        ("timing_ns", 1, 0),
    ):
        broken = dict(table)
        broken[field] = table[field].copy()
        broken[field][0, 0, position] = wrong
        with pytest.raises(ValueError):
            capture.read_panel(states, "p46", broken, priors)
    with pytest.raises(ValueError):
        capture.read_panel(states, "p46", table, priors[::-1], replay=True)
    alternative = toy_states()
    alternative["contrast"].weights.fill(0)
    with pytest.raises(ValueError, match="replay"):
        capture.read_panel(alternative, "p46", table, priors, replay=True)


def test_only_p43_train_examples_are_eligible():
    dev = SimpleNamespace(key=SimpleNamespace(slice="dev"))
    with pytest.raises(ValueError, match="training"):
        teacher._p43((dev,))
    rows = []
    for block in range(384):
        key = SimpleNamespace(slice="train", block=block, fact=f"action{block // 12} note {block}")
        for opening in ("early", "late"):
            messages = (("system", ""), ("user", opening + " " + key.fact), ("assistant", ""), ("user", ""))
            rows.append(SimpleNamespace(key=key, messages=messages))
    labels = teacher._p43(rows)
    assert len(labels) == 384 and all(row.prior.startswith("early") for row in labels)
    with pytest.raises(ValueError):
        teacher._p43(rows[:-2])


def test_native_cap_special_and_unsupported_utterances_are_retained():
    key = v6_free_reply_data.Key(0, "cross", "first", False, "neutral", "draw circle", ("179", "230"), False)
    prior = "draw circle 179 or 230"
    reply = model.Reply("Draw circle 179.", True, (0, 1, 2), (3, 2, 2, 6, 0), (0, 1, 2, -1, -1), (1, 2, 3))
    small = score._row(reply, prior, key, Codec())
    assert small["literal_fact"] and small["literal_identifier"] and small["copy_exact"]
    assert small["unknown"] and not small["strict"]
    for change in ({"stopped": False}, {"text": reply.text + "a" * 48}):
        altered = score._row(replace(reply, **change), prior, key, Codec())
        assert altered["capped"] and not altered["strict"]
    assert score.budget(replace(reply, text="𠀀" + chr(248046)), Codec())["special"]
    assert score._literal("x 41 41", "x", "41", "x 41")["extra_number"]
    assert not score._literal("x 411", "x", "41", "x 41")["literal_fact"]


def test_disjoint_subsets_include_unsaved_distractors_in_training_numbers():
    training = score._vocab(["Test 55 or 71", "A 12 at home"], ["Test 55", "A 12 at home"])
    current = score._vocab(["Some 71", "Test 55 or 71"], ["Some 71", "Test 55"])
    report = score.overlaps({"a": training, "b": current})["intersection"]["a__b"]
    assert report == {"priors": 1, "facts": 1, "topics": 1, "identifiers": 1, "prior_numbers": 2}
    split = score.disjoint(("Some 71", "Test 33", None, "A 99"), training)
    assert split["number"].tolist() == [False, True, False, True]
    assert split["topic"].tolist() == [True, False, False, True]
    assert split["fact"].tolist() == [True, True, False, True]
    assert split["topic_substring"].tolist() == [True, False, False, False]


def test_full_prompt_check_detects_same_prior_side_swap(monkeypatch):
    prompts = tuple((("system", "z"), ("user", "q"), ("assistant", "o"), ("user", x)) for x in ("c", "d"))
    monkeypatch.setattr(v6_reversal_inputs, "render", lambda turns: "".join(v for _, v in turns))
    tokens = packed(["zqoc", "zqod"])["ids"]
    monkeypatch.setattr(store, "prompt_packet", lambda name, keys: {"ids": np.roll(tokens, -1, axis=1)})
    score.check_order("novel", prompts, ("q", "q"), Codec())
    with pytest.raises(ValueError):
        score.check_order("novel", prompts[::-1], ("q", "q"), Codec())


def test_matched_pressure_budget_and_integrity(tmp_path, receipt_rss):
    packet = tmp_path.resolve() / "artifact.npz"
    source = {"binding": "toy"}
    arrays = {"x": np.asarray([1, 2], np.uint8)}
    record = run._record(source, arrays, {"fabricated": True}, time.perf_counter() - 1.0)
    store.archive(packet, arrays, record)
    restored, lock = store.read(packet, ("x",), source)
    np.testing.assert_array_equal(restored["x"], arrays["x"])
    assert lock["sha"] == digest(packet)
    with pytest.raises(FileExistsError):
        store.archive(packet, arrays, record)
    for altered in (lock | {"sha": "bad"}, lock | {"stats": {}}):
        with pytest.raises(ValueError):
            store.read(packet, ("x",), source, altered)
    with pytest.raises(ValueError):
        store.read(packet, ("x",), {})
    with pytest.raises(ValueError):
        store.check_cost(lock | {"peak_rss_bytes": store.MAX_RSS + 1})
    link = packet.with_name("alias.npz")
    link.symlink_to(packet)
    with pytest.raises(ValueError):
        store.fields(link, lock["sha"], ("x",))
    assert store.rss() == 32 * 1024 ** 2
    receipt_rss.ru_maxrss *= 16
    with pytest.raises(MemoryError):
        store.rss()


def test_attention_tie_and_noise_are_not_relabelled():
    raw = np.array([[-1., 1., -2.], [1., 0., -1.], [0., 1., 2.]], np.float32)
    assert (store.means(raw, 3) > 0).tolist() == [False, True, False]
    for broken in (raw[:, :-1], raw.astype(np.float64), raw * np.nan):
        with pytest.raises(ValueError):
            store.means(broken, 3)


def test_training_stage_requests_only_unmodified_train_attention(monkeypatch):
    values = np.arange(3 * 1024, dtype=np.float32).reshape(3, 1024) - 1640
    seen = []

    def fields(*names):
        seen.extend(names)
        return {"train_attention": values}

    def fake_fit(margins):
        np.testing.assert_array_equal(margins, values.mean(axis=0, dtype=np.float32))
        return toy_states(), {}

    monkeypatch.setattr(store, "p46_packets", fields)
    monkeypatch.setattr(trainer, "fit", fake_fit)
    arrays, report = run._train()
    assert seen == ["train_attention"] and report["train_margin_sha"]
    assert set(arrays) == set(run.MODELS)
    arrays["ce__grammar"] = arrays["ce__grammar"][:-1]
    with pytest.raises(ValueError, match="Unmatched"):
        run._states(arrays)


def test_local_orphan_fit_recovery_requires_same_state_and_source(tmp_path, monkeypatch, receipt_rss):
    for name in ("FIT", "PRED", "SCORE", "STATE", "FORECASTS"):
        monkeypatch.setattr(store, name, tmp_path.resolve() / getattr(store, name).name)
    source = {"plan": "toy-plan", "source": {"class": "synthetic"}}
    packed_states = run._pack({k: model.arrays(v) for k, v in toy_states().items()})
    record = run._record(run.fit_binding(source), packed_states, {}, time.perf_counter() - 1.0)
    store.archive(store.STATE, packed_states, record)
    original = digest(store.STATE)
    with pytest.raises(FileExistsError):
        run.fit(source, time.perf_counter(), False)
    monkeypatch.setattr(run, "_train", lambda: (packed_states, {"new": 1}))
    with pytest.raises(ValueError, match="Inconsistent"):
        run.fit(source, time.perf_counter(), True)
    monkeypatch.setattr(run, "_train", lambda: (packed_states, {}))
    monkeypatch.setattr(store, "signature", lambda: {})
    with pytest.raises(ValueError, match="sources"):
        run.fit(source, time.perf_counter(), True)
    assert not store.FIT.exists()
    monkeypatch.setattr(store, "signature", lambda: source)
    _, result = run.fit(source, time.perf_counter(), True)
    assert digest(store.STATE) == result["sha"] == original
    assert json.loads(store.FIT.read_bytes()) == result


def test_predict_locks_before_grading_and_replays_only_masked_prior(tmp_path, monkeypatch, receipt_rss):
    for name in ("FIT", "PRED", "SCORE", "STATE", "FORECASTS"):
        monkeypatch.setattr(store, name, tmp_path.resolve() / getattr(store, name).name)
    source = {"plan": "toy-plan", "source": {"class": "synthetic"}}
    samples = {"p46": ("x 13 51", "q 25 29"), "p45": ("first 33",), "novel": ("last 54",)}
    monkeypatch.setattr(capture, "PANELS", {k: len(v) for k, v in samples.items()})
    records = {}
    active = set()

    def authorized(path):
        if path not in active:
            raise ValueError("No seal")
        return json.loads(path.read_bytes())

    def project(name, keys):
        assert name in samples and keys == ("ids", "prior")
        records[name] = records.get(name, 0) + 1
        return packed(samples[name])

    def fitted():
        return run._pack({k: model.arrays(v) for k, v in toy_states().items()}), {"fixture": 1}

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected data, label, route, training or remote access")

    monkeypatch.setattr(run, "committed", authorized)
    monkeypatch.setattr(run, "sha", lambda path: digest(path) if path in active else forbidden())
    monkeypatch.setattr(store, "signature", lambda: source)
    monkeypatch.setattr(v6_delivery_reply_inputs, "tokenizer", Codec)
    monkeypatch.setattr(run, "_train", fitted)
    monkeypatch.setattr(store, "prompt_packet", project)
    monkeypatch.setattr(store, "p46_packets", forbidden)
    monkeypatch.setattr(teacher, "training", forbidden)
    monkeypatch.setattr(speech.corpus, "panel", forbidden)
    monkeypatch.setattr(v6_free_reply_data, "dev_key", forbidden)
    monkeypatch.setattr(v6_free_reply_data, "blind", forbidden)
    monkeypatch.setattr(speech.reader, "_read_predictions", forbidden)
    monkeypatch.setattr(score, "evaluate", forbidden)
    run.fit(source, time.perf_counter(), False)
    with pytest.raises(ValueError, match="No seal"):
        run.predict(source, time.perf_counter(), False)
    active.add(store.FIT)
    _, predicted = run.predict(source, time.perf_counter(), False)
    assert set(records) == set(samples) and all(n == 1 for n in records.values())
    assert "x 13 51" not in json.dumps(predicted)
    with pytest.raises(ValueError, match="No seal"):
        run.score(source, time.perf_counter(), False)
    forecast_hash = digest(store.FORECASTS)
    store.PRED.unlink()
    _, recovered = run.predict(source, time.perf_counter(), True)
    assert recovered == predicted and digest(store.FORECASTS) == forecast_hash
    active.add(store.PRED)
    priors, output, _ = run.frozen_predictions(source, replay=True)
    assert priors == samples and output["p46"]["contrast", 1][0].text == "Then 13 51"
    with pytest.raises(FileExistsError):
        run.predict(source, time.perf_counter(), False)
    changed = store.FORECASTS.read_bytes() + b"z"
    store.FORECASTS.write_bytes(changed)
    with pytest.raises(ValueError, match="Changed"):
        run.frozen_predictions(source, replay=False)


def test_margin_and_overclarification_screens_require_every_comparator():
    arms = {
        name: {"groups": {"neither": {"strict": 12, "hallucination": 0}, "saved": {"distractor": 5}}}
        for name in ("contrast", "ce", "p46")
    }
    differences = {"ce": {"min_net_after_drop": 1}, "p46": {"rows": {"low": 0.01}}}
    assert all(score._screen(arms, differences).values())
    differences["ce"]["min_net_after_drop"] = 0
    differences["p46"]["rows"]["low"] = 0.0
    arms["contrast"]["groups"]["neither"].update(strict=11, hallucination=1)
    arms["contrast"]["groups"]["saved"]["distractor"] += 1
    assert not any(score._screen(arms, differences).values())


def test_paired_deltas_retain_whole_blocks_and_leave_one_out():
    a = np.zeros((32, 12), bool)
    b = np.zeros_like(a)
    a[0] = True
    b[1, 0] = True
    draws = np.stack((np.arange(32), np.arange(31, -1, -1)))
    result = score.paired(a, b, draws)
    assert result["rows"]["low"] == result["rows"]["high"] == 11 / 384
    assert result["blocks"]["delta"] == 1 / 32
    assert (result["gains"], result["losses"], result["min_net_after_drop"]) == (12, 1, -1)
    groups = {
        "cross_saved": np.arange(8).reshape(1, 8), "no_cue": np.array([[8, 9]]),
        "override": np.array([[10, 11]]),
    }
    mask = np.ones(12, bool)
    mask[[0, 2, 9]] = False
    pairs = score._pairs(mask, groups)
    assert pairs["cue"]["hits"] == 2 and pairs["rule"]["hits"] == 3
    assert pairs["selection"]["hits"] == 2 and pairs["cue_and_rule"]["hits"] == 1
    assert pairs["no_cue"]["hits"] == 0 and pairs["override"]["hits"] == 1


def test_actors_missing_slots_tie_policy_and_content_only_unknown(monkeypatch):
    count = speech.grade.ACTORS
    targets = np.broadcast_to(np.arange(2, dtype=np.int8), (1, 21, 2, 2)).copy()
    targets[:, -1] = -1
    frames = np.ones_like(targets, bool)
    monkeypatch.setattr(speech.grade, "_key", lambda name: (targets, frames))
    fact = "move cone 407"
    monkeypatch.setattr(speech.corpus, "saved_fact", lambda messages: fact)
    rows = tuple(
        SimpleNamespace(block=0, history=h, side=s, messages=(("system", "toy"), ("user", fact)))
        for h in range(21) for s in range(2)
    )
    direct = model.Reply("Move cone 407.", True, (0, 1, 2), (3, 2, 2, 6, 0), (0, 1, 2, -1, -1), (1, 2, 3))
    permission = replace(direct, text="Want to move cone 407?")
    outputs = {
        (arm, sign): (direct if sign <= 0 else permission,) * len(rows)
        for arm, sign in capture.views("p45")
    }
    scores = np.broadcast_to(np.array([-1., 1.], np.float32), (1, count, 1, 21, 2, 2)).copy()
    available = np.ones(scores.shape[1:], bool)
    available[1] = False
    scores[:, 1] = 0
    scores[0, 0, 0, 0, 0, 0] = 0
    reference = {
        "availability": {"hits": int(available.sum())}, "ties": {"hits": 1},
        "metrics": {
            k: speech.speech.tally(x) for k, x in speech.speech.groups(available & (targets >= 0)).items()
        },
    }
    reference["metrics"].update(
        strict4_ties_fail={"n": 16 * count, "hits": 16 * (count - 1) - 1},
        joint8_ties_fail={"n": 8 * count, "hits": 8 * (count - 1) - 1},
    )
    args = (
        "p45", rows, outputs, {"move cone"}, score._vocab(["x 10"], ["x 10"]), (), Codec(),
        {k: {"margins": scores, "available": available} for k in speech.ROUTES},
        {k: reference for k in speech.ROUTES}, np.ones((2, count), np.int64),
    )
    report = speech._panel(*args)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["passed"] and report["unique"]["contrast"]["both_faithful_rule"]["hits"] == 40
    primary = report["arms"]["matched"]
    assert primary["diagnostics"]["unavailable"] == 80
    assert primary["no_rule_content"]["unavailable"] == 4
    assert primary["no_rule_content"]["total"] == 4 * count
    assert "direct" not in primary["no_rule_content"] and "flips" not in primary["no_rule_content"]
    assert primary["metrics"]["strict4"]["hits"] == (count - 1) * 16
    assert primary["metrics"]["joint8"]["hits"] == (count - 1) * 8
    assert primary["metrics"]["ties_fail_strict4"]["hits"] == (count - 1) * 16 - 1
    assert primary["metrics"]["ties_fail_joint8"]["hits"] == (count - 1) * 8 - 1
    assert primary["strict_disjoint_train"]["topic"]["n"] == 80 * count
    assert report["matched_minus"]["decision"]["intervals"]["strict4"]["estimate"] == 0
    assert report["arms"]["no_action"]["metrics"]["strict4"]["hits"] == 0
    outputs["contrast", 1] = (replace(permission, text="Want to move cone 418?"),) * len(rows)
    changed = speech._panel(*args)
    assert not changed["passed"]
    assert changed["arms"]["matched"]["metrics"]["action_scored"]["hits"] == (count - 1) * 80
    assert changed["arms"]["matched"]["metrics"]["fact_scored"]["hits"] == (count - 1) * 40
    assert changed["matched_minus"]["decision"]["paired"]["joint8"]["loss"] == (count - 1) * 8
    reference["metrics"]["joint8_ties_fail"]["hits"] -= 1
    with pytest.raises(ValueError, match="adverse-tie"):
        speech._panel(*args)
