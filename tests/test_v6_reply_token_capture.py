from __future__ import annotations

from contextlib import contextmanager, nullcontext
from copy import deepcopy

import numpy as np
import pytest
from scipy.special import log_softmax

from scripts import v6_reply_token as rt
from scripts import v6_reply_token_capture as capture


def parameters():
    weights = np.zeros((100, 11))
    weights[0, 0] = 4
    weights[1, 1] = 4
    critic = np.zeros((3, 19))
    critic[1, 0], critic[2, 0] = -4, 4
    return {"center": np.zeros(99), "scale": np.ones(99), "acoustic": weights,
            "regression": np.zeros((12, 99)), "basis": np.eye(99, 8),
            "prior": np.r_[np.full(5, .2), np.full(6, 1/3)], "critic": critic,
            "dictionary": np.array([[2, 7, -1], [2, 8, -1]], dtype=np.int64)}


def head():
    return rt.Head(parameters())


def rows():
    return [{"context": [13, 5], "prompt": [10, 13, 5, 15], "audio": [[x, i] + [0.0]*97 for x in (0., 2.)],
             "donors": [2*(1-i), 2*(1-i)+1]} for i in (0, 1)]


def scores(t, eos=rt.STOPS[0]):
    raw = np.full(rt.VOCAB, -15, np.float16)
    raw[7], raw[8] = 0, -.25
    if t:
        raw[eos] = 1
    return raw


class Model:
    identity = "a"*64

    def __init__(self, eos=rt.STOPS[0]):
        self.calls = []
        self.eos = eos

    def peak(self):
        return 0

    def verify(self, row):
        assert row["context"] == [13, 5] and row["prompt"] == [10, 13, 5, 15]
        assert set(row) == {"context", "prompt", "donors", "audio"}

    @contextmanager
    def lease(self, code):
        calls = []
        self.calls.append((code, calls))

        def step(ids):
            assert ids == [10, 13, 5, 15] if not calls else len(ids) == 1
            calls.append(list(ids))
            return scores(len(calls)-1, self.eos)

        yield step


def test_native_path_per_code_teacher_sees_full_vocabulary_and_eos():
    runtime, h, panel = Model(), head(), rows()
    answers = [[9, rt.STOPS[0]], [7, rt.STOPS[0]]]
    audit = capture.Auditor()
    out = capture.teacher(runtime, h, panel, 0, answers, audit=audit)
    assert [code for code, _ in runtime.calls] == [0, 0, None, None, 1, 1]
    assert out["native_paths"] == 6 and out["native_positions"] == 12
    base = log_softmax(scores(0).astype(float))
    stop = log_softmax(scores(1).astype(float))[rt.STOPS[0]]
    for arm in rt.ARMS:
        for k in range(2):
            assert out["arms"][arm][k][0] == pytest.approx((base[9] + stop)/2, abs=1e-12)
    assert out["arms"]["full"][0][1] < out["arms"]["p40"][0][1]
    assert out["arms"]["p40"][0][1] == pytest.approx((base[7] + stop)/2)
    assert audit.count["eos_positions"] == 22
    assert audit.max_error < 1e-10


def test_generation_is_conditioned_on_receiver_and_current_only_and_restarts_kv():
    runtime, h, panel = Model(), head(), rows()
    assert panel == rows()
    result = capture.generate(runtime, h, panel, 0)
    assert panel == rows()
    assert len(runtime.calls) == 11
    assert sum(code is None for code, _ in runtime.calls) == 1
    assert result["arms"]["text"][0] == result["arms"]["text"][1]
    for arm, items in result["arms"].items():
        assert [v["code"] for v in items] == ([None, None] if arm == "text" else [0, 1])
        assert all(v["finish"] == "stop" and v["terminal"] == rt.STOPS[0] for v in items)
        assert all(v["total_s"] >= v["first_s"] >= v["prepare_s"] >= 0 for v in items)
    assert result["arms"]["p40"][0]["ids"] == [7]
    assert result["arms"]["full"][0]["ids"] == [8]
    assert result["arms"]["full"][0]["events"]["changes"] == 1
    panel[0]["answer"] = 1
    with pytest.raises(ValueError, match="query_projection"):
        capture.generate(runtime, h, panel, 0)


def test_donor_missing_and_matched_code_controls():
    panel, h = rows(), head()
    panel[0]["donors"][0] = None
    result = capture.generate(Model(), h, panel, 0)
    assert result["arms"]["donor"][0] is None
    assert all(result["arms"][arm][0] for arm in rt.ARMS if arm != "donor")
    panel[0]["donors"][0] = 0
    with pytest.raises(ValueError, match="donor_index"):
        capture.generate(Model(), h, panel, 0)
    panel[0]["donors"][0] = 3
    with pytest.raises(ValueError, match="donor_emotion"):
        capture.generate(Model(), h, panel, 0)


def test_terminal_reserved_or_cap_are_separate_and_never_mask_logits(monkeypatch):
    panel, h = rows(), head()
    _, choices = capture.conditions(h, panel, 0)
    p = choices["full", 0]
    prompt = panel[0]["prompt"]
    item = capture.generate_one(Model(rt.VOCAB-1), h, p, prompt)
    assert (item["ids"], item["terminal"], item["finish"]) == ([8], rt.VOCAB-1, "reserved")
    item = capture.generate_one(Model(rt.STOPS[1]), h, p, prompt)
    assert (item["terminal"], item["finish"]) == (rt.STOPS[1], "stop")
    monkeypatch.setattr(rt, "GREEDY", 1)
    item = capture.generate_one(Model(), h, p, prompt)
    assert (item["ids"], item["terminal"], item["finish"]) == ([8], None, "cap")


def test_replay_matches_prefix_and_teacher_without_requiring_timing():
    panel, h = rows(), head()
    answers = [[9, 7, rt.STOPS[0]], [9, 8, rt.STOPS[0]]]
    free = capture.generate(Model(), h, panel, 0)
    forced = capture.teacher(Model(), h, panel, 0, answers)
    free["arms"]["full"][0]["total_s"] += 2
    result = capture.replay(Model(), h, panel, 0, answers, free, forced)
    assert result["available"] and result["max_logp_error"] == 0
    assert result["checked"]["same_native_prefix"] and result["checked"]["same_condition_prefix"]
    assert result["checked"]["zero_token_parity"] == result["checked"]["decisions"]
    changed = deepcopy(free)
    changed["arms"]["p40"][0]["ids"] = [8]
    with pytest.raises(ValueError, match="generation_replay"):
        capture.replay(Model(), h, panel, 0, answers, changed, forced)
    forced["arms"]["donor"][0][1] += .01
    with pytest.raises(ValueError, match="teacher_replay"):
        capture.replay(Model(), h, panel, 0, answers, free, forced)
    assert capture.replay(Model(), h, [None], 0, None, None, None) == {"available": False}


def test_replay_rejects_same_prefix_logit_drift_and_incorrect_off_support_mass():
    h = head()
    _, choices = capture.conditions(h, rows(), 0)
    path = choices["full", 0]
    raw = scores(0)
    decision = h.adjust(path.token, [], raw)
    check = capture.Auditor()
    check.observe(h, path, [], raw, decision)
    changed = raw.copy()
    changed[rt.VOCAB-1] -= 1
    with pytest.raises(ValueError, match="same_native_prefix"):
        check.observe(h, path, [], changed, decision)
    with pytest.raises(ValueError, match="dense_normalization"):
        check.observe(h, path, [], raw, decision, 9, 0.0)


def test_real_adapter_rechecks_renderer_and_tokenizer_without_loading_mlx():
    panel = rows()

    class Vocab:
        def decode(self, ids, **kwargs):
            assert ids == [13, 5]
            return "ordinary words"

        def encode(self, text, **kwargs):
            assert text == "ordinary words"
            return [13, 5]

    def render(**kwargs):
        assert kwargs == {"history": [], "num_audio_tokens": 0, "user_text": "ordinary words",
                          "system_prompt": capture.SYSTEM}
        return [10, 13, 5, 15]

    runtime = capture.Apple(None, render, Vocab(), None, None, None, None)
    runtime.verify(panel[0])
    panel[0]["prompt"][0] += 1
    with pytest.raises(ValueError, match="native_chat_parity"):
        runtime.verify(panel[0])


def test_staged_roundtrip_never_opens_identity_before_all_three_committed_seals(tmp_path, monkeypatch):
    from scripts import v6_reply_token_data as data
    from scripts import v6_reply_token_fit as fit
    from scripts import v6_reply_token_run as run

    released = {}
    joins = []
    directory = tmp_path.resolve()

    def check_receipt(path):
        if path not in released or released[path] != run.file_hash(path):
            raise ValueError("uncommitted_receipt")
        return released[path]

    def join(*args):
        assert all(run.path(stage) in released for stage in run.CAPTURES)
        joins.append(True)
        return [[0, 1], [1, 0]]

    class Vocab:
        def decode(self, tokens, **kwargs):
            return " ".join("yes" if t == 8 else "no" for t in tokens)

    monkeypatch.setattr(run, "LOCAL", directory / "local")
    monkeypatch.setattr(run, "PLAN", directory / "plan.json")
    monkeypatch.setattr(run, "preflight", lambda: {"plan": "x", "sources": "y", "receipts": {}})
    monkeypatch.setattr(run, "pinned", check_receipt)
    monkeypatch.setattr(run, "guarded", lambda *args: nullcontext((lambda: None, 0)))
    monkeypatch.setattr(data, "SAMPLE", 2)
    monkeypatch.setattr(data, "REPLAY", (0, 1))
    monkeypatch.setattr(data, "train", lambda: ({"mock": True}, {}))
    monkeypatch.setattr(data, "examples", lambda x: x)
    monkeypatch.setattr(fit, "fit", lambda x: (parameters(), {}))
    monkeypatch.setattr(data, "development", lambda h: ({"dev": True}, {}))
    monkeypatch.setattr(data, "panel", lambda h, p: ({"order": "lock", "rows": rows()}, {}))
    monkeypatch.setattr(capture, "apple", lambda guard: nullcontext(Model()))
    answers = [[8, rt.STOPS[0]], [7, rt.STOPS[0]]]
    monkeypatch.setattr(data, "references", lambda q: ({"order": q["order"], "rows": [answers, answers]}, {}))
    monkeypatch.setattr(data, "tokenizer", Vocab)
    monkeypatch.setattr(data, "join", join)
    deadline = run.utc("2030-01-01T00:00:00Z")
    for stage in run.STAGES:
        assert not joins
        if stage in run.CAPTURES:
            assert not run.run(stage, 1, deadline)["sealed"]
            assert not run.path(stage).exists()
            result = run.run(stage, 1, deadline)
        else:
            result = run.run(stage, None, None)
        assert result["sealed"]
        if stage != "score":
            with pytest.raises(ValueError, match="uncommitted_receipt"):
                run.registration(run.STAGES[run.STAGES.index(stage)+1])
        released[run.path(stage)] = result["sha256"]
    assert joins == [True]
    report = run.read(run.path("score"))
    assert report["audit"]["units"] == 2 and not report["audit"]["promotion"]
    assert report["binding"]["receipts"]["generate"] == released[run.path("generate")]
    with pytest.raises(ValueError, match="already_recorded"):
        run.run("score", None, None)
