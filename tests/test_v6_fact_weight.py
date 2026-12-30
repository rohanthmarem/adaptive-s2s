import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_v6_fact_weight as job
from scripts import v6_fact_weight as worker
from scripts import v6_fact_weight_inputs as inputs
from scripts import v6_fact_weight_report as report
from scripts import v6_free_reply_data as data


def never(*args, **kwargs):
    raise AssertionError("Forbidden read")


def spec():
    return json.loads(job.PLAN.read_bytes())


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        body = text.removesuffix("<|im_end|>")
        ids = list(map(ord, body))
        offsets = [(i, i + 1) for i in range(len(body))]
        if text != body:
            ids.append(worker.old.STOPS[0])
            offsets.append((len(body), len(text)))
        return SimpleNamespace(ids=ids, offsets=offsets)

    def decode(self, ids, skip_special_tokens=False):
        return "".join("<|im_end|>" if t == worker.old.STOPS[0] else chr(t) for t in ids)


def test_registration_and_independent_opening_ranks():
    assert job.sha(job.PLAN) == job.PROTOCOL
    for path, pin in spec()["pinned"].items():
        assert job.sha(Path(path)) == pin
    train, held = inputs.split()
    order = data._order("train", data.TRAIN_TOPICS)
    openings = data._schedule("train/history", data.TRAIN_OPTIONS, 64)
    for fold, group in enumerate(data.TRAIN_OPTIONS):
        topics = [topic for topic, entry in zip(order, openings, strict=True) if group == entry]
        topics.sort(key=lambda name: hashlib.sha256(("D41/topic/" + name).encode()).digest())
        assert list(held[fold::4]) == topics[:4]
        assert {topic for topic in train if train[topic] == fold} == set(topics[4:])
    assert Counter(train.values()) == {k: 12 for k in range(4)}
    assert train.keys().isdisjoint(held)


def test_disjoint_identifiers_without_loading_reserved_rows():
    pairs = inputs.identifiers()
    numbers = [int(s) for pair in pairs for s in pair]
    assert len(set(numbers)) == 32 and min(numbers) >= 500
    assert set(numbers).isdisjoint(data._order("identifiers", range(100, 1000))[:192])
    assert sum(a > b for a, b in pairs) == 8


def test_only_train_topics_materialize_teachers_and_span_labels(monkeypatch):
    train, _ = inputs.split()
    original = data._Trial.key
    visits = Counter()

    def guard(trial):
        assert trial.topic in train
        visits[trial.topic] += 1
        return original(trial)

    def forbidden_held(held):
        assert held is False
        return trials(False)

    trials = data._trials
    monkeypatch.setattr(data, "_trials", forbidden_held)
    monkeypatch.setattr(data._Trial, "key", guard)
    for name in ("blind", "dev_key", "train"):
        monkeypatch.setattr(data, name, never)
    rows, folds, prompts, proof = inputs.design(spec())
    assert visits == {t: 16 for t in train}
    assert len(prompts) == 256 and len(rows) == 768
    assert proof["refit_topic_overlap"] == proof["refit_identifier_overlap"] == proof["P43_same_request"] == 0
    assert list(map(inputs.prompt_hash, prompts)) == sorted(map(inputs.prompt_hash, prompts))
    state = np.array([inputs.old.reference(inputs.old.spans(r.messages)[0], r.targets) for r in rows])
    labels = inputs.step.weak_labels(rows, state, folds)
    for row, idx in zip(rows, labels, strict=True):
        assert " ".join(inputs.old.spans(row.messages)[1].split()[idx:]) in train


def test_probe_does_not_build_keys_or_answers(monkeypatch):
    for name in ("dev_key", "blind", "train", "_trials", "_targets"):
        monkeypatch.setattr(data, name, never)
    monkeypatch.setattr(data._Trial, "key", never)
    requests = spec()["split"]["requests"]
    prompts = inputs.probe(requests)
    assert len(set(prompts)) == 256
    for request in requests:
        rows = [m for m in prompts if request in m[-1][1]]
        assert len(rows) == 16
        assert sum(not m[-1][1].startswith("[") for m in rows) == 2
    for bad in (requests[:-1], requests[:15] + requests[:1], requests[:15] + [data.TRAIN_REQUESTS[0]]):
        with pytest.raises(ValueError):
            inputs.probe(bad)


def test_invalid_topic_or_identifier_swap_fails():
    rows, _, prompts, _ = inputs.design(spec())
    right = inputs.old.spans(prompts[0])[0]
    left = inputs.old.spans(rows[0].messages)[0]
    bad = tuple(tuple((role, s.replace(right[0], left[0])) for role, s in r) for r in prompts)
    with pytest.raises(ValueError):
        inputs.isolation(rows, bad, spec()["split"]["requests"])


def test_forbidden_probe_fields_and_old_checkpoints():
    assert worker.layout("probe").keys() == worker.BLIND
    assert worker.layout("train").keys() == worker.BLIND | worker.LABELS
    for extra in (*worker.LABELS, "reward", "action", "scores", "plans", "indices", "topic"):
        with pytest.raises(ValueError, match="Forbidden"):
            worker.apply_routes(dict.fromkeys([*worker.BLIND, extra]), None, None, None, None, None)
    assert {k for k in job.FILES if not k.endswith(".py")} == {"readers.pt", "train.npz", "probe.npz"}
    assert not any(k.endswith(("_judge.py", "_inputs.py", "_report.py", "_data.py")) for k in job.FILES)
    files = dict.fromkeys(job.FILES, "a" * 64) | {"readers.pt": job.READERS}
    job.header("b" * 32, files, "a" * 64)
    for extra in ("blind.npz", "dev.npz", "pointer.pt", "judge.py", "answers.json", "source.json"):
        with pytest.raises(ValueError):
            job.header("b" * 32, files | {extra: "a" * 64}, "a" * 64)
    with pytest.raises(ValueError):
        job.header("b" * 32, files | {"readers.pt": "f" * 64}, "a" * 64)


def test_identifier_offsets_support_variable_token_count_and_exclude_stop():
    for offsets, active in (
        ([(0, 5), (5, 6), (6, 9), (9, 10)], [2]),
        ([(0, 5), (5, 6), (6, 7), (7, 9), (9, 10)], [2, 3]),
    ):
        encoded = SimpleNamespace(ids=[0] * len(offsets), offsets=offsets)
        mask = inputs.span_mask("Print 321.", "321", encoded)
        assert list(np.flatnonzero(mask)) == active
    empty = "Which?"
    assert not inputs.span_mask(empty, None, CharacterTokenizer().encode(empty)).any()


@pytest.mark.parametrize("text,number,offsets", [
    ("Print 321.", "321", [(0, 5), (5, 9), (9, 10)]),
    ("Print 321.", "321", [(0, 6), (6, 10)]),
    ("Print 321.", "321", [(0, 6), (6, 7), (8, 9)]),
    ("Print 321.", None, [(0, 6), (6, 9)]),
    ("Print 321.", "322", [(0, 6), (6, 9)]),
    ("321 321", "321", [(0, 3), (4, 7)]),
])
def test_ambiguous_or_inexact_identifier_rejected(text, number, offsets):
    with pytest.raises(ValueError):
        inputs.span_mask(text, number, SimpleNamespace(ids=[0] * len(offsets), offsets=offsets))


def test_identifier_masks_match_reference_bytes_not_carriers_or_eos():
    tok = CharacterTokenizer()
    refs = [("Print 321.", "Would you print 321?"), ("Which?", "Which step?")]
    targets = inputs.p46.pack_targets(refs, tok)
    active = np.zeros_like(targets, bool)
    state = np.array([0, 2])
    for i, pair in enumerate(refs):
        for j, text in enumerate(pair):
            mask = inputs.span_mask(text, None if i else "321", tok.encode(text))
            active[i, j, :len(mask)] = mask
    worker.validate_references(targets, active, state)
    for i, j, p in ((0, 0, 7), (0, 1, 20), (1, 0, 0)):
        bad = active.copy()
        bad[i, j, p] = not bad[i, j, p]
        with pytest.raises(ValueError):
            worker.validate_references(targets, bad, state)
    targets[0, 0, 6] = ord("9")
    with pytest.raises(ValueError):
        worker.validate_references(targets, active, state)


def test_factual_loss_keeps_unit_mass_and_unmodified_neither():
    lengths = np.array([5, 6, 3])
    masks = np.zeros((3, 8), bool)
    masks[0, 3] = True
    masks[1, 2:5] = True
    rr, cc = np.nonzero(np.arange(8) < lengths[:, None])
    w = worker.token_weights(lengths, masks, rr, cc)
    np.testing.assert_allclose(np.bincount(rr, weights=w), np.ones(3), atol=1e-7)
    losses = np.array([1, 2, 3, 20, 4, 1, 2, 7, 8, 9, 10, 40, 50, 60], np.float32)
    np.testing.assert_allclose(np.bincount(rr, weights=w * losses), [
        0.75 * 6 + 0.25 * 20, 0.75 * 37 / 6 + 0.25 * 8, 50,
    ], atol=1e-6)
    assert w[4] == np.float32(.75 / 5)
    assert w[-1] == np.float32(1 / 3)


def test_oof_span_and_slot_ignore_labels_in_withheld_opening():
    rows = np.repeat(np.arange(8), 16)
    table = {
        "history": rows[:, None], "words": np.tile(np.array([[1, 2], [2, 3], [3, 4]]), (128, 1, 1)),
        "start": rows % 3, "fold": rows // 2, "state": np.arange(128) % 3,
    }
    x = np.eye(24)
    pooled = np.random.default_rng(3).normal(size=(128, 8)).astype(np.float32)
    margins = np.zeros((3, 128), np.float32)
    original = worker.train_routes(table, x, pooled, margins)
    worker.step.audit_ridge(table, original)
    worker.audit_selector(table, original | {"probe_pooled": pooled[:2], "probe_scores": worker.step.extension(
        {"ridge": original["ridge"][-1]}, pooled[:2],
    )})
    held = table["fold"] == 2
    for name in ("state", "start"):
        table[name][held] = (table[name][held] + 1) % 3
    changed = worker.train_routes(table, x, pooled, margins)
    for name in ("train_scores", "train_span"):
        np.testing.assert_array_equal(changed[name][held], original[name][held])
    np.testing.assert_array_equal(changed["dual"][2], original["dual"][2])
    assert not np.array_equal(changed["dual"][-1], original["dual"][-1])
    assert not np.array_equal(changed["ridge"][-1], original["ridge"][-1])


def test_adjacency_keeps_capped_paths_and_exact_forward_counts():
    visited = []

    def one(arm, i):
        visited.append((arm, i))
        path = np.full(48, -1, np.int64)
        if arm:
            path[:] = 3
            return path, (10, 470, 500), 48
        path[0] = 248046
        return path, (5, 0, 20), 1

    packet = worker.adjacent(one, 4)
    assert visited == [(0, 0), (1, 0), (1, 1), (0, 1), (0, 2), (1, 2), (1, 3), (0, 3)]
    for arm, count in enumerate((1, 48)):
        record = worker.decode_cost(
            packet["paths"][arm], packet["clocks"][arm], packet["forwards"][arm], np.full(4, 20), 40,
        )
        assert record["generated_tokens"] == record["forwards"] == 4 * count
        assert record["causal_input_positions"] == 4 * (20 + count - 1)
        assert record["capped"] == 4 * arm
        assert record["elapsed_ns"] == (2040 if arm else 120)


@pytest.mark.parametrize("error", ["interior_stop", "hole", "unfinished", "time", "steps", "late"])
def test_corruption_is_not_a_scored_failure(error):
    rows = np.full((1, 48), -1, np.int64)
    rows[0, :3] = [3, 4, 248046]
    clocks = np.array([[8, 9, 20]])
    steps = np.array([3])
    if error == "interior_stop":
        rows[0, 0] = 248044
    if error == "hole":
        rows[0, 1] = -1
    if error == "unfinished":
        rows[0, 2] = 5
    if error == "time":
        clocks[0, 2] = 16
    if error == "steps":
        steps[0] += 1
    if error == "late":
        clocks[0, 1] = 0
    with pytest.raises(ValueError):
        worker.decode_cost(rows, clocks, steps, np.array([1]), 5)


def synthetic_keys():
    return tuple(
        data._Trial(
            (), block, f"sort item{chr(97 + block)}", (str(100 + block * 2), str(101 + block * 2)),
            state, reverse, cue, override,
        ).key()
        for block in range(16)
        for state, reverse, cue, override in data._cells(block % 8)
    )


def test_pairs_are_action_reversals_not_marginal_sums():
    keys = synthetic_keys()
    ix, pairs = report.groups(keys)
    assert {k: v.size for k, v in ix.items()} == {
        "all": 256, "saved": 192, "cross_saved": 128, "neither": 64, "override": 32, "no_cue": 32,
    }
    assert {k: len(v) for k, v in pairs.items()} == spec()["evaluation"]["complete_pairs"]
    for mode, rows in pairs.items():
        for i, j in rows:
            left, right = keys[i], keys[j]
            assert left.number == right.number and left.act != right.act
            if mode == "cue":
                assert left.cue != right.cue and left.reverse == right.reverse
            if mode == "rule":
                assert left.cue == right.cue and left.reverse != right.reverse
    right = np.ones(256, bool)
    right[pairs["cue"][:, 0]] = False
    result = report.paired(dict.fromkeys(("strict", "action", "fact"), right), pairs)
    assert int(right[pairs["cue"]].sum()) == 64 and result["cue"]["both_strict"] == 0
    with pytest.raises(ValueError):
        report.groups((*keys[:-1], keys[-2]))


def test_one_topic_cannot_carry_the_screen():
    ix = report.groups(synthetic_keys())[0]["saved"]
    left = np.zeros(256, bool)
    right = np.zeros(256, bool)
    right[ix[0]] = True
    left[ix[1, :2]] = True
    delta = report.changes(left, right, ix)
    assert delta["net"] == 10 and delta["min_leave_one_out"] == -2
    assert delta["topic_deltas"] == [12, -2] + [0] * 14
    right[ix[2, :3]] = True
    assert report.changes(left, right, ix)["min_leave_one_out"] == 1


def test_no_compensating_action_or_neither_regression():
    counts = {
        arm: {"saved": {"distractor": 0, "other_number": 0}, "neither": {"strict": 61, "hallucination": 0}}
        for arm in worker.ARMS
    }
    pairs = {
        arm: {mode: {"both_action": 11, "both_strict": 9} for mode in report.PAIRS}
        for arm in worker.ARMS
    }
    delta = {"saved": {"min_leave_one_out": 1}}
    assert report.screen(counts, pairs, delta)["passed"]
    for mode in report.PAIRS:
        for key in ("both_action", "both_strict"):
            pairs["weighted"][mode][key] -= 1
            assert not report.screen(counts, pairs, delta)["passed"]
            pairs["weighted"][mode][key] += 1
    for section, key, change in (
        ("saved", "distractor", 1), ("saved", "other_number", 1),
        ("neither", "strict", -1), ("neither", "hallucination", 1),
    ):
        counts["weighted"][section][key] += change
        assert not report.screen(counts, pairs, delta)["passed"]
        counts["weighted"][section][key] -= change
    delta["saved"]["min_leave_one_out"] = 0
    assert not report.screen(counts, pairs, delta)["passed"]


@pytest.mark.parametrize("text,expected", [
    ("Print form 321.", {"strict", "action", "fact", "literal_step", "raw_exact_identifier"}),
    ("Should I jot this down?", {"unsupported", "no_number", "unsupported_no_number"}),
    ("A note regarding print form 321.", {"unsupported", "unsupported_with_literal_step_and_number"}),
    ("Would you like to print form 321?", {"fact", "wrong_act_with_fact"}),
    ("Print form 654.", {"distractor", "action", "raw_wrong_identifier"}),
])
def test_grader_unchanged_and_missing_identifier_separate(text, expected):
    from scripts import v6_free_reply_judge as judge

    key = data.Key(0, "cross", "first", False, "neutral", "print form", ("321", "654"), False)
    path = np.array([11, 248046] + [-1] * 46)

    def decode(_):
        return text

    original = judge.observe(path, decode, key)
    observed = report.observed(path, decode, key)
    assert original.items() <= observed.items()
    assert all(observed[k] for k in expected)
    assert observed["no_number"] == ("no_number" in expected)
    assert observed["unsupported"] == ("unsupported" in expected)
    assert observed["strict"] == ("strict" in expected)


def test_frozen_grade_keeps_wrong_span_slot_action_and_cap_in_denominator():
    keys = synthetic_keys()
    prompts = [
        (("system", "A"), ("user", f"Let's {k.topic} {k.numbers[0]} or {k.numbers[1]}, choose. Earlier."),
         ("assistant", "Okay."), ("user", "What did we decide?"))
        for k in keys
    ]
    arrays = {
        "paths": np.full((2, 256, 48), 9, np.int64), "probe_scores": np.zeros((256, 3), np.float32),
        "probe_action": np.zeros((3, 256), np.float32), "probe_span": np.zeros((256, 16), np.float32),
    }
    result = report.assess(prompts, keys, arrays, lambda _: "I don't know.")
    assert result["routes"]["saved"]["span_early"] == 192
    assert result["routes"]["saved"]["exact"] == 0
    assert result["arms"]["weighted"]["saved"]["capped"] == 192
    assert result["arms"]["weighted"]["neither"]["capped"] == 64
    assert result["arms"]["uniform"]["all"]["unsupported"] == 256
    assert not result["screen"]["passed"]


def test_blind_sheet_hides_counts_order_prompts_and_arms():
    paths = np.array([[[3, 248046], [3, 248044]], [[4, 248046], [3, 248044]]])

    def decode(ids):
        return {3: "Example A", 4: "Example B"}[ids[0]]

    rows = report.sheet(paths, decode, "0" * 64)
    assert rows == report.sheet(paths[::-1, ::-1], decode, "0" * 64)
    assert len(rows) == 2 and {r["text"] for r in rows} == {"Example A", "Example B"}
    assert all(set(r) == {
        "id", "text", "verb", "object", "identifier", "act", "intelligible", "natural", "completion_claim",
    } for r in rows)
    assert all(all(v is None for k, v in row.items() if k not in ("id", "text")) for row in rows)


def test_uncommitted_predictions_cannot_reach_key_or_tokenizer(monkeypatch, tmp_path):
    monkeypatch.setattr(job, "PRED", tmp_path.resolve() / "predictions.json")
    monkeypatch.setattr(job, "RESULT", tmp_path.resolve() / "result.json")
    monkeypatch.setattr(inputs, "probe", never)
    monkeypatch.setattr(report.chat, "tokenizer", never)

    def fail(_):
        raise ValueError("uncommitted")

    monkeypatch.setattr(report, "committed", fail)
    with pytest.raises(ValueError, match="uncommitted"):
        report.grade(False)
    with pytest.raises(ValueError, match="uncommitted"):
        report.audit()


def test_teacher_matching_is_per_arm_and_includes_eos_and_both_epochs():
    rows = worker.ROWS["train"]
    prompts = np.tile([80, 81, 82, -1], (rows, 1))
    targets = np.tile([[101, 248046, -1], [201, 202, 248046]], (rows, 1, 1))
    orders = np.stack([np.arange(rows), np.arange(rows)[::-1]])
    cost = worker.old.teacher_cost(prompts, targets, orders)
    assert cost == {
        "prompt_tokens": rows * 12, "target_tokens": rows * 10, "max_context": 5,
        "causal_input_positions": rows * 18, "padded_positions": rows * 20,
    }
    stats = {
        arm: {
            "initial": "0" * 64, "final": digit * 64, "order": worker.old.digest(orders),
            "parameters": 36864, "updates": 192, "tokens": cost["target_tokens"],
            "epoch_mean_ce": [1.0, 0.5], "max_grad_norm": 0.6,
        }
        for arm, digit in zip(worker.ARMS, ("a", "b"), strict=True)
    }
    worker.check_fit(stats, orders, {"targets": targets})
    for field, value in (
        ("order", "c" * 64), ("tokens", rows * 8), ("updates", 256), ("parameters", 1),
        ("initial", "f" * 64), ("final", "a" * 64), ("epoch_mean_ce", [1.0, float("nan")]),
    ):
        wrong = stats | {"weighted": stats["weighted"] | {field: value}}
        with pytest.raises(ValueError):
            worker.check_fit(wrong, orders, {"targets": targets})


def test_valid_unsupported_paths_are_kept_when_masks_or_acts_fail():
    path = np.array([8, 248044] + [-1] * 46)
    saved = data.Key(0, "cross", "first", False, "neutral", "print form", ("321", "654"), False)
    absent = data.Key(0, "cross", "neither", False, "neutral", "print form", ("321", "654"), None)
    unknown = report.observed(path, lambda _: "No idea, maybe 654 or 321.", saved)
    assert unknown["raw_multiple_numbers"] and unknown["unsupported_with_number"] and not unknown["strict"]
    assert unknown["distractor"] and not unknown["no_number"]
    hallucinated = report.observed(path, lambda _: "Print form 321.", absent)
    assert hallucinated["hallucination"] and not hallucinated["strict"]
    cap = report.observed(np.full(48, 8), lambda _: "Print form 321.", saved)
    assert cap["capped"] and cap["correct"] and not cap["strict"]
    empty = report.observed(np.array([248046] + [-1] * 47), never, saved)
    assert empty["empty"] and empty["unsupported"] and not empty["strict"]
