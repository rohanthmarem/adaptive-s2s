import json
import sys
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from scripts import v6_sympatheia_source as source
from scripts import v6_tone_recovery as run
from scripts import v6_tone_recovery_io as files
from scripts import v6_tone_recovery_metrics as metrics
from scripts import v6_tone_recovery_probe as probe


OPENING = "A short sentence starts this reply with gratitude."
CUES = ("plum", "fern", "moss", "sage")


def query(index, topic=None, component=None):
    name = "field" + chr(97 + index // 26) + chr(97 + index % 26)
    prompt = "Where can I find " + (topic or name)
    replies = tuple(f"{OPENING} " + (cue + " ") * 16 + name + "." for cue in CUES)
    return probe.Query(prompt, index if component is None else component, replies)


def synthetic(n=80):
    train = tuple(query(i) for i in range(n))
    dev = (query(100), query(101, component=100), query(102))
    return train, dev


def test_blocking_excludes_entire_train_components_for_every_held_member():
    train = (query(0, "Órbit"), query(1, "unrelated", component=0), query(2, "zinc"))
    train += tuple(query(i) for i in range(3, 10))
    dev = (query(100, "Zinc"), query(101, "O\u0301RBIT", 100), query(102, "the where"))
    a, b = list(probe.split_indices(train, dev))
    assert a.held == (0, 1)
    assert a.training == tuple(range(3, 10))
    assert a.excluded_components == 2
    assert b.missing == (2,)
    assert b.training == tuple(range(10))


def test_frequent_train_terms_and_held_replies_cannot_define_topics():
    train = tuple(query(i, f"Map {i}") for i in range(10))
    left = (query(100, "Map orbit"),)
    right = (replace(left[0], replies=tuple(reversed(left[0].replies))),)
    a, b = (list(probe.split_indices(train, dev)) for dev in (left, right))
    assert a == b
    assert a[0].training == tuple(range(10))
    with pytest.raises(ValueError):
        list(probe.split_indices(train, (query(100, component=0),)))


def test_sentence_and_eight_word_boundaries_apply_before_masking():
    tail = " ".join("word" + str(i) for i in range(17))
    late = probe.parse("query", f"{'late ' * 10}end!” {tail}")
    early = probe.parse("query", f"Go! {'wait ' * 7}{tail}")
    assert len(late.opening) == 11
    assert len(early.opening) == 8
    assert late.body == early.body == tuple(tail.split()[:16])
    assert not probe.parse("query", "wait " * 50).body
    assert not probe.parse("query", OPENING + " " + "wait " * 15).body


def test_mask_removes_copies_label_families_and_overlapping_train_openers():
    text = OPENING + " right SADLY left orbit coast one two three four inland " + "sea " * 6
    view = probe.parse("ORBIT", text)
    body = probe.masked(view, {("one", "two", "three"), ("two", "three", "four")})
    assert len(body) == 16
    assert probe.ngrams(body) == {"right", "left", "coast", "inland", "sea", "inland sea", "sea sea"}
    assert "right left" not in probe.ngrams(body)


def test_vocabulary_counts_components_once_and_breaks_ties_lexically():
    rows = [{"a", "b", "c"}, {"a", "b", "c"}, {"a", "b", "c"}, {"a", "b"}]
    assert probe.vocabulary(rows, [1, 1, 2, 3]) == ("a", "b")
    terms = {f"word{i:04d}" for i in range(2100)}
    assert probe.vocabulary([terms] * 3, [1, 2, 3]) == tuple(sorted(terms))[:2048]


def test_shuffles_permute_each_quartet_and_are_reused_across_splits():
    y = probe.assignments(11).reshape(11, 4, 200, 4)
    np.testing.assert_array_equal(y[:, :, 0], np.tile(np.eye(4), (11, 1, 1)))
    assert np.all(y.sum(1) == 1) and np.all(y.sum(3) == 1)
    assert not np.array_equal(y[0, :, 1:], y[1, :, 1:])
    np.testing.assert_array_equal(y.reshape(11, 4, -1), probe.assignments(11))


@pytest.mark.parametrize("width", [3, 13])
def test_projected_ridge_matches_independent_primal_solutions(width):
    rng = np.random.default_rng(27)
    x, z = rng.normal(size=(8, width)), rng.normal(size=(5, width))
    labels = probe.assignments(2).reshape(8, 800)
    actual = probe.ridge(x, z, labels)
    assert actual.shape == (5, 800)
    for column in (0, 1, 4, 120, 799):
        expected = np.linalg.solve(x.T @ x + np.eye(width), x.T @ labels[:, column])
        np.testing.assert_allclose(actual[:, column], z @ expected, atol=1e-11)


def test_strict_credit_checks_both_rows_and_keeps_invalid_denominators():
    x = np.tile(np.eye(4), (2, 1, 1))
    x[0, 0, 1] = 1.0
    valid = np.ones((2, 4), bool)
    valid[1, 0] = False
    top, both = metrics.grade(x, valid)
    assert top.sum() == 6
    assert both.sum() == 8
    assert not both[0, 0] and not both[1, :3].any()
    row = metrics.summary(probe.Scores(x, valid))
    assert (row["pairs"], row["eligible_pairs"], row["both_count"]) == (12, 9, 8)
    assert (row["answers"], row["eligible_answers"], row["top1_count"]) == (8, 7, 6)
    assert row["both"] == 8 / 12 and row["top1"] == 6 / 8


def test_intervals_resample_components_with_query_multiplicity():
    yes = np.tile(np.eye(4), (21, 1, 1))
    no = np.zeros_like(yes)
    yes[-1], no[-1] = 0, np.eye(4)
    valid = np.ones((21, 4), bool)
    arms = probe.Scores(yes, valid), probe.Scores(no, valid)
    row = metrics.compare(*arms, np.asarray([7] * 20 + [51]))
    assert row["pairs"] == 126 and row["net_count"] == 114
    assert row["delta"] == pytest.approx(19 / 21)
    assert row["low"] == -1 and row["high"] == 1
    blank = probe.Scores(no, ~valid)
    row = metrics.compare(arms[0], blank, np.asarray([7] * 20 + [51]))
    assert row["common_pairs"] == 0 and row["common_delta"] is None


def test_empirical_null_and_gate_boundaries_are_not_rounded():
    null = metrics.permutation_summary(np.arange(199), 190, 438)
    assert null["p95_count"] == 189
    assert null["upper_tail_p"] == 10 / 200
    body = {"eligible_pairs": 351, "pairs": 438, "answers": 292, "top1_count": 117, "both_count": 190}
    paired = {name: {"low": 0.001, "net_count": 44} for name in ("length", "echo")}
    assert metrics.positive_gate(body, null, paired)["passed"]
    for update in ({"eligible_pairs": 350}, {"top1_count": 116}, {"both_count": 189}):
        assert not metrics.positive_gate(body | update, null, paired)["passed"]
    for name, update in product(paired, ({"low": 0}, {"net_count": 43})):
        changed = paired | {name: paired[name] | update}
        assert not metrics.positive_gate(body, null, changed)["passed"]


def test_reference_body_positive_and_shuffled_generation_distinct_from_shuffled_probe():
    train, dev = synthetic()
    refs = metrics.references(train, dev)
    assert refs["gate"]["passed"]
    assert refs["views"]["body"]["both_count"] == 18
    for name in ("opening", "query", "echo", "length", "emotion"):
        assert refs["views"][name]["both_count"] == 0
    aligned = tuple(q.replies for q in dev)
    constant = tuple((q.replies[0],) * 4 for q in dev)
    panels = dict.fromkeys(metrics.ARMS, constant)
    panels["context"] = aligned
    panels["shuffled"] = tuple(tuple(reversed(row)) for row in aligned)
    result = metrics.generations(train, dev, panels)
    assert result["paired"]["shuffled"]["net_count"] == 18
    for name in ("shared", "zero"):
        assert result["arms"][name]["views"]["body"]["both_count"] == 0
    assert result["arms"]["context"]["null"] == refs["null"]
    with pytest.raises(ValueError):
        metrics.generations(train, dev, panels | {"shared": aligned})


def test_opening_only_signal_and_insufficient_training_cannot_unlock_generations():
    def prefix_only(q):
        replies = tuple(f"{cue} " * 8 + "go! " + "common " * 16 for cue in CUES)
        return replace(q, replies=replies)

    train, dev = synthetic()
    ref = metrics.references(tuple(map(prefix_only, train)), tuple(map(prefix_only, dev)))
    assert ref["views"]["opening"]["both_count"] == 18
    assert ref["views"]["body"]["both_count"] == 0
    assert not ref["gate"]["passed"]
    short = replace(train[0], replies=(*train[0].replies[:3], "Too short."))
    ref = metrics.references((short, *train[1:]), dev)
    assert not ref["gate"]["passed"]
    assert ref["views"]["body"]["eligible_pairs"] == 0
    assert ref["support"]["insufficient_train_queries"] == 3


def test_held_vocabulary_never_becomes_a_body_feature():
    train, dev = synthetic()
    held = tuple(replace(q, replies=(OPENING + " " + "unseen " * 16,) * 4) for q in dev)
    row = metrics.references(train, held)
    assert row["views"]["body"]["eligible_answers"] == 0
    assert row["views"]["full"]["eligible_answers"] == 12
    assert not row["gate"]["passed"]


def grid():
    ids = np.full((1, 4, 192), -1, np.int64)
    ids[0, :, 0] = [10, 11, 12, 13]
    ids[0, :, 1] = 248046
    return ids


def test_terminal_eos_at_cap_valid_missing_eos_special_and_empty_invalid():
    ids = grid()
    ids[0, 0, :-1] = 5
    ids[0, 0, -1] = 248044
    ids[0, 1] = 5
    ids[0, 2, 0] = 248076
    ids[0, 3, :2] = [248046, -1]
    replies, stats = files.decode_grid(ids, lambda ids: "valid")
    assert replies == (("valid", "", "", ""),)
    assert stats["stopped"] == 3 and stats["capped"] == 1
    assert stats["special"] == 1 and stats["invalid"] == 3
    with pytest.raises(ValueError):
        files.decode_grid(ids, lambda ids: "valid", reference=True)
    ids[0, 3, 5] = 3
    with pytest.raises(ValueError):
        files.decode_grid(ids, lambda ids: "valid")


def test_restore_references_only_and_check_raw_prompt_and_answer_order():
    ids = grid()
    order = np.array([[2, 0, 3, 1]], np.int64)
    answers = tuple(source.Answer(name, k, CUES[k]) for k, name in enumerate(source.LABELS))
    raw = (source.Group("Prompt", answers),)
    prompts = np.array([[7, -1]], np.int64)
    decoder = {7: "User Prompt", **dict(enumerate(CUES, 10))}

    def decode(seq):
        return decoder[seq[0]]

    hidden = ids[:, order[0]]
    assert files.canonical(raw, prompts, hidden, decode, order) == raw
    assert files.decode_grid(hidden, decode)[0][0] == tuple(CUES[i] for i in order[0])
    with pytest.raises(ValueError):
        files.canonical(raw, prompts, hidden, decode, None)
    with pytest.raises(ValueError):
        files.canonical(raw, prompts, hidden, decode, np.array([[0, 0, 2, 3]]))
    decoder[7] = "A different question"
    with pytest.raises(ValueError):
        files.canonical(raw, prompts, hidden, decode, order)


def test_reference_refusal_and_stale_receipt_never_open_generation_stage():
    failed = {"gate": {"passed": False}}
    fresh = {"gate": {"passed": True}, "source": "v1"}
    opened = []
    for old in (failed, fresh | {"source": "v0"}, {"gate": {"passed": 1}}):
        with pytest.raises(ValueError):
            run.after_probe(old, lambda: fresh, lambda: opened.append(1))
    assert not opened
    run.after_probe(fresh, lambda: fresh, lambda: opened.append(1))
    assert opened == [1]


def test_numeric_binding_and_aggregate_receipts_are_write_once(tmp_path):
    archive = tmp_path / "sealed.npz"
    np.savez(archive, generated=grid())
    digest = files.digest(archive)
    np.testing.assert_array_equal(files.arrays(archive, digest, {"generated"})["generated"], grid())
    with pytest.raises(ValueError):
        files.arrays(archive, digest, {"other"})
    with pytest.raises(ValueError):
        files.arrays(archive, "0" * 64, {"generated"})
    receipt = tmp_path / "probe.json"
    run.publish(receipt, {"ok": True})
    with pytest.raises(FileExistsError):
        run.publish(receipt, {"ok": False})


def test_cli_replays_reference_receipt_before_any_sealed_generation_read(monkeypatch, tmp_path):
    train, _ = synthetic()
    dev = tuple(query(i, component=100 + i % 2) for i in range(100, 173))
    instance = files.Inputs(train, dev, {"source": "synthetic"}, {}, str)
    reads = []

    def get_inputs():
        reads.append("references")
        return instance

    def get_generations(inputs):
        assert inputs is instance
        reads.append("generations")
        fixed = tuple((q.replies[0],) * 4 for q in dev)
        arms = dict.fromkeys(metrics.ARMS, fixed)
        arms["context"] = tuple(q.replies for q in dev)
        return arms, {}, {"seal": "synthetic"}

    monkeypatch.setattr(files, "load_inputs", get_inputs)
    monkeypatch.setattr(files, "load_generations", get_generations)
    monkeypatch.setattr(run, "PROBE", tmp_path / "probe.json")
    monkeypatch.setattr(run, "SCORE", tmp_path / "score.json")
    monkeypatch.setattr(sys, "argv", ["recovery", "--probe"])
    run.main()
    assert reads == ["references"] and not run.SCORE.exists()
    assert json.loads(run.PROBE.read_bytes())["gate"]["passed"]
    monkeypatch.setattr(sys, "argv", ["recovery", "--score"])
    run.main()
    assert reads == ["references", "references", "generations"]
    result = json.loads(run.SCORE.read_bytes())
    assert result["reference_sha256"] == files.digest(run.PROBE)
    assert result["paired"]["shuffled"]["net_count"] == 438
    assert result["promote"] is False
    for path in (run.PROBE, run.SCORE):
        assert OPENING not in path.read_text() and dev[0].prompt not in path.read_text()
