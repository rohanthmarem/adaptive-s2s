from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pytest

from scripts import v6_scope_choice as model
from scripts import v6_scope_choice_capture as capture
from scripts import v6_scope_choice_fit as fit
from scripts import v6_scope_choice_run as run
from scripts import v6_scope_choice_score as score


def test_00_preflight_binds_sources_protocol_and_inherited_assets_without_loading_a_model(monkeypatch):
    monkeypatch.setattr(run.nli, "Encoder", lambda: pytest.fail("model access"))
    binding = run.preflight()
    assert binding["plan"] == run.PROTOCOL and len(binding["source"]) == 64
    sha = run.sha
    monkeypatch.setattr(run, "sha", lambda p: "0" * 64 if p.name == "v6_semantic_act_encoder.py" else sha(p))
    with pytest.raises(ValueError, match="Changed P76 dependency"):
        run.preflight()


class FakeEncoder:
    def __init__(self):
        self.cache = {}
        self.calls = 0

    def clear(self):
        self.cache.clear()

    def stats(self):
        return {"batches": self.calls}

    def __call__(self, unit, bank):
        assert len(set(bank)) == 3
        key = unit, bank
        if key not in self.cache:
            self.calls += 1
            matrix = np.zeros((3, 3))
            if bank != model.SCOPE:
                query = bank[0].split('"')[1]
                matrix[0, 1] = float(query in unit.split())
            self.cache[key] = matrix
        return self.cache[key]


def vector(word):
    row = np.zeros(model.local.WIDTH)
    if word in {"offer", "permission"}:
        row[int(word == "permission")] = 1
    return row


def prompt(topic, history="Offer orchids. Permission radios."):
    return (("system", "Ignored"), ("user", history), ("assistant", "Offer"), ("user", topic))


@pytest.fixture
def readers():
    def state():
        item = {k: np.zeros(shape) for k, shape in model.base.LAYOUT.items()}
        item["idf"].fill(1)
        item["contrast"][0] = 1
        item["route"][0, 0] = -1
        item["shared"][0, 0] = 1
        return item

    primary = state()
    primary["projection"][:2, 0] = (2, -2)
    weights = np.zeros((model.WIDTH + 1, len(model.HEADS)))
    weights[model.PLAIN + 10, 0] = 1
    weights[-1, 0] = -0.1
    semantic = model.State(primary, state(), weights)
    gate = model.update.State(primary, np.zeros((model.update.WIDTH + 1, len(model.update.GATES))))
    rank = np.zeros(model.local.LAYOUT["rank"])
    rank[0] = 1
    return semantic, gate, rank


def forecast(readers, messages):
    state, gate, rank = readers
    return capture.forecast(state, messages, rows=vector, encoder=FakeEncoder(), p68=gate, rank=rank)


def test_augmentation_is_exclusive_across_both_topic_and_phrasing_with_counterfactuals():
    examples = fit.contrasts()
    assert len(examples) == 2944
    seen = np.zeros(len(examples), np.int64)
    for d, s, learn, check in fit.partitions(examples):
        assert check.sum() == 184
        assert learn.sum() == 9 * 184
        seen += check
        left = {e.request for e, ok in zip(examples, learn, strict=True) if ok}
        for e, ok in zip(examples, check, strict=True):
            if ok:
                assert (e.domain, e.style) == (d, s) and e.request not in left
    assert (seen == 1).all()
    for i in range(0, len(examples), 4):
        left, right, reverse_left, reverse_right = examples[i:i + 4]
        assert left.sentences == right.sentences == reverse_left.sentences[::-1] == reverse_right.sentences[::-1]
        for a, b in ((left, reverse_left), (right, reverse_right)):
            assert a.request == b.request
            if a.target >= 0:
                assert a.sentences[a.target] == b.sentences[b.target]
        if left.kind == "global":
            assert left.target == right.target >= 0
        elif left.kind in ("no_instruction", "only_unrelated"):
            assert left.target == right.target == -1
        else:
            assert left.target != right.target


def test_weighted_objective_preserves_total_source_mass_and_no_rule_rows():
    sizes = np.array([2, 3, 2])
    weights, labels = fit._objective(sizes, np.array([1, 2, -1]), np.array([False, True, True]))
    np.testing.assert_allclose(weights, [0.25, 0.25, 0.0625, 0.0625, 0.125, 0.125, 0.125])
    np.testing.assert_array_equal(labels, [-1, 1, -1, -1, 1, -1, -1])
    with pytest.raises(ValueError):
        fit._objective(sizes, np.array([1, 3, -1]), np.ones(3, bool))


def test_shuffled_support_preserves_source_candidate_count_and_null_mass():
    sizes = np.tile([2, 3], 24)
    sources = np.repeat([False, True], 24)
    labels = np.tile([-1, 2, 1, -1, 0, 1], 8)
    noisy = fit._shuffle(sizes, labels, sources)
    assert np.array_equal(noisy, fit._shuffle(sizes, labels, sources))
    assert not np.array_equal(noisy, labels)
    for n, source in product((2, 3), (False, True)):
        use = (sizes == n) & (sources == source)
        assert sorted(noisy[use]) == sorted(labels[use])


def test_tiny_folds_train_every_arm_and_keep_lexical_and_query_masks(readers, monkeypatch):
    primary, _, _ = readers
    examples = []
    for domain, style in [(-1, -1), *product(range(2), repeat=2)]:
        for topic in ("orchids", "radios"):
            sentences, request = model.local.parse(prompt(topic))
            examples.append(fit.Example(sentences, request, int(topic == "radios"), "choose", domain, style))
    monkeypatch.setattr(fit, "training", lambda: examples)
    monkeypatch.setattr(fit, "DOMAINS", fit.DOMAINS[:2])
    monkeypatch.setattr(fit, "PHRASINGS", fit.PHRASINGS[:2])
    arrays, report = fit.learn(primary.base, primary.lexical, rows=vector, encoder=FakeEncoder())
    assert arrays["out_of_fold"].shape == (8, len(model.HEADS))
    assert report["original_resubstitution"]["matched"]["n"] == 2
    assert report["out_of_fold"]["all"]["matched"]["both"] == 4
    assert report["out_of_fold"]["all"]["no_request"]["both"] == 0
    for name, mask in model.MASKS.items():
        assert not arrays["weights"][:-1, model.HEADS.index(name)][~mask].any()


def test_only_request_controls_switch_support_and_keep_p61_margins(readers):
    state, _, _ = readers
    encoder = FakeEncoder()
    for topic, k, sign in (("orchids", 0, 1), ("radios", 1, -1)):
        m = prompt(topic)
        decision = model.resolve(state, m, rows=vector, encoder=encoder)
        assert k == decision.index == decision.base_index
        assert np.array_equal(decision.logits, model.base.endpoints(state.base, m, rows=vector))
        assert np.all(np.sign(decision.logits) == sign)
        assert model.predict(state, m, 0.4, rows=vector, encoder=encoder) == np.float32(decision.logits[0])
        assert all("ignored" not in text for text, _ in encoder.cache)
    assert encoder.calls == 6
    profile = capture.profile(state, prompt("radios"), rows=vector, encoder=encoder)
    assert profile["batches"] == 4


def test_positive_ties_and_nonpositive_support_do_not_silently_keep_p61(readers):
    state, _, _ = readers
    for m in (prompt("unrelated"), prompt("orchids", "Offer orchids. Permission orchids.")):
        decision = model.resolve(state, m, rows=vector, encoder=FakeEncoder())
        assert decision.index is None and not decision.logits.any()
    state.weights[-1, 0] = -2
    decision = model.resolve(state, prompt("orchids"), rows=vector, encoder=FakeEncoder())
    assert decision.index is None and decision.base_index == 0
    assert not model.endpoints(state, (("user", "new"),), rows=vector, encoder=FakeEncoder()).any()


@pytest.mark.parametrize("invalid", (True, -0.01, 1.1, np.nan, np.inf))
def test_invalid_hearing_fails_before_semantics(readers, invalid):
    state, _, _ = readers
    with pytest.raises(ValueError, match="probability"):
        model.predict(state, prompt("radios"), invalid, rows=vector, encoder=None)


def test_invalid_semantics_tags_and_ablations_fail_closed(readers):
    state, _, _ = readers
    with pytest.raises(ValueError, match="untagged"):
        model.resolve(state, prompt("[topic:0]"), rows=vector, encoder=FakeEncoder())
    with pytest.raises(ValueError, match="NLI"):
        model.resolve(state, prompt("radios"), rows=vector, encoder=lambda *_: np.full((3, 3), np.nan))
    with pytest.raises(ValueError, match="Missing semantic"):
        model.resolve(state, prompt("radios"), rows=vector, encoder=None)
    state.weights[model.PLAIN, model.HEADS.index("no_nli")] = 1
    with pytest.raises(ValueError, match="ablation"):
        model.validate(state)


def test_capture_roundtrip_rejects_stale_indices_nonfinite_and_wrong_shared_head(readers):
    from scripts.v6_tone_memory_fit import fingerprint

    audit = forecast(readers, [prompt("orchids"), prompt("radios")])
    assert len(fingerprint(audit)) == 64
    assert capture._p68_trace(audit).tolist() == [[0, -1, 0, 1, 1], [1, -1, 1, 1, 1]]
    for field, index, value in (
        ("indices", (0, 0), 1), ("scores", (0, 0), np.nan), ("candidates", (1, 0), 999),
        ("offsets", (2,), 3),
    ):
        altered = {k: v.copy() for k, v in audit.items()}
        altered[field][index] = value
        with pytest.raises(ValueError):
            capture.validate(altered)
    with pytest.raises(ValueError):
        capture.gather(audit, np.array([0, 2], np.int64))


def test_paired_alignment_retains_masks_and_prompt_order(readers):
    from scripts.v6_update_choice_capture import SELECTORS

    audit = forecast(readers, [prompt("orchids"), prompt("radios")])
    available = np.ones((2, 1, 1, 2, 2), bool)
    available[0, 0, 0, 0, 1] = False
    align = {
        "available": available, "prompt": np.array([[[1, 0]]], np.int64),
        "posterior": np.full(available.shape, 0.25, np.float32),
    }
    table = capture.paired_table(audit, align)
    actual = table["matched"]["margins"][0]
    assert not actual[~available].any()
    assert (actual[1, 0, 0, 0] < 0).all() and (actual[1, 0, 0, 1] > 0).all()
    prior = {k: audit[k] for k in ("offsets", "candidates")} | align
    prior["indices"] = np.zeros((2, len(SELECTORS)), np.int64)
    original = {}
    for key, name in capture.ORIGINAL.items():
        prior["indices"][:, SELECTORS.index(name)] = audit["indices"][:, model.SELECTORS.index(key)]
        original[name] = table[key]
    assert capture.paired_alignment(audit, prior, original)["available"] is available
    prior["indices"][0, SELECTORS.index("matched")] = 1
    with pytest.raises(ValueError, match="replay"):
        capture.paired_alignment(audit, prior, original)


def test_transfer_uses_exact_topic_and_take_axes_once_after_scoring(readers):
    audit = forecast(readers, [prompt("orchids"), prompt("radios")])
    audit["candidates"][:, 1] *= -1
    probs = np.array([[[[0, 1], [1, 0]], [[0.25, 0.75], [0.5, 0.5]]]], np.float32)
    alignment = {"topic": np.array([1, 0]), "matched": probs}
    margins = capture.transfer_table(audit, alignment)["matched"]["matched"]
    assert margins.shape == (1, 2, 2, 2) and margins.dtype == np.float32
    assert np.sign(margins).tolist() == [[[[-1, 1], [-1, 1]], [[0, 0], [-1, 1]]]]
    swapped = capture.transfer_table(audit, alignment | {"matched": probs[..., ::-1]})
    np.testing.assert_array_equal(swapped["matched"]["matched"], margins[..., ::-1])
    with pytest.raises(ValueError):
        capture.transfer_table(audit, alignment | {"topic": np.array([2, 0])})


def test_private_numeric_receipt_round_trip_preserves_pin_and_rejects_changes(tmp_path, readers, monkeypatch):
    import json

    audit = forecast(readers, [prompt("orchids"), prompt("radios")])
    archive = tmp_path.resolve() / "capture.npz"
    path = tmp_path.resolve() / "seal.json"
    cost = {"seconds": 1.0, "peak_rss_bytes": 100, "encoder": {"pairs": 3, "batches": 1}}
    binding = {"source": "synthetic"}
    result = run._write(archive, path, audit, binding | {"cost": cost})
    monkeypatch.setattr(run, "committed", lambda p: json.loads(p.read_bytes()))
    arrays, checked = run._read(archive, path, capture.SCHEMA, binding)
    assert result == checked
    for k, value in arrays.items():
        np.testing.assert_array_equal(audit[k], value)
    with pytest.raises(ValueError, match="lineage"):
        run._read(archive, path, capture.SCHEMA, {"source": "other"})
    with archive.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="changed"):
        run._read(archive, path, capture.SCHEMA, binding)


@dataclass(frozen=True)
class Identifier:
    a: int
    b: int
    topic: int
    mode: str = "synthetic"
    role: str = "practice"

    @property
    def targets(self):
        value = (self.a, self.b)[self.topic]
        return value, value


def test_postseal_adapter_identifies_flip_support_on_shuffled_positions(readers):
    items = ("Permission", "Offer")
    keys, prompts = [], []
    for a, b, topic in product((-1, 1), (-1, 1), (0, 1)):
        keys.append(Identifier(a, b, topic))
        history = f"{items[int(a > 0)]} orchids. {items[int(b > 0)]} radios."
        prompts.append(prompt(("orchids", "radios")[topic], history))
    order = [3, 0, 6, 5, 1, 7, 2, 4]
    messages = [prompts[i] for i in order]
    labels = [keys[i] for i in order]
    audit = forecast(readers, messages)
    alignment = {"topic": np.array([k.topic for k in labels])}
    gold, signs, roles, pairs = score._transfer_labels(audit, alignment, messages, labels)
    assert np.array_equal(gold, alignment["topic"])
    detail = score.support_report(audit, gold, signs, roles, pairs)
    assert detail["histories"]["different"]["selectors"]["matched"]["both_supports"] == 4
    assert detail["strata"]["scored"]["both_on_identified_support"] == 8
    with pytest.raises(ValueError, match="order"):
        score._transfer_labels(audit, alignment, messages[::-1], labels)
    with pytest.raises(ValueError, match="order"):
        score._transfer_labels(audit, {"topic": 1 - alignment["topic"]}, messages, labels)


def test_support_success_does_not_mask_a_frozen_action_failure(readers):
    audit = forecast(readers, [prompt("orchids"), prompt("radios")])
    gold = np.array([0, 1], np.int64)
    targets = np.array([[1, 1], [-1, 1]])
    pairs = np.array([[0, 1]])
    roles = np.array(["test", "test"])
    report = score.support_report(audit, gold, targets, roles, pairs)["strata"]["scored"]
    assert report["selectors"]["matched"]["correct_support"] == 2
    assert report["selectors"]["matched"]["both_given_support"] == 0.5
    assert report["any_candidate_both"] == report["both_on_identified_support"] == 1
    unknown = np.array([-1, 1], np.int64)
    partial = score.support_report(audit, unknown, targets, roles, pairs)["strata"]["scored"]
    assert partial["unidentified"] == 1
    assert np.array_equal(score._oracle(audit, unknown)[0], capture.edges(audit)["matched"][0])


def test_failed_seal_blocks_all_answer_joins(monkeypatch):
    def fail():
        raise ValueError("unverified")

    monkeypatch.setattr(run, "verified", fail)
    monkeypatch.setattr(score, "_transfer", lambda *_: pytest.fail("unsealed label access"))
    with pytest.raises(ValueError, match="unverified"):
        score.transfer_postseal()
    with pytest.raises(ValueError, match="unverified"):
        score.grade(save=False)


def test_directional_claims_require_both_controls_and_historical_retention():
    names = ("strict4", "joint8", "fixed", "exception", "override16")
    panels = {
        p: {"matched_minus": {"P68": {k + end: [0, 1] for k in names for end in ("", "_ties_fail")}}}
        for p in run.PAIRED
    }
    panels["P59"] = {"matched_minus": {
        reader: {k: {"interval": [0.1, 0.5]} for k in ("joint8", "exception_joint8", "override", "fixed", "licensed")}
        for reader in ("P68", "P61", "P58", "no_nli", "lexical")
    }}
    assert all(score.checks(panels).values())
    panels["P59"]["matched_minus"]["no_nli"]["exception_joint8"]["interval"][0] = 0
    panels["novel"]["matched_minus"]["P68"]["fixed_ties_fail"][0] = -0.01
    observed = score.checks(panels)
    assert not observed["semantic_increment"] and not observed["paired_retention"]
