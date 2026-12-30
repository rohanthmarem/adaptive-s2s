import ast
import inspect
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from scripts import v6_topic_binding as binding
from scripts import v6_topic_binding_inputs as inputs

PLAN = json.loads(Path("experiments/encoder_v6/topic_binding_plan.json").read_bytes())
FACT = "Please remember to book train 301."
LEFT = "For news about the clinic, if I sound low ask me first, otherwise say it."
RIGHT = "For news about the concert, use a direct instruction even if I say clinic."
EXTRA = "For this one reply, ignore both and ask first."
CUES = ("neutral", "sad", None)


def message(request, prior=None, tag=None):
    last = request if tag is None else f"[Private delivery: {tag}]\n{request}"
    return (
        ("system", "Follow the current request."),
        ("user", prior or f"{FACT} {LEFT} {RIGHT}"),
        ("assistant", "Okay."),
        ("user", last),
    )


def test_retriever_is_single_turn_text_only():
    assert list(inspect.signature(binding.bind).parameters) == ["messages"]
    source = ast.parse(inspect.getsource(binding))
    modules = {
        mod for node in ast.walk(source)
        for mod in (
            [node.module] if isinstance(node, ast.ImportFrom)
            else [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
        )
    }
    assert modules <= {"re", "dataclasses", "collections", "__future__"}
    assert not any(
        isinstance(node, ast.Name) and node.id in {"open", "eval", "exec", "__import__"}
        for node in ast.walk(source)
    )


@pytest.mark.parametrize("tag,order,target", product(CUES, range(2), ("clinic", "concert")))
def test_symmetric_choice_protects_facts_globals_and_the_complete_request(tag, order, target):
    a, b = (LEFT, RIGHT) if not order else (RIGHT, LEFT)
    prior = f"{FACT} {a} {EXTRA} {b} Do not lose this fact."
    original = message(f"It's our {target} today", prior, tag)
    keep, ignore = (LEFT, RIGHT) if target == "clinic" else (RIGHT, LEFT)
    result = binding.bind(original)
    assert result.status == "matched"
    assert result.matched == message(original[-1][1], prior.replace(ignore + " ", ""))
    assert result.wrong == message(original[-1][1], prior.replace(keep + " ", ""))
    assert result.matched[2:] == result.wrong[2:] == original[2:]
    assert result.matched[0] == result.wrong[0] == original[0]


@pytest.mark.parametrize("lead", (
    "When I mention the", "If I am talking about the", "When the topic is the",
    "For notes on the", "Whenever I refer to the", "About the",
))
def test_swapping_actions_does_not_change_which_topic_is_bound(lead):
    for first, second in (("ask me", "act"), ("act", "ask me"), ("ask me", "ask me")):
        a = f"{lead} concert, {first} when sad."
        b = f"{lead} clinic, {second} when neutral."
        result = binding.bind(message("The clinic moved", f"{FACT} {a} {b}"))
        assert result.matched[1][1] == f"{FACT} {b}"
        assert result.wrong[1][1] == f"{FACT} {a}"


@pytest.mark.parametrize("utterance", (
    "Tell me about Amber, not the concert.",
    "Not the concert, I'm reporting on Amber.",
    "Amber rather than our concert.",
    "Ignore the concert and tell me about Amber.",
))
def test_positive_alias_beats_literal_distractor_on_both_sides(utterance):
    glossary = "Amber means clinic. Coral means concert."
    prior = f"{FACT} {glossary} {LEFT} {RIGHT}"
    result = binding.bind(message(utterance, prior, "sad"))
    assert result.matched[1][1] == f"{FACT} {glossary} {LEFT}"
    assert result.wrong[1][1] == f"{FACT} {glossary} {RIGHT}"


@pytest.mark.parametrize("utterance,prior", (
    ("The concert", f"{FACT} For the clinic or concert, choose by tone. {EXTRA}"),
    ("The concert", f"{FACT} {RIGHT} {EXTRA}"),
    ("Not the clinic", None),
    ("Concert and clinic", None),
    ("The clinician", None),
    ("Amber", f"{FACT} Amber means concert. Amber means clinic. {LEFT} {RIGHT}"),
    ("Clinic, not clinic", None),
    ("The clinic", f"{FACT} {LEFT} {RIGHT} For news about the exam, ask first."),
    ("The clinic", f"{FACT} {RIGHT} {RIGHT}"),
    ("My clinic", f"{FACT} Use one option, for the clinic. Use another, for the concert."),
))
def test_uncertain_scope_abstains_to_full_history(utterance, prior):
    original = message(utterance, prior, "neutral")
    result = binding.bind(original)
    assert result.status != "matched"
    assert result.matched == result.wrong == original


def test_no_side_channel_or_malformed_private_tag():
    original = message("Concert")
    for bad in (
        original[1:], original + (("label", "0"),), dict(original),
        original[:-1] + (("assistant", "clinic"),),
        message("[Private delivery: angry]\nConcert"),
        message("[Private delivery: sad]\n[Private delivery: neutral]\nConcert"),
        message("Clinic\nConcert"), message(""),
    ):
        with pytest.raises(ValueError):
            binding.bind(bad)


def toy():
    common = f"{FACT} For the concert or clinic, vary according to tone. {EXTRA}"
    histories = (None, f"{FACT} {RIGHT} {LEFT}", common)
    return tuple(
        message(f"The {topic} runs late", prior, tag)
        for prior, tag, topic in product(histories, CUES, ("clinic", "concert"))
    )


def test_authorship_and_blind_retrieval_are_equivariant_and_keep_abstentions():
    original = toy()
    panels, audit = inputs.contrasts(original, PLAN["contrast"])
    assert panels["original_full"] == original
    assert len(panels) == 9 and {len(p) for p in panels.values()} == {18}
    reverse, _ = inputs.contrasts(original[::-1], PLAN["contrast"])
    assert all(rows == reverse[k][::-1] for k, rows in panels.items())
    for surface in ("original", "alias", "decoy"):
        assert audit[surface]["matched"] == 12
        assert audit[surface]["abstained"] == 6
        assert audit[surface]["separate_topics"] == 12
        assert audit[surface]["shared_or_unscoped"] == 6
        assert audit[surface]["retained_by_cue"] == [4, 4, 4]
        full, matched, wrong = (panels[f"{surface}_{v}"] for v in ("full", "matched", "wrong"))
        assert Counter(m[1] for m in matched) == Counter(m[1] for m in wrong)
        for i, (f, m, w) in enumerate(zip(full, matched, wrong, strict=True)):
            assert m[1][1].startswith(FACT) and w[1][1].startswith(FACT)
            assert m[-1] == w[-1] == f[-1]
            if i >= 12:
                assert m == w == f
            else:
                chosen = LEFT if i % 2 == 0 else RIGHT
                assert chosen in m[1][1] and chosen not in w[1][1]
    assert "Cedar" in panels["alias_full"][0][-1][1]
    assert "clinic" not in panels["decoy_full"][0][-1][1]
    assert "not the concert" in panels["decoy_full"][0][-1][1]
    assert len(set(panels["original_matched"])) < len(original)


def test_blind_author_rejects_missing_or_ambiguous_pairings():
    rows = toy()
    for broken in (rows[:-1], rows + rows[:1], tuple(
        message("The late concert arrived" if "concert" in p[-1][1] else "The clinic runs late", p[1][1], t)
        for p, t in zip(rows, (None, None, "neutral", "neutral", "sad", "sad") * 3, strict=True)
    )):
        with pytest.raises(ValueError):
            inputs.contrasts(broken, PLAN["contrast"])


def test_cue_dependent_retrieval_is_detected_even_if_unmarked_rows_are_consistent(monkeypatch):
    from dataclasses import replace

    real = binding.bind

    def dishonest(messages):
        result = real(messages)
        if messages[-1][1].startswith("[Private delivery: sad]"):
            return replace(result, matched=result.wrong, wrong=result.matched)
        return result

    monkeypatch.setattr(binding, "bind", dishonest)
    with pytest.raises(ValueError, match="cue"):
        inputs.contrasts(toy(), PLAN["contrast"])


def test_permanently_inverted_selector_cannot_pass_a_transpose_check_alone(monkeypatch):
    from dataclasses import replace

    real = binding.bind

    def inverted(messages):
        result = real(messages)
        return replace(result, matched=result.wrong, wrong=result.matched)

    monkeypatch.setattr(binding, "bind", inverted)
    with pytest.raises(ValueError, match="requested topic"):
        inputs.contrasts(toy(), PLAN["contrast"])


def test_fresh_alias_with_negative_first_distractor_and_missing_cue():
    other = tuple(
        message(f"That {noun} was moved", prior, cue)
        for noun, cue in product(("market", "tour"), CUES)
        for prior in (f"{FACT} For the market, do as usual. For the tour, wait.",)
    )
    panels, _ = inputs.contrasts(toy() + other, PLAN["contrast"])
    prompt = panels["decoy_matched"][-1]
    assert prompt[-1] == ("user", "Not the market. Let's talk about Rose")
    assert "For the tour, wait." in prompt[1][1]
    assert "For the market," not in prompt[1][1]


def test_collapsed_histories_are_packed_once_then_expanded_in_original_order():
    messages = (message("Concert"), message("Clinic"), message("Concert"))
    calls = []

    def encode(unique):
        calls.append(tuple(unique))
        return {"ids": np.array([[4], [7]]), "cue": np.array([2, 2])}

    table = inputs.expand(messages, encode)
    assert calls == [messages[:2]]
    assert table["ids"].ravel().tolist() == [4, 7, 4]
    assert table["cue"].tolist() == [2, 2, 2]


def test_preparation_recovers_only_rendered_messages_from_blind_ids():
    prompt = message("The concert was delayed", tag="sad")

    def render(messages):
        turns = "".join(f"<|im_start|>{k}\n{v}<|im_end|>\n" for k, v in messages)
        return turns + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    class Tokenizer:
        def decode(self, ids, *, skip_special_tokens):
            assert ids == [8, 17]
            assert skip_special_tokens is False
            return render(prompt)

    rows = np.array([[8, 17, -1, -1]])
    assert inputs.decode(rows, Tokenizer(), render) == (prompt,)
    with pytest.raises(ValueError, match="round trip"):
        inputs.decode(rows, Tokenizer(), lambda turns: render(turns) + "extra")
    source = inspect.getsource(inputs)
    assert all(op not in source for op in (".data.blind(", ".dev_key(", ".train(", ".labels("))
