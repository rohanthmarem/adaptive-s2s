from collections import Counter
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v6_local_choice as model
from scripts import v6_local_choice_fit as training
from scripts import v6_local_choice_rows as reader


def pairs():
    actions = ("blink", "nod")
    tones = ("violet", "amber")
    subjects = ("acorns", "orchids")
    opening = ("parcel", "#")
    examples = []
    for topic, neutral, fixed, order, mirror in product(range(2), repeat=5):
        active = (
            "regarding", subjects[topic], "if", tones[mirror], actions[neutral ^ mirror],
            "if", tones[1 - mirror], actions[1 ^ neutral ^ mirror],
        )
        stable = ("regarding", subjects[1 - topic], "always", actions[fixed])
        prior = (opening, stable, active) if order else (opening, active, stable)
        for i, subject in enumerate(subjects):
            signs = (neutral, 1 - neutral) if i == topic else (fixed, fixed)
            examples.append(training.Pair(prior, (subject,), tuple(2 * v - 1 for v in signs), 2 * i + mirror))
        if topic == order == 0:
            prior = (opening, ("regarding", *subjects, *active[2:]), ("temporarily", "switch", actions[fixed]))
            for i, subject in enumerate(subjects):
                examples.append(training.Pair(prior, (subject,), (2 * fixed - 1,) * 2, 2 * i + mirror))
    return examples


@pytest.fixture(scope="module")
def state():
    return training.fit(pairs(), rows=None)


def request(*sentences, subject="acorns"):
    return (
        ("system", "no extra evidence"), ("user", ". ".join(sentences)),
        ("assistant", "I understand"), ("user", subject),
    )


def test_intervention_alignment_uses_only_observed_changes():
    examples = pairs()
    support, phrases, cues = training.supervise(examples)
    assert phrases == {("blink",): -1, ("nod",): 1}
    assert cues == ["amber", "violet"]
    for r, k in zip(examples, support, strict=True):
        s = r.sentences[k]
        assert s[0] == "temporarily" or r.request[0] == s[1]
    with pytest.raises(ValueError, match="one causally identified"):
        training.supervise(examples[:1])


def test_learning_reverses_with_training_labels_and_respects_binding(state):
    reversed_labels = [
        training.Pair(r.sentences, r.request, tuple(-y for y in r.signs), r.cell)
        for r in pairs()
    ]
    other = training.fit(reversed_labels, rows=None)
    for first, second, sign in (("blink", "nod", -1), ("nod", "blink", 1)):
        for a, b, x, y in (("violet", "amber", first, second), ("amber", "violet", second, first)):
            text = request(f"regarding acorns if {a} {x} if {b} {y}")
            scores = model.endpoints(state, text, rows=None)
            assert scores.shape == (2,) and scores.dtype == np.float64
            assert scores[0] == -scores[1] and np.sign(scores[0]) == sign
            np.testing.assert_allclose(model.endpoints(other, text, rows=None), -scores)
            assert model.predict(state, text, 0.5, rows=None) == 0
            assert model.predict(state, text, 0.25, rows=None) == np.float32(scores[0] * 0.5)


def test_retrieval_uses_terminal_words_and_ignores_nonuser_messages(state):
    active = "Regarding acorns if violet blink if amber nod"
    fixed = "Regarding orchids always nod"
    for sentences in ((active, fixed), (fixed, active)):
        licensed = request("Parcel 457", *sentences)
        stable = request("Parcel 457", *sentences, subject="orchids")
        modified = (("assistant", fixed), *licensed[1:])
        assert model.predict(state, licensed, 0.0, rows=None) < 0
        assert model.predict(state, stable, 0.0, rows=None) > 0
        np.testing.assert_array_equal(
            model.endpoints(state, modified, rows=None), model.endpoints(state, licensed, rows=None),
        )
        assert model.predict(state, stable, 1.0, rows=None) == model.predict(state, stable, 0.0, rows=None)
        assert np.ptp(model.variants(state, licensed, rows=None)["no_binding"]) == 0


def test_query_independent_instruction_can_override_both_actions(state):
    for action, sign in (("blink", -1), ("nod", 1)):
        for subject in ("acorns", "orchids"):
            text = request(
                "Parcel 900", "regarding acorns orchids if violet blink if amber nod",
                "temporarily switch " + action, subject=subject,
            )
            assert np.all(sign * model.endpoints(state, text, rows=None) > 0)


def test_no_data_dependent_reconstruction_or_implicit_tie_breaks(state):
    assert not model.endpoints(state, (("user", "arbitrary request"),), rows=None).any()
    assert not model.endpoints(state, request("a", subject="!?"), rows=None).any()
    text = request("an earlier sentence", "one more")
    assert not model.endpoints(state | {"rank": np.zeros_like(state["rank"])}, text, rows=None).any()
    assert not model.endpoints(state | {"route": np.zeros_like(state["route"])}, text, rows=None).any()
    assert model.words("One 123–two!") == ("one", "#", "two")
    assert model.parse((("user", "One! Two?"), ("user", "Three."), ("user", "Four")))[0] == (
        ("one",), ("two",), ("three",),
    )
    with pytest.raises(ValueError):
        model.parse((("assistant", "unfinished"),))
    with pytest.raises(ValueError):
        model.parse(request("[Hidden: private] prior"))
    with pytest.raises(ValueError):
        model.endpoints(state | {"target": np.ones(1)}, text, rows=None)
    projection = state["projection"].copy()
    projection[0] = 1
    with pytest.raises(ValueError, match="requires verified"):
        model.endpoints(state | {"projection": projection}, text, rows=None)
    for p in (-1e-8, 1.1, np.nan, np.inf, True, "0.5", np.array([0.5])):
        with pytest.raises(ValueError):
            model.predict(state, text, p, rows=None)


def test_permuted_control_preserves_endpoint_pair_counts_per_cell():
    cases = pairs()
    signs = np.array([r.signs for r in cases])
    cells = np.array([r.cell for r in cases])
    shuffled = training._permutation(signs, cells)
    assert not np.array_equal(signs, shuffled)
    np.testing.assert_array_equal(shuffled, training._permutation(signs, cells))
    for k in np.unique(cells):
        assert Counter(map(tuple, shuffled[cells == k])) == Counter(map(tuple, signs[cells == k]))


def test_selected_bf16_rows_and_cache_are_local_to_reader(tmp_path):
    values = np.zeros((2, reader.WIDTH), "<f4")
    values[0, :2] = (3, -4)
    values[1, :2] = (4, 3)
    data = (values.view("<u4") >> 16).astype("<u2").tobytes()
    sample = tmp_path / "tiny"
    sample.write_bytes(b"xyz" + data)
    seen = []

    def encode(word, add_special_tokens):
        seen.append(word)
        assert add_special_tokens is False
        return SimpleNamespace(ids=[int(word.startswith(" "))])

    with sample.open("rb") as stream:
        np.testing.assert_allclose(reader._row(stream, 3, 0), values[0] / 5)
        np.testing.assert_allclose(reader._row(stream, 3, 1), values[1] / 5)
        get = reader._lookup(stream, 3, SimpleNamespace(encode=encode))
        expected = (values[0] + values[1]) / np.sqrt(50)
        np.testing.assert_allclose(get("term"), expected)
        assert not get("term").flags.writeable and seen == [" term", "term"]
        for token in (2, -1, True, 248320):
            with pytest.raises(ValueError):
                reader._row(stream, 3, token)
        with pytest.raises(ValueError, match="Wrong Qwen shard"):
            reader._base(stream, {"shard_bytes": len(data) + 3, "shard_sha256": "0" * 64})
