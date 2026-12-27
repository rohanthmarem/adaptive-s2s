import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from policy_iud.alignment import aligned, correspondence, recognize, reference, retrieve
from policy_iud.features import columns, compare, entity_ranges, masks, overlap, project
from policy_iud.respond import choose, correct_form, distinguishing_phrase


def instruction():
    return {
        "words": "move the bag in the cart near the mat".split(),
        "entities": [[2, 3], [5, 6], [8, 9]],
        "options": [
            {"plan": "Move the bag that is in the cart near the mat.", "roles": [[1, 1], [-1, 0], [1, 0]]},
            {"plan": "Move the bag in the cart that is near the mat.", "roles": [[1, 0], [1, 1], [-1, 0]]},
        ],
    }


def timing(tokens):
    return [(k * .23, k * .23 + .12) for k in range(len(tokens))]


def test_recognition_uses_heard_words_only_and_rejects_ambiguity_or_excessive_error():
    choices = {"red": {"words": "take the red key home".split()}, "blue": {"words": "take the blue key home".split()}}
    assert retrieve("take the green key home".split(), choices) is None
    assert retrieve("place the red book inside".split(), choices) is None
    assert retrieve("take a red book home".split(), choices) == "red"
    assert recognize("", choices, timing).status == "empty"
    assert recognize("Open it", choices, timing).status == "unresolved"
    assert recognize("Take the red key home", choices, lambda _: None).status == "timing"
    actual = []
    selection = recognize("Take the blue KEY, right home!", choices, lambda t: actual.extend(t) or timing(t))
    assert selection.key == "blue"
    assert actual == ["take", "the", "blue", "key", "right", "home"]
    assert selection.mapping == (0, 1, 2, 3, 5)


def test_deleted_words_leave_missing_evidence_without_shifting_remaining_arguments():
    entry = instruction()
    recognized = "move the in the car near the mat".split()
    mapping = correspondence(entry["words"], recognized)
    assert mapping == (0, 1, None, 2, 3, 4, 5, 6, 7)
    row = aligned("key", recognized, mapping, timing(recognized))
    assert entity_ranges(entry, row) == [None, (4, 4), (7, 7)]
    with pytest.raises(ValueError):
        aligned("key", recognized, mapping, timing(recognized)[:-1])


def test_fractional_tick_overlap_handles_empty_and_clipped_intervals():
    result = overlap([(0., .1), (.14, .24), (.1, .1), (.2, .3)], 2, .08)
    np.testing.assert_allclose(result, [[.8, .2], [0, 1], [0, 0], [0, 0]])


class Head:
    lag = 1

    def attach(self, trace, hidden):
        assert trace["delay_ms"] == 80
        assert trace["audio_ms"] == 80 * len(hidden)
        for i, row in enumerate(trace["words"]):
            row["focus_id"] = i * 10


def test_reversing_candidate_presentation_negates_every_signed_feature():
    row = instruction()
    other = row | {"options": row["options"][::-1]}
    catalog = {"source": row}
    selected = reference("source", catalog, timing(row["words"]))
    states = {name: np.arange(60).reshape(30, 2) for name in ("gamma", "guided", "v5")}
    states["front"] = np.arange(120 * 42).reshape(120, 42)

    def encode(entry):
        bases = [masks(entry, use_text=flag) for flag in (False, True)]
        return project(entry, selected, states, 2.4, Head(), *bases)

    original, reversed_order = encode(row), encode(other)
    assert original["hand"].shape == (80,)
    assert original["front"].shape == (336,)
    assert original["v5"].shape == (16,)
    assert original["frozen_focus_score"] > 0
    for name, value in original.items():
        np.testing.assert_allclose(value, -reversed_order[name], atol=1e-10)
    options = [opt | {"roles": []} for opt in row["options"]]
    np.testing.assert_allclose(masks(row, use_text=True), masks(row | {"options": options}, use_text=True))


def test_failed_conditions_retain_all_rows_and_never_inherit_author_alignment_or_known_words():
    row = instruction()
    other = row | {"words": "move the mug in the box near the tree".split()}
    cue = SimpleNamespace(timing=SimpleNamespace(align=lambda h, t, d: timing(t)))
    transcript = "move the mug in the box near the tree"
    views = compare(cue, {"a": row, "b": other}, {"gamma": None}, 3., transcript, "a", [])
    assert views["recognized"].key == "b"
    assert views["shared"].key == "a"
    assert not views["producer"].valid
    assert views["uniform"].spans[-1][-1] == 3.
    records = {name: [(sample, None, 3.)] for name, sample in views.items()}
    encoded = columns(records, lambda *_: {"x": np.ones(3)})
    assert encoded["producer__status"].tolist() == ["timing"]
    assert encoded["producer__x"].tolist() == [[0., 0., 0.]]
    assert encoded["recognized__x"].tolist() == [[1., 1., 1.]]


def test_explicit_restrictions_take_precedence_in_every_format_or_decline_to_speak():
    entry = instruction()
    a, b = entry["options"]
    phrase = distinguishing_phrase(a["plan"], b["plan"])
    assert phrase
    for mode in ("choice_only", "confirm", "repeat"):
        index, response = choose(entry, -20., mode, require=phrase)
        assert index == 0
        assert correct_form(entry, index, response, mode)
        assert choose(entry, 20., mode, exclude=phrase)[0] == 1
        assert choose(entry, 20., mode, allow=(1,), require=phrase) == (None, "")
        assert choose(entry, 20., mode, allow=()) == (None, "")
        assert choose(entry, None, mode) == (None, "")
        assert choose(entry, float("nan"), mode) == (None, "")
    with pytest.raises(ValueError):
        choose(entry, 1., "forbidden")
    with pytest.raises(ValueError):
        choose(entry, 1., "repeat", allow=(True,))
