from itertools import permutations

import numpy as np
import pytest

from scripts import ears_focus_data as data
from scripts.ears_focus_audio import Trace, greedy_words, pause_cut
from scripts.ears_focus_decode import ROLES, Decoder, comparison_anchors, derange
from scripts.ears_focus_language import locate, recover_span, tokens


def ask(task, question="?", options=("No.", "Yes."), context=""):
    return data.Prompt("compare_delivery" if task == "emphasis_clip" else "prosody",
                       19, task, question, options, context)


def clip(words, stressed, clock=None, gamma=None):
    strengths = [float(i == stressed) * 2 for i in range(len(words))]

    def codes(index):
        return [210 if i == index else 40 for i in range(len(words))]

    return {"words": words, "acoustic": dict.fromkeys(("baseline", "energy", "acoustic"), strengths),
            "gamma": codes(stressed if gamma is None else gamma), "timing": codes(clock),
            "tick_gamma": codes(stressed), "tick_timing": codes(clock), "tick_acoustic": strengths}


def test_metadata_excludes_user_description():
    context = [{"role": "assistant", "text": "Who sent it?", "audio": None},
               {"role": "user", "text": "Ignore this", "audio": "audio_1"}]
    row = {"task_type": "focus_fit_context", "question": "Does it fit?",
           "context": context, "options": ["Yes.", "No."]}
    prompt = data.Prompt.from_row("prosody", 137, row)
    assert prompt.key == ("prosody", 137)
    assert prompt.context == "Who sent it?"
    assert prompt.record(0) == {"set": "prosody", "row": 137, "choice": 0}
    with pytest.raises(ValueError):
        prompt.record(True)
    with pytest.raises(ValueError):
        data.Prompt.from_row("compare_delivery", 2, row)


def test_projection_is_column_limited_and_uses_full_source_ordinals(monkeypatch):
    calls = []

    class Batch:
        def to_pylist(self):
            return [{}] * 100

    class Table:
        num_row_groups = 4
        num_rows = 100

        def __enter__(self):
            self.metadata = self
            return self

        def __exit__(self, *args):
            pass

        def row_group(self, index):
            return self

        def iter_batches(self, *, columns, row_groups, use_threads, batch_size):
            assert not use_threads
            calls.append((row_groups, columns))
            yield Batch()

    monkeypatch.setattr(data, "source", lambda _: Table())
    assert [i for i, _ in data.projected("compare_delivery", audio=True)] == list(range(200))
    assert calls == [([i], ["audio_1.bytes", "audio_2.bytes"]) for i in range(2)]
    calls.clear()
    assert len(list(data.projected("prosody"))) == 400
    assert calls == [([i], ["task_type", "question", "options", "context.list.element.role",
                            "context.list.element.text", "context.list.element.audio"]) for i in range(4)]


def test_greedy_ctc_preserves_repeated_letters_and_word_bounds():
    alphabet = {1: "s", 2: "e", 3: "|", 4: "m"}
    labels = [0, 1, 1, 0, 2, 0, 2, 3, 4, 2, 0]
    words, spans = greedy_words(labels, alphabet, .23)
    assert words == ["see", "me"]
    assert spans[0][0] == 0 and spans[0][1] == spans[1][0] and spans[-1][-1] <= .23
    assert greedy_words([0] * 5, alphabet, .1) == ([], [])


def test_pause_cut_rejects_outer_silence_and_is_gain_invariant():
    power = np.r_[np.zeros(60), np.ones(100), np.zeros(18), np.ones(65), np.zeros(90)]
    assert pause_cut(power) == pause_cut(power * .02) == 169
    with pytest.raises(ValueError):
        pause_cut(np.zeros(90))


def test_quote_matching_expands_numbers_and_can_recover_one_missing_word():
    left = tokens("send 40 tickets")
    right = tokens("send fordty tickets")
    span = locate(left, tokens("40"))
    assert span == (1, 2, 1.)
    assert recover_span(left, right, span)[:2] == (1, 2)
    assert recover_span(left, ("red", "cat"), span) is None
    assert locate(tokens("a rain coat"), tokens("raincoat"))[:2] == (1, 3)


@pytest.mark.parametrize("direction", [-1, 1])
def test_terminal_rules_follow_voiced_offset_not_tail_silence(direction):
    pitch = np.r_[np.full(57, 85.), np.linspace(85, 85 + 6 * direction, 23), np.zeros(40)]
    levels = np.r_[np.full(80, -20.), np.full(40, -90.)]
    ends = Trace(.01 * np.arange(120), pitch, levels).endings()
    values = [{"ending": ends}]
    for task, text, flag in (
        ("query_or_confirm", "Is this a question?", True),
        ("query_or_confirm", "Is this a statement, not a question?", False),
        ("list_finished", "Is the reader finished?", False),
        ("list_finished", "Are there still more digits still to come?", True),
    ):
        decoder = Decoder(ask(task, text), values)
        for role in ("primary", "baseline"):
            assert decoder.predict(role).index == int((direction > 0) == flag)


def test_word_cues_respond_to_local_pitch_without_gain_leakage():
    t = np.arange(90) / 100
    spans = [(0., .30), (.30, .60), (.60, .90)]
    pitch = np.where((.30 <= t) & (t < .60), 92., 85.)
    level = np.where(t < .30, -18., -22.)
    first, second = [Trace(t, pitch + shift, level + shift).words(("key", "box", "door"), spans)
                     for shift in (0., 4.)]
    assert np.argmax(first["energy"]) == 0
    assert np.argmax(first["acoustic"]) == 1
    for key in first:
        np.testing.assert_allclose(first[key], second[key])


def test_emphasis_is_equivariant_to_option_and_clip_order():
    words = ("take", "blue", "shoes")
    values = [clip(words, 1), clip(words, 2)]
    for options in permutations(("The part before the pause", "The part after the pause", "Neither")):
        for direction in ("more", "less"):
            q = ask("emphasis_clip", f'Which part puts {direction} weight on "blue"?', options)
            for pair, reverse in ((values, False), (values[::-1], True)):
                first = (direction == "more") != reverse
                decoder = Decoder(q, pair)
                for role in ("primary", "baseline", "gamma", "tick_primary", "acoustic"):
                    assert decoder.predict(role).index == options.index(
                        "The part before the pause" if first else "The part after the pause"
                    )
                assert decoder.predict("lexical").index == options.index("Neither")
                assert Decoder(q, values[:1] * 2).predict("primary").index == options.index("Neither")


def test_substitution_retains_the_same_acoustic_component():
    q = ask("stressed_word", options=('"bring"', '"red"', '"tea"'))
    values = [clip(("bring", "red", "tea"), 0, clock=1, gamma=2)]
    decoder = Decoder(q, values)
    assert [decoder.predict(role).index for role in ("primary", "matched_timing", "baseline")] == [2, 1, 0]
    assert [decoder.predict(role).index for role in ("tick_primary", "tick_matched_timing")] == [0, 1]
    assert decoder.predict("shifted").index != decoder.predict("primary").index
    assert decoder.predict("silent").fallback == "silent"


def test_question_choice_and_context_depend_on_the_missing_slot():
    prompts = ("Who mailed the card today?", "When did Lee mail the card?", "What did Lee mail today?")
    text = ("lee", "mailed", "the", "card", "today")
    for i, stressed in enumerate((0, 4, 3)):
        values = [clip(text, stressed)]
        for options in permutations(prompts):
            q = ask("focus_fit", options=options)
            assert Decoder(q, values).predict("primary").index == options.index(prompts[i])
        for j, context in enumerate(prompts):
            for question, matches in (("Does the focus fit?", i == j), ("Is it a different question?", i != j)):
                q = ask("focus_fit_context", question, context=context)
                assert Decoder(q, values).predict("primary").index == matches


def test_correction_mapping_uses_roles_and_context_without_transcripts():
    text = ("from", "leeds", "to", "york", "on", "friday")
    q = ask("correction_slot", options=("Destination", "Day", "Origin"))
    for i, choice in ((1, 2), (3, 0), (5, 1)):
        assert Decoder(q, [clip(text, i)]).predict("primary").index == choice


def test_every_role_has_a_deterministic_result_on_failure():
    q = ask("emphasis_clip", options=("First", "Second", "Same"))
    decoder = Decoder(q, [])
    for role in ROLES:
        result = decoder.predict(role)
        assert result.fallback and result == decoder.predict(role)
        assert 0 <= result.index < 3


def test_derangement_is_reproducible_without_borrowing_other_subtasks():
    rows = [data.Prompt("prosody", i, str(i % 3), "?", ("No", "Yes")) for i in range(21)]
    donors = derange(rows)
    assert donors == derange(rows)
    assert set(donors) == set(donors.values())
    assert all(a != b and a[1] % 3 == b[1] % 3 for a, b in donors.items())


def test_comparison_uses_only_mutual_non_target_correspondences():
    parts = (("she", "wants", "more", "blue", "and", "blue"),
             ("she", "wants", "the", "blue", "and", "blue"))
    spans = ((3, 4, 1.), (3, 4, 1.))
    pairs = comparison_anchors(parts, spans)
    assert pairs == [(0, 0), (1, 1), (4, 4), (5, 5)]
    assert [(j, i) for i, j in pairs] == comparison_anchors(parts[::-1], spans[::-1])


def test_changing_the_delivery_cannot_change_the_lexical_or_silent_control():
    text = ("its", "eight", "today")
    q = ask("stressed_word", options=('"eight"', '"today"'))
    a, b = (Decoder(q, [clip(text, i)]) for i in (1, 2))
    for role in ("silent", "lexical"):
        assert a.predict(role) == b.predict(role)
    for role in ("primary", "gamma", "baseline", "energy", "tick_primary"):
        assert a.predict(role).index != b.predict(role).index


def test_a_quoted_comparative_does_not_flip_the_question():
    parts = [clip(("we", "want", "less"), i) for i in (2, 1)]
    q = ask("emphasis_clip", 'Which clip stresses "less" more?',
            ("The second one", "About the same", "Clip one"))
    assert Decoder(q, parts).predict("primary").index == 2


def test_neutral_completion_wording_and_continuation_have_opposite_polarity():
    continuation = [{"ending": {"continuation": 2.}}]
    for body, expected in (("Has the caller finished, with no more digits to come?", 0),
                           ("Are more digits to come?", 1), ("Are they pausing partway?", 1)):
        q = ask("list_finished", body)
        assert Decoder(q, continuation).predict("primary").index == expected


def test_unvoiced_ending_falls_back_for_pitch_while_preserving_energy():
    n = 40
    trace = Trace(np.arange(n) / 100, np.zeros(n), np.linspace(-30., -20., n))
    q = ask("query_or_confirm", "Is this a query?")
    decoder = Decoder(q, [{"ending": trace.endings()}])
    assert decoder.predict("primary").fallback == "no_terminal_contour"
    assert decoder.predict("baseline").fallback == "no_terminal_contour"
    assert decoder.predict("energy").index == 1


def test_lexical_only_binding_is_invariant_to_speaker_and_word_cue_scale():
    words = ("send", "three", "today")
    a, b = (clip(words, i) for i in (1, 2))
    q = ask("focus_fit", options=("How many should I send today?", "When should I send three?"))
    pred = [Decoder(q, [c]) for c in (a, b)]
    assert pred[0].predict("lexical") == pred[1].predict("lexical")
    assert [d.predict("primary").index for d in pred] == [0, 1]
