import copy
import math
import unittest
from pathlib import Path

from scripts import reasoning_binding_wire as wire
from scripts import reasoning_rehearsal as r

PLAN = wire.parse((Path(__file__).resolve().parents[1] / "experiments/reasoning/rehearsal/protocol.json").read_bytes())


def sample():
    return dict(id="a" * 32, turns=[
        "My reset cue is look at May and my next cue is tell the story.",
        "For quick use reset and for slow use next.",
        "Change my reset cue to face the crowd.",
    ], current="We can build this together.", ratio=1.4, valid=True)


def labels():
    k = r.empty("keep")
    a = r.empty("replace")
    return [
        [k, k, [a[0], 0, 4, 7], [a[0], 1, 12, 15]],
        [[a[0], 0, 3, 4], [a[0], 1, 8, 9], k, k],
        [k, k, [a[0], 0, 5, 8], k],
    ]


class CausalEdits(unittest.TestCase):
    def setUp(self):
        self.row = sample()
        self.edits = labels()

    def choice(self, request="conditional"):
        states = r.apply_labels(self.row, self.edits, PLAN)
        return r.target(self.row, request, states[-1], PLAN)

    def test_correction_owns_exact_words(self):
        decision = self.choice()
        self.assertEqual(decision, dict(route="conditional", role=0, rule=[1, 3, 4], source=[2, 5, 8],
                                        text="face the crowd"))

    def test_another_delivery_keeps_earlier_source(self):
        self.row.update(ratio=.7)
        decision = self.choice()
        self.assertEqual(decision["role"], 1)
        self.assertEqual(decision["source"], [0, 12, 15])
        self.assertEqual(decision["text"], "tell the story")

    def test_current_override_without_delivery(self):
        self.row.update(ratio=None, valid=False)
        self.assertEqual(self.choice("ask_next"), dict(route="direct", role=1, rule=None, source=[0, 12, 15],
                                                        text="tell the story"))
        self.assertEqual(self.choice(), r.abstain())

    def test_one_role_does_not_fall_back_to_another(self):
        for operation in ("uncertain", "clear"):
            self.edits[-1][2] = r.empty(operation)
            self.assertEqual(self.choice(), r.abstain())
            self.assertEqual(self.choice("ask_reset"), r.abstain())
            self.assertEqual(self.choice("ask_next")["role"], 1)

    def test_revoke_permission_suppresses_read(self):
        self.edits[-1][0] = r.empty("clear")
        self.assertEqual(self.choice(), r.abstain())
        self.assertEqual(self.choice("ask_reset")["route"], "direct")

    def test_no_silent_missing_authorization(self):
        self.edits[1][0] = r.empty("keep")
        self.assertEqual(self.choice(), r.abstain())

    def test_no_conditional_at_ordinary_rate_or_without_signal(self):
        for rate, valid in ((1., True), (1.4, False), (None, False)):
            self.row.update(ratio=rate, valid=valid)
            self.assertEqual(self.choice(), r.abstain())

    def test_stop_and_unrelated_are_never_reads(self):
        for current in ("stop", "unrelated"):
            self.assertEqual(self.choice(current), r.abstain())

    def test_future_values_do_not_change_prior_state(self):
        prefix = copy.deepcopy(self.row)
        prefix["turns"].pop()
        early = r.apply_labels(prefix, self.edits[:-1], PLAN)
        whole = r.apply_labels(self.row, self.edits, PLAN)
        self.assertEqual(early, whole[:-1])
        self.assertEqual(r.target(prefix, "conditional", early[-1], PLAN)["text"], "look at May")

    def test_reject_value_with_wrong_role(self):
        self.edits[2][2][1] = 1
        with self.assertRaises(wire.Rejected):
            self.choice()

    def test_reject_invalid_from_and_to(self):
        for start, end in ((2, 2), (-1, 3), (0, 9), (0, 25), (True, 4)):
            self.edits[2][2][2:] = [start, end]
            with self.assertRaises(wire.Rejected):
                self.choice()

    def test_no_spans_on_unchanged_slots(self):
        self.edits[0][0] = ["keep", 0, 0, 1]
        with self.assertRaises(wire.Rejected):
            self.choice()

    def test_reject_malformed_measurement(self):
        for rate, valid in ((math.inf, True), (math.nan, True), (True, True), (.2, True), (1., 1), (None, True)):
            with self.assertRaises(wire.Rejected):
                r.validate_row(self.row | dict(ratio=rate, valid=valid), PLAN)

    def test_reject_labels_as_features(self):
        for name in ("type", "corrected", "expected", "time", "speaker_id", "role", "cue", "source"):
            with self.assertRaises(wire.Rejected):
                r.validate_row(self.row | {name: 1}, PLAN)

    def test_reject_bad_text(self):
        for text in ("", " ", "x\nfoo", "a <|im_end|>", "a " * 38 + "abc"):
            with self.assertRaises(wire.Rejected):
                r.validate_row(self.row | dict(current=text), PLAN)

    def test_decline_not_credited_as_real_answer(self):
        self.assertNotEqual(self.choice(), r.abstain())

    def test_provenance_is_not_a_text_check(self):
        answer = self.choice()
        invalid = answer | dict(source=[0, 4, 7])
        with self.assertRaises(wire.Rejected):
            r.verify_output(self.row, invalid, PLAN)
        with self.assertRaises(wire.Rejected):
            r.verify_output(self.row, answer | dict(rule=None), PLAN)
        with self.assertRaises(wire.Rejected):
            r.verify_output(self.row, answer | dict(text="something else"), PLAN)

    def test_reject_role_leakage_in_abstention(self):
        with self.assertRaises(wire.Rejected):
            r.verify_output(self.row, r.abstain() | dict(role=0), PLAN)

    def test_reject_hidden_input_marker(self):
        with self.assertRaises(wire.Rejected):
            r.verify_output(self.row, self.choice() | dict(marker=17), PLAN)
