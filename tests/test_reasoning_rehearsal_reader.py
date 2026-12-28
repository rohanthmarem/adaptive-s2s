import unittest
from pathlib import Path

from scripts import reasoning_rehearsal as r
from scripts import reasoning_rehearsal_reader as reader

PLAN = r.wire.parse((Path(__file__).resolve().parents[1] / "experiments/reasoning/rehearsal/protocol.json").read_bytes())


def update(*slots):
    return [slots[i] if i < len(slots) else keep() for i in range(4)]


def keep():
    return [[1., 0., 0., 0.], [1., 0.], 1., 0]


def put(role, a, b, p=1.):
    return [[0., 0., 0., 1.], [1. - role, float(role)], p, a * 8 + b - a - 1]


def clear():
    return [[0., 1., 0., 0.], [1., 0.], 1., 0]


def query(current=0, fast=.96):
    scores = [0.] * 5
    scores[current] = 1.
    return scores, [fast, 1. - fast]


class ReadBack(unittest.TestCase):
    def setUp(self):
        self.state = reader.State()
        self.state.write("My reset is look at her and my next is the bus.",
                         update(keep(), keep(), put(0, 3, 6), put(1, 10, 12)), PLAN)
        self.state.write("For fast reset for slow next.", update(put(0, 2, 3), put(1, 5, 6)), PLAN)

    def read(self, current=0, fast=.96, eligible=True):
        return reader.read(self.state, query(current, fast), eligible)

    def test_rollout_uses_probability_of_complete_source(self):
        self.state.write("Use Alice now.", update(keep(), keep(), put(0, 1, 3, .75)), PLAN)
        answer, score = self.read()
        self.assertEqual(answer, dict(route="conditional", role=0, source=[2, 1, 3], rule=[1, 2, 3], text="Alice now"))
        self.assertAlmostEqual(score, .72)
        self.assertEqual(self.read(fast=.1)[0]["text"], "the bus")

    def test_missing_source_never_uses_next_best(self):
        self.state.write("Forget the reset.", update(keep(), keep(), clear()), PLAN)
        self.assertEqual(self.read(), (r.abstain(), 0.))
        self.assertEqual(self.read(1), (r.abstain(), 0.))

    def test_missing_rule_mass_stays_missing(self):
        entry = [[.32, .36, .32, 0.], [1., 0.], 1., 0]
        self.state.write("Maybe.", update(entry), PLAN)
        self.assertEqual(self.read(), (r.abstain(), 0.))

    def test_no_discarded_mass_is_renormalized(self):
        self.state.write("For fast reset.", update(put(0, 2, 3, .18)), PLAN)
        self.assertAlmostEqual(self.read()[1], .96 * .18)

    def test_replacing_rule_with_low_confidence_cannot_restore_stale_order(self):
        entry = [[.48, 0., 0., .52], [.1, .9], .40, 0]
        self.state.write("Next instead.", update(entry), PLAN)
        self.assertNotEqual(self.read()[0]["text"], "look at her")

    def test_direct_overrides_do_not_require_permission_to_use_speed(self):
        self.state.write("I revoke both.", update(clear(), clear()), PLAN)
        self.assertEqual(self.read(), (r.abstain(), 0.))
        self.assertEqual(self.read(2, 1., False)[0]["text"], "the bus")

    def test_stop_and_invalid(self):
        for i in (3, 4):
            self.assertEqual(self.read(i), (r.abstain(), 0.))
        self.assertEqual(self.read(eligible=False), (r.abstain(), 0.))

    def test_cut_skips_abstentions_but_never_converts_to_another_role(self):
        raw, score = self.read()
        self.assertEqual(reader.select(raw, score, score), raw)
        self.assertEqual(reader.select(raw, score, None), r.abstain())
        self.assertEqual(reader.select(raw, score, .97), r.abstain())
        direct, score = self.read(1)
        self.assertEqual(reader.select(direct, score, None), direct)

    def test_exactly_one_copy_in_wrapper(self):
        answer, _ = self.read()
        self.assertEqual(reader.verbatim(answer, "You asked for {copy}."), "You asked for look at her.")
        for bad in ("No copies", "{copy} and {copy}", "look at her then {copy}", "{query} {copy}"):
            with self.assertRaises(r.wire.Rejected):
                reader.verbatim(answer, bad)

    def test_checkpoint_requires_consent_and_source_pin_before_loading(self):
        with self.assertRaises(r.wire.Rejected):
            reader.Reader.from_checkpoint(None, None, {}, "0" * 64, PLAN, session="a", authorized=True)
        with self.assertRaises(r.wire.Rejected):
            reader.Reader.from_checkpoint(None, None, {}, r.wire.pin({}), PLAN, session="a", authorized=False)

    def test_reset_only_after_explicit_consent(self):
        with self.assertRaises(r.wire.Rejected):
            reader.Reader(None, None, None, PLAN, None, session="a", authorized=False)
        machine = reader.Reader(None, None, None, PLAN, None, session="a", authorized=True)
        self.assertEqual(machine.decide("Can I speak?", ratio=1.4, valid=True, session="b"), r.abstain())
        self.assertFalse(machine.enabled)
        self.assertFalse(machine.confirm("Old turn.", session="a", speaker="user", confirmed=True))

    def test_unconfirmed_turn_is_not_stored_or_reused(self):
        machine = reader.Reader(None, None, None, PLAN, None, session="a", authorized=True)
        machine.state = self.state
        self.assertFalse(machine.confirm("Change.", session="a", speaker="other", confirmed=True))
        self.assertFalse(machine.enabled)
        self.assertEqual(machine.state.trace(), [None] * 4)

    def test_compact_cache_has_only_sources(self):
        self.assertLessEqual(self.state.nbytes(), PLAN["runtime"]["max_persistent_bytes"])
        self.assertNotIn(b"For fast", self.state.pack())
