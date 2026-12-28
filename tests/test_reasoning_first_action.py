import unittest
from types import SimpleNamespace

from inkling_duplex.turns import TurnSettings, TurnTaker


class EmissionTests(unittest.TestCase):
    def test_native_cooldown_does_not_count_as_a_spoken_acknowledgement(self):
        def floor(heard, active, silence):
            return SimpleNamespace(action="mm-hmm", probs={"respond": 0.1, "listen": 0.1, "mm-hmm": 0.8})

        taker = TurnTaker(TurnSettings(backchannel=True), lambda *_: "right", None, floor=floor)
        taker.last_backchannel = 0.0
        for frame in range(1, 11):
            self.assertEqual(taker.step(frame * 0.032, 1.0, 0.032, False), [])
        for frame in range(11, 18):
            events = taker.step(frame * 0.032, 0.0, 0.032, False)
        self.assertEqual(events, [])
        self.assertTrue(taker.turn_open)
        self.assertGreater(taker.last_turn_check, 0)
        from scripts.reasoning_first_action import replay

        result = replay("right", 10, floor, last_backchannel=0.0)
        self.assertEqual(result.vote, "mm-hmm")
        self.assertEqual(result.emission, "hold")
        self.assertEqual(result.reason, "cooldown")
        self.assertAlmostEqual(result.check_s, taker.last_turn_check)

    def test_native_branch_and_fixed_callback_lattice(self):
        from scripts.reasoning_first_action import NativeFloor, replay

        for probs, vote, emission in (
            ((0.49, 0.30, 0.21), "listen", "hold"),
            ((0.50, 0.45, 0.05), "respond", "endpoint"),
            ((0.17, 0.21, 0.62), "mm-hmm", "backchannel"),
        ):
            called = []

            def predict(words, silence):
                called.append((words, silence))
                return probs

            result = replay("okay", 10, NativeFloor(predict))
            self.assertEqual(called, [("okay", 0.224)])
            self.assertEqual((result.vote, result.emission), (vote, emission))
            self.assertAlmostEqual(result.check_s, 0.544)
            self.assertGreaterEqual(result.callback_ns, 0)

    def test_missing_input_cannot_earn_hold_credit(self):
        from scripts.reasoning_first_action import replay

        def forbidden(*args):
            self.fail("no vote expected")

        self.assertIsNone(replay("", 10, forbidden).emission)
        self.assertIsNone(replay("hello", 3, forbidden).emission)

    def test_invalid_probability_or_talking_mode_is_rejected(self):
        from scripts.reasoning_first_action import NativeFloor

        for invalid in ((1, 1, 0), (0.2, 1, -0.2), (0, float("nan"), 0), (0, 1)):
            with self.assertRaises(ValueError):
                NativeFloor(lambda *_: invalid)("okay", False, 0.224)
        with self.assertRaises(ValueError):
            NativeFloor(lambda *_: (1, 0, 0))("okay", True, 0.224)


class ObservedActionTests(unittest.TestCase):
    def test_targets_are_frozen_future_behavior_without_model_fields(self):
        from scripts.reasoning_first_data import target

        for action in ("reply_y", "reply_w", "reply_n", "clarify"):
            self.assertEqual(target("partner", action), "endpoint")
        self.assertEqual(target("partner", "acknowledge"), "backchannel")
        self.assertEqual(target("same_speaker", None), "hold")
        for status in ("already_speaking", "simultaneous", "last"):
            self.assertIsNone(target(status, None))
        self.assertIsNone(target("partner", "instruct"))
        with self.assertRaises(ValueError):
            target("unverified", None)

    def test_deadlines_include_quantization_and_fail_at_equal_time(self):
        from scripts.reasoning_first_data import clocks

        self.assertEqual(clocks(2600, 5080, 1), ("met", "early"))
        self.assertEqual(clocks(2600, 5100, 1_000_000), ("met", "late"))
        self.assertEqual(clocks(2600, 5100, 999_999), ("met", "met"))
        self.assertEqual(clocks(2600, 10000, 32_000_000), ("late", "met"))
        self.assertEqual(clocks(2600, None, 1), ("met", "censored"))


class AcousticTests(unittest.TestCase):
    def test_two_slot_gradients_and_protection_across_move_boundaries(self):
        import numpy as np

        from scripts.reasoning_first_model import Slots

        scores = np.array([[0.1, 0.2, 0.7], [-0.1, 0.1, 0.0]])
        targets = np.array([1, 0])
        ticks = np.array([[0.0, 1.0], [1.0, -0.4], [0.3, 1.0], [0.5, 1.1]])
        slots = Slots(ticks, [3, 1])
        weights = slots.initial()
        weights += np.linspace(-0.3, 0.2, len(weights))
        value, grad = slots.objective(weights, scores, targets)
        self.assertTrue(np.isfinite(value))
        for i in range(len(weights)):
            step = np.zeros_like(weights)
            step[i] = 1e-5
            hi = slots.objective(weights + step, scores, targets)[0]
            lo = slots.objective(weights - step, scores, targets)[0]
            self.assertAlmostEqual(grad[i], (hi - lo) / 2e-5, places=6)
        both = slots.logits(weights)
        for row, part in enumerate((ticks[:3], ticks[3:])):
            np.testing.assert_allclose(Slots(part, [len(part)]).logits(weights)[0], both[row], atol=1e-10)
        np.testing.assert_allclose(slots.logits(slots.initial()), 0)
        with self.assertRaises(ValueError):
            Slots(ticks, [3, 0, 1])
        with self.assertRaises(ValueError):
            Slots(ticks, [2, 1])

    def test_base_gradients_and_calibration_abstention(self):
        import numpy as np

        from scripts.reasoning_first_model import calibrate, linear_objective

        x = np.array([[1, -2], [1, 0], [1, 2]], dtype=float)
        y = np.array([0, 1, 2])
        weights = np.arange(6) / 10
        _, grad = linear_objective(weights, x, y)
        for i, offset in enumerate(np.eye(6) * 1e-5):
            hi = linear_objective(weights + offset, x, y)[0]
            lo = linear_objective(weights - offset, x, y)[0]
            self.assertAlmostEqual(grad[i], (hi - lo) / 2e-5, places=6)
        self.assertEqual(calibrate(-np.eye(3), y), 0.0)
        delta = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1]])
        self.assertAlmostEqual(calibrate(delta, y), np.log(4), places=6)

    def test_cheap_control_never_sees_filterbanks_or_identity(self):
        import numpy as np

        from scripts.reasoning_first_model import acoustics, lexical

        frames = np.zeros((8, 42))
        before = acoustics(frames)
        frames[:, :32] = 1
        np.testing.assert_array_equal(acoustics(frames), before)
        frames[0, 32] = 1
        self.assertFalse(np.array_equal(acoustics(frames), before))
        with self.assertRaises(ValueError):
            acoustics(frames[:7])
        tokens = lexical("right", "f", 6400)
        self.assertEqual(tokens, lexical("right", "f", 6400))
        self.assertNotEqual(tokens, lexical("left", "f", 6400))

    def test_swap_one_component_at_a_time_and_zero_recovers_cheap(self):
        import numpy as np

        from scripts.reasoning_first_model import Components

        def scores(x):
            return np.array([x, 0, 0], dtype=float)

        case = Components(scores(1), scores(2), scores(3), scores(4))
        donor = Components(scores(10), scores(20), scores(30), scores(40))
        for arm, expected in (("full", 10), ("cheap", 6), ("zero", 6),
                              ("current_swap", 73), ("slot_swap", 46), ("history_swap", 28)):
            np.testing.assert_array_equal(case.combine(arm, donor), scores(expected))
        with self.assertRaises(ValueError):
            case.combine("history_swap")


class TimingTests(unittest.TestCase):
    def test_permitted_members_and_clipped_future(self):
        from scripts.reasoning_first_data import read_units, timing

        class Named:
            def __init__(self):
                self.paths = []

            def getinfo(self, path):
                self.paths.append(path)
                return SimpleNamespace(file_size=256)

            def read(self, info):
                return b'<timed><tu start="0" end="0.32">right</tu></timed>'

        archive = Named()
        with self.assertRaises(ValueError):
            read_units(archive, set(), "q2ea1", "f")
        self.assertEqual(archive.paths, [])
        units = read_units(archive, {"q2ea1"}, "q2ea1", "f")
        self.assertEqual(archive.paths, ["maptaskv2-2/Data/timed-units/q2ea1.f.timed-units.xml"])
        self.assertEqual(units, [(0, 6400, ("right",))])
        from hashlib import sha256

        key = sha256(b"MapTask_v2.2/q2ea1/f/0/6400").hexdigest()[:24]
        row = dict(id=key, text="right", role="f", dialogue="q2ea1", frames=6400)
        other = [(12000, 13000, ("answer",))]
        self.assertEqual(timing(row, units, other), (10880, 5600, "partner"))
        self.assertEqual(timing(row, units, [(12000, 15000, ("unrelated",))]), (10880, 5600, "partner"))
        self.assertEqual(timing(row, units, [(5000, 7800, ())])[2], "already_speaking")
        self.assertEqual(timing(row, units + other, other)[2], "simultaneous")
        self.assertEqual(timing(row, units, [])[2], "last")
        with self.assertRaises(ValueError):
            timing({**row, "text": "left"}, units, other)
        with self.assertRaises(ValueError):
            timing({**row, "frames": 6450}, units, other)

    def test_no_fallback_to_any_other_split(self):
        from scripts.reasoning_first_data import partition

        for bad in ("test", "train/../dev", "", "pilot", "DEV"):
            with self.assertRaises(ValueError):
                partition(bad)

    def test_actor_specific_duration_matching_without_reuse(self):
        from scripts.reasoning_first_data import matched

        def case(key, frames, response, who="p"):
            return dict(id=key, frames=frames, speaker=who, text="yeah", role="f", next_reply=response)

        rows = [case("a", 90, 1), case("b", 140, 1), case("c", 130, 0), case("d", 90, 0, "r")]
        self.assertEqual(matched(rows), [("b", "c")])
        rows.append(case("e", 200, 0))
        self.assertEqual(matched(rows), [("a", "c"), ("b", "e")])


class PolicyTests(unittest.TestCase):
    def test_fitted_shape_and_clock_isolation_with_fixed_coefficients(self):
        import numpy as np

        from scripts.reasoning_first_model import Head, Slots

        empty = dict(text="", gap=80, silence=80, span=0, occupancy=[0, 0, 0])
        context = dict(self=empty, partner={**empty, "text": "go"})
        vocab = {"bias": 0, "partner word go": 1, "now word right": 2}
        matrix = np.eye(3)
        linear = np.vstack((matrix, np.zeros((24, 3))))
        linear[3, 0] = 1.0
        head = Head(vocab, matrix, linear, np.zeros(24), np.ones(24), np.zeros(320), np.eye(320, 16),
                    Slots(np.zeros((1, 16)), [1]).initial(), np.ones(3))
        frames = np.zeros((16, 42))
        frames[:, 32] = 1
        hidden = np.zeros((4, 320))
        args = ("right", "g", 6400, context)
        np.testing.assert_array_equal(head.text_logits(*args), np.ones(3))
        parts = head.components(*args, frames, hidden)
        np.testing.assert_array_equal(parts.fixed, [1, 0, 1])
        np.testing.assert_array_equal(parts.history, [0, 1, 0])
        np.testing.assert_array_equal(parts.combine("cheap"), [2, 1, 1])
        np.testing.assert_array_equal(parts.combine("full"), parts.combine("cheap"))
        with self.assertRaises(ValueError):
            head.components(*args, frames, hidden[:-1])
        with self.assertRaises(ValueError):
            head.components(*args, frames[:8], hidden)

    def test_group_restriction_rejects_actor_or_map_leakage(self):
        from scripts.reasoning_first_fit import split

        rows = [dict(group=f"q{x}e", speaker=f"p{x}", map=x) for x in (2, 4, 6, 8)]
        self.assertEqual(split(rows, (2, 6), (8,)), ([0, 2], [3]))
        for key in ("speaker", "map"):
            other = rows[3] | {key: rows[0][key]}
            with self.assertRaises(ValueError):
                split(rows[:3] + [other], (2, 6), (8,))
        with self.assertRaises(ValueError):
            split(rows, (2, 6), (4,))

    def test_native_emission_history_uses_only_previous_callback_events(self):
        import numpy as np

        from scripts.reasoning_first_model import Components
        from scripts.reasoning_first_report import play

        class Stub:
            def text_logits(self, *args):
                return np.array([0.0, 0.0, 4.0])

            def components(self, *args):
                zero = np.zeros(3)
                return Components(zero, zero, self.text_logits(), zero)

        rows = [dict(id=k, role="g", frames=6400, text="go", speaker="p", dialogue="a") for k in "abc"]
        samples = {k: (None, None) for k in "abc"}
        order = [[["a", 0], ["b", 40_000], ["c", 40_000]]]
        replayed = play(Stub(), rows, [{}, {}, {}], samples, order)
        for arm in ("text", "cheap", "full"):
            actions = [replayed[k][arm]["emission"] for k in "abc"]
            self.assertEqual(actions, ["backchannel", "hold", "backchannel"])
            self.assertEqual(replayed["b"][arm]["reason"], "cooldown")
        with self.assertRaises(ValueError):
            play(Stub(), rows, [{}, {}, {}], samples, [[["a", 0], ["a", 640]]])

    def test_strict_pair_denominator_retains_censoring_and_no_trigger(self):
        from scripts.reasoning_first_report import pair_counts

        wins = dict(trigger=True, emitted=True, native=True, natural=True, reachable=True)
        cases = {"a": wins, "b": wins, "c": wins, "d": wins | dict(natural=False, reachable=False),
                 "e": wins, "f": dict(trigger=False, emitted=False, native=False, natural=False, reachable=False)}
        score = pair_counts([("a", "b"), ("c", "d"), ("e", "f")], cases)
        self.assertEqual(score["pairs"], 3)
        self.assertEqual(score["both_emitted_correct"], 2)
        self.assertEqual(score["both_native_correct"], 2)
        self.assertEqual(score["both_natural_correct"], 1)
        self.assertEqual(score["both_reachable"], 1)
        self.assertEqual(score["both_on_time_correct"], 1)

    def test_blinded_replay_join_and_swaps_recover_known_counterfactual(self):
        import numpy as np

        from scripts.reasoning_first_model import Components
        from scripts.reasoning_first_report import evaluate, play

        class Stub:
            def text_logits(self, *args):
                return np.array([0.0, 3.0, 0.0])

            def components(self, text, role, frames, prior, raw, ticks=None):
                zero = np.zeros(3)
                return Components(zero, zero, self.text_logits(), zero if ticks is None else ticks)

        rows, truth, schedule, timing, samples = [], [], [], {}, {}
        for i in range(32):
            for bit, kind in enumerate(("backchannel", "endpoint")):
                key = str(2 * i + bit)
                row = dict(id=key, role="g", frames=6400, text="go", speaker=str(i),
                           dialogue=key, group=str(i % 4))
                rows.append(row)
                truth.append(row | dict(event=kind, next_reply=bit, status="partner"))
                timing[key] = dict(status="partner", gap=6000)
                samples[key] = (None, np.array([6.0, 0, 0] if bit else [0, 0, 6.0]))
                schedule.append([[key, 0]])
        outputs = play(Stub(), rows, [{} for _ in rows], samples, schedule)
        for entry in outputs.values():
            for arm in ("text", "cheap", "full"):
                entry[arm]["callback_ns"] = 100
        timing["0"]["gap"] = 4480
        timing["2"]["status"] = "same_speaker"
        outputs["4"]["full"]["callback_ns"] = 32_000_000
        report = evaluate(truth, outputs, timing)
        self.assertEqual(report["delta_pairs"], 29)
        actual = report["primary"]
        self.assertEqual(actual["full"]["both_emitted_correct"], 32)
        self.assertEqual(actual["full"]["both_natural_correct"], 30)
        self.assertEqual(actual["zero"], actual["cheap"])
        self.assertEqual(actual["full"], actual["history_swap"])
        self.assertEqual(actual["current_swap"]["both_on_time_correct"], 0)
        self.assertEqual(actual["slot_swap"]["both_on_time_correct"], 0)
        with self.assertRaises(ValueError):
            evaluate(truth, outputs, {key: v for key, v in timing.items() if key != "3"})
