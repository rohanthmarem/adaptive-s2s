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
