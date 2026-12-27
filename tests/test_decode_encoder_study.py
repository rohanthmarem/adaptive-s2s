from __future__ import annotations

import sys
import unittest
from collections import Counter
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from decode_encoder_study import ORDERS, PERIOD, benchmark, timer_row, worker


class Model:
    def encode(self):
        return 1

    def generate_with_fallback(self):
        return "abc"

    def add_word_timestamps(self):
        return (("abc", 0.1, 0.32),)

    def recognize(self):
        self.encode()
        return SimpleNamespace(text=self.generate_with_fallback(), words=self.add_word_timestamps())


class TestCPU(unittest.TestCase):
    def test_all_orders_and_mirror(self):
        self.assertEqual(set(ORDERS[:6]), set(permutations((1, 2, 4))))
        self.assertEqual(ORDERS[-2], ORDERS[-1][::-1])
        self.assertEqual(Counter(k for order in ORDERS for k in order), {1: 8, 2: 8, 4: 8})

    def test_callback_delays_include_missed_periods_and_stop(self):
        t = 777777777777777
        self.assertEqual(timer_row([t + 2 * PERIOD + 5000], t, t + 3 * PERIOD + 55000), [32005, 32055, 55])
        self.assertEqual(timer_row([t + PERIOD + 5000], t, t + PERIOD - 1000), [])
        self.assertEqual(timer_row([t + PERIOD + 5000], t, t + PERIOD + 2000), [2])

    def test_multiple_passes_included_in_cost(self):
        model = Model()
        first = benchmark(model, model.recognize)

        def repeated():
            model.recognize()
            return model.recognize()

        again = benchmark(model, repeated)
        self.assertEqual(again["passes"], 2)
        self.assertEqual(first["recognition_sha256"], again["recognition_sha256"])
        self.assertNotIn("text", first)
        self.assertEqual(vars(model), {})

    def test_word_timestamps_part_of_identity(self):
        model = Model()
        first = benchmark(model, model.recognize)
        with patch.object(model, "add_word_timestamps", return_value=(("abc", 0.1, 0.33),)):
            changed = benchmark(model, model.recognize)
        self.assertNotEqual(first["recognition_sha256"], changed["recognition_sha256"])

    def test_failure_cleans_up(self):
        model = Model()
        with self.assertRaisesRegex(RuntimeError, "stop"):
            benchmark(model, lambda: self.fail_request())
        self.assertEqual(vars(model), {})

    @staticmethod
    def fail_request():
        raise RuntimeError("stop")

    def test_cannot_launch_worker_unattended(self):
        with patch.dict("os.environ", {}, clear=True), self.assertRaisesRegex(SystemExit, "supervised"):
            worker(0)


if __name__ == "__main__":
    unittest.main()
