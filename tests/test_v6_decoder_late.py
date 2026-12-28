import copy
import unittest
from unittest.mock import patch

from scripts import v6_decoder_late as late


def example():
    spec = late.PLAN
    return {
        "job": spec["job"],
        "device": "Tesla T4",
        "source": spec["payload_sha256"],
        "hardware": spec["hardware"].copy(),
        "inputs": late.scale.PLAN["base"]["reply_inputs"],
        "study": late.scale.PLAN["study"],
        "load_seconds": 359,
        "seconds": 15900,
        "versions": late.scale.MODEL["libraries"].copy(),
        "plan": spec["primary_plan_sha256"],
        "wiring": {"arm": "paired", "initial": 1.4285680055618286, "final": 0.5046720504760742},
        "outputs": dict.fromkeys(late.required(), "f" * 64),
        "arms": {key: {} for key in late.original.ARMS},
        "model": {"bytes": 7529850112, "four_bit_layers": 208, "hashes": late.expected_weights()},
    }


class Overtime(unittest.TestCase):
    def test_only_interrupted_clock_criterion_can_be_relaxed(self):
        record = example()
        late.validate(record)
        for name, wrong in [
            ("job", "0" * 32),
            ("device", "Tesla V100"),
            ("source", "2" * 64),
            ("study", "mechanism"),
            ("inputs", "b" * 64),
            ("plan", "9" * 64),
            ("versions", {}),
            ("load_seconds", 0),
            ("load_seconds", 15900),
            ("seconds", 10500),
            ("seconds", 32401),
            ("seconds", float("nan")),
            ("hardware", {"compute": "bfloat16", "requested": "T4"}),
            ("model", record["model"] | {"hashes": {}}),
            ("model", record["model"] | {"four_bit_layers": 0}),
            ("wiring", record["wiring"] | {"final": 0.25}),
            ("arms", {"paired": {}}),
            ("outputs", {"paired.pt": "a" * 64}),
        ]:
            with self.subTest(key=name, value=wrong), self.assertRaises(ValueError):
                late.validate(record | {name: wrong})

    def test_exact_original_failure_required(self):
        with (
            patch.object(late.runner, "outputs", return_value=example()),
            self.assertRaises(ValueError),
        ):
            late.require_missed_limit({})
        with (
            patch.object(late.runner, "outputs", side_effect=ValueError("bad source")),
            self.assertRaisesRegex(ValueError, "bad source"),
        ):
            late.require_missed_limit({})
        with patch.object(
            late.runner, "outputs", side_effect=ValueError("Frozen model verification failed")
        ):
            late.require_missed_limit({})

    def test_seal_check_precedes_outcome_access(self):
        old = example()
        changed = copy.deepcopy(old)
        changed["outputs"]["text.npz"] = "e" * 64
        with (
            patch.object(late, "capture", return_value=changed),
            patch.object(late, "frozen", return_value=old),
            patch.object(late.prior, "held_panel") as read,
        ):
            with self.assertRaises(ValueError):
                late.score()
            read.assert_not_called()

    def test_quality_never_supersedes_failed_time_or_the_primary(self):
        with patch.object(late.original, "gate", return_value={"passed": True, "conditions": {}}):
            status = late.disposition({}, {})
        self.assertTrue(status["quality"]["passed"])
        self.assertFalse(status["time_passed"])
        self.assertFalse(status["eligible"])
        self.assertFalse(status["promote"])
