import unittest
from copy import deepcopy
from unittest.mock import patch

from . import paired, pilot_generation, pilot_inputs, stages
from .common import Rejected, pin
from .test_pilot import answer, bound, material


def decoded(inputs, report):
    result = pilot_generation.capture(inputs, {}, answer)
    return {**result, "prompt_receipt": report["pin"], "input_ns": 50, "load_ns": 60,
            "metal_peak_bytes": 10, "total_ns": 1_000_000_000}


class DispatchTest(unittest.TestCase):
    def test_pooled_only(self):
        with bound() as (inputs, report):
            paired.validate_prompt(report, turns=len(inputs[1]))
            result = decoded(inputs, report)
            paired.validate_pilot(result, report)
            for update in ({"prompt_receipt": pin(7)}, {"tokens": 0}, {"text": "bad"}, {"input_ns": 0},
                           {"metal_peak_bytes": 0}, {"total_ns": 110}, {"requests": 23}):
                with self.assertRaises(Rejected):
                    paired.validate_pilot({**result, **update}, report)
            for key in ("generated_including_stop", "engine_first_ms", "engine_total_ms"):
                for value in ({"p95": "test"}, {"extra": 9}, {"max": float("inf")}, {"count": 23}):
                    changed = deepcopy(result)
                    changed["cost"][key].update(value)
                    with self.assertRaises(Rejected):
                        paired.validate_pilot(changed, report)

    def test_budget_totals_and_turn_assignment(self):
        with material() as (_, args):
            report = pilot_inputs.run(*args)
            for update in ({"tasks": 5}, {"requests": 23}, {"overflow": 24}, {"total_ns": 0},
                           {"clips": 0}, {"total_tokens": 2}, {"maximum_new_tokens": 998},
                           {"lengths": {**report["lengths"], "key": "hidden"}}):
                with self.assertRaises(Rejected):
                    paired.validate_prompt({**report, **update}, turns=report["clips"])

    def test_launch_memory_and_offline_status(self):
        record = {"stage": "paired-prompts", "limits": {"minimum_gib": {"launch": 9, "live": 7}},
                  "status": {"ready": True, "exit_code": 0, "allocation": False,
                             "host": {"pressure": 1, "minimum_gib": 9, "new_swapouts": 0, "swap_change_mib": 0}}}
        plan = {"acceptance": {"prepared": "m", "asr_pilot": {"asr": "n"}, "asr_completion": {"asr": "p"}}}
        with patch.object(paired, "check_prior", return_value=plan):
            self.assertEqual(paired.readiness(record), ("m", "n", "p"))
            record["stage"] = "paired-decode"
            record["limits"]["minimum_gib"]["launch"] = 12
            with self.assertRaisesRegex(Rejected, "stage_status"):
                paired.readiness(record)
            record["status"]["host"]["minimum_gib"] = 12
            self.assertEqual(paired.readiness(record), ("m", "n", "p"))
            for field in ("pressure", "new_swapouts", "swap_change_mib"):
                with patch.dict(record["status"]["host"], {field: 2}), self.assertRaises(Rejected):
                    paired.readiness(record)
            with patch.dict(record["status"], allocation=True), self.assertRaises(Rejected):
                paired.readiness(record)

    def test_no_model_import_on_prompt_worker(self):
        with material() as (_, args), patch.object(paired, "readiness", return_value=args), \
                patch.object(paired, "verified_json", return_value={"stage": "paired-prompts"}), \
                patch.object(paired, "validate_prompt") as validated, \
                patch.object(paired, "show") as show, patch.object(pilot_generation, "run") as decode, \
                patch("sys.argv", ["worker", "--stage", "paired-prompts", "--registry", "test"]):
            paired.main()
            decode.assert_not_called()
            result = show.call_args.args[0]
            validated.assert_called_once_with(result)
            self.assertEqual(result["requests"], 24)

    def test_admission_caps_and_binding(self):
        for stage, memory in (("check-dispatch", 150), ("paired-prompts", 1150), ("paired-decode", 5120)):
            self.assertEqual(stages.STEPS[stage], memory)
            stages.check_swap(stage, 50, 49, {"growth_mib": 0, "new_swapouts": 0})
            with self.assertRaisesRegex(Rejected, "swap_increased"):
                stages.check_swap(stage, 50, 49, {"growth_mib": 1, "new_swapouts": 0})
        self.assertEqual(stages.PREVIOUS["paired-prompts"], "check-dispatch")
        self.assertEqual(stages.PREVIOUS["paired-decode"], "paired-prompts")


if __name__ == "__main__":
    unittest.main()
