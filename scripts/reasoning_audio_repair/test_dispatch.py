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
        plan = {"acceptance": {"prepared": "m", "asr_pilot": {"asr": "n"}, "asr_completion": {"asr": "p"}}}
        with patch.object(paired, "check_prior", return_value=plan):
            for stage, floor in (("paired-prompts", 8), ("paired-decode", 12)):
                host = {"pressure": 1, "minimum_gib": floor, "new_swapouts": 0, "swap_change_mib": 0, "growth_mib": 0}
                record = {"stage": stage, "limits": {"minimum_gib": {"launch": floor, "live": 7}},
                          "status": {"ready": True, "checked": True, "exit_code": 0, "allocation": False, "host": host}}
                self.assertEqual(paired.readiness(record), ("m", "n", "p"))
                for change in ({"minimum_gib": floor - 0.001}, {"pressure": 2}, {"new_swapouts": 1},
                               {"swap_change_mib": 1}, {"growth_mib": 1, "swap_change_mib": -1}):
                    with patch.dict(host, change), self.assertRaisesRegex(Rejected, "stage_status"):
                        paired.readiness(record)
                for change in ({"allocation": True}, {"checked": False}, {"exit_code": 1}, {"ready": False}):
                    with patch.dict(record["status"], change), self.assertRaises(Rejected):
                        paired.readiness(record)
                with patch.dict(record["limits"]["minimum_gib"], live=6), self.assertRaises(Rejected):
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
        for stage, memory in (("check-headroom", 150), ("paired-prompts", 1150), ("paired-decode", 5120)):
            self.assertEqual(stages.STEPS[stage], memory)
            stages.check_swap(stage, 50, 49, {"growth_mib": 0, "new_swapouts": 0})
            with self.assertRaisesRegex(Rejected, "swap_increased"):
                stages.check_swap(stage, 50, 49, {"growth_mib": 1, "new_swapouts": 0})
        self.assertEqual(stages.PREVIOUS["paired-prompts"], "check-headroom")
        self.assertEqual(stages.PREVIOUS["paired-decode"], "paired-prompts")
        updated = ["scripts/reasoning_audio_repair/" + item for item in ("paired.py", "stages.py", "test_dispatch.py")]
        key = str(paired.HEADROOM.relative_to(paired.ROOT))
        amendment = {"files": {}, "fixtures": {"tested": 22},
                     "changes": {"permitted_replacements": updated, "prompt_status_minimum_gib": 8,
                                 "prompt_minimum_gib": {"launch": 8, "live": 7}}}
        old = {**dict.fromkeys(updated, "previous"), "generation.py": "frozen"}
        current = {**dict.fromkeys(updated, "revised"), "generation.py": "frozen", key: "authorization"}
        record = {"fixtures": {"tested": 22}, "files": current}
        with patch.object(paired, "verified_json", return_value=amendment):
            paired.check_amendment(record, old)
            for change in ({"generation.py": "changed"}, {"other": "addition"}):
                with patch.dict(current, change), self.assertRaisesRegex(Rejected, "dispatch_drift"):
                    paired.check_amendment(record, old)
            with patch.dict(amendment["changes"], prompt_status_minimum_gib=7), self.assertRaises(Rejected):
                paired.check_amendment(record, old)


if __name__ == "__main__":
    unittest.main()
