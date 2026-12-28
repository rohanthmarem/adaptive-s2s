import json
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import v6_decoder_device as device


class DeviceContract(unittest.TestCase):
    def test_registered_profiles(self):
        plan = json.loads(Path("experiments/encoder_v6/decoder_device_plan.json").read_bytes())
        self.assertEqual(plan["profiles"], device.PROFILES)
        for name, expected in plan["profiles"].items():
            profile = device.profile(name)
            self.assertEqual(profile, {"requested": name, "compute": expected})
            self.assertEqual(device.check(profile, "NVIDIA " + name, name == "L4"), expected)

    def test_device_and_arithmetic_must_match(self):
        with self.assertRaises(ValueError):
            device.profile("CPU")
        for requested, received, available in (
            ("L4", "Tesla T4", True),
            ("L4", "NVIDIA L4", False),
            ("T4", "NVIDIA L4", True),
        ):
            with self.assertRaises(ValueError):
                device.check(device.profile(requested), received, available)
        for profile in (
            {},
            {"requested": "T4", "compute": "bfloat16"},
            {"requested": "L4", "compute": "float16"},
        ):
            with self.assertRaises(ValueError):
                device.check(profile, "NVIDIA L4", True)

    def test_base_and_adapter_profile_match(self):
        for name in ("L4", "T4"):
            record = {"hardware": device.profile(name), "device": "NVIDIA " + name}
            self.assertEqual(device.matched(record), name)
            record["device"] = "NVIDIA H100"
            with self.assertRaises(ValueError):
                device.matched(record)

    def test_pinned_computation_for_both_launchers(self):
        from scripts import run_v6_decoder_scale as base
        from scripts import run_v6_reply_lora as adapted

        for name in ("L4", "T4"):
            args = [
                "colab-pool",
                "run",
                "--account",
                "auto",
                "--gpu",
                "T4",
                "--pip",
                "transformers==" + base.scale.MODEL["libraries"]["transformers"],
                "--study",
                "large",
                "--timeout",
                str(adapted.STUDIES["large"]["timeout"]),
            ]
            with patch.object(
                adapted,
                "baseline",
                return_value=adapted.ps.RESULTS / adapted.STUDIES["large"]["base"],
            ):
                primary = adapted.runtime(args, "large", name)
            with patch.object(adapted, "baseline", return_value=adapted.late.FORECAST):
                extended = [*args[:-1], str(adapted.EXTENSION["seconds"])]
                if name == adapted.EXTENSION["require_device"]:
                    self.assertEqual(adapted.runtime(extended, "large", name)[5], name)
                    with self.assertRaises(ValueError):
                        adapted.runtime(args, "large", name)
                else:
                    with self.assertRaises(ValueError):
                        adapted.runtime(extended, "large", name)
            for actual in (base.runtime(args, name), primary):
                self.assertEqual(actual[5], name)
                self.assertTrue("bitsandbytes==" in actual[7])
                self.assertEqual(args[5], "T4")
            with self.assertRaises(ValueError):
                base.runtime(args, "H100")
        args[-3] = "small"
        args[-1] = str(adapted.STUDIES["small"]["timeout"])
        with self.assertRaises(ValueError):
            adapted.runtime(args, "small", "L4")
