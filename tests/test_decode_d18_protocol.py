from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from scripts import decode_d18_pilot as pilot
from scripts.decode_d18_pilot_guard import Refused
from scripts.decode_d18_shadow_contract import digest


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.release = "2026-12-29T08:06:00Z"
        self.began = datetime.fromisoformat(self.release)

    def test_00_slot_not_before_or_beyond_cutoff(self):
        for delta in (-0.0001, 120, 121):
            with self.assertRaises(Refused):
                pilot.slot(self.release, "synthetic", self.began + timedelta(seconds=delta))
        self.assertEqual(pilot.slot(self.release, "synthetic", self.began), self.began + timedelta(seconds=120))
        self.assertEqual(pilot.slot(self.release, "measurement", self.began), self.began + timedelta(seconds=480))
        with self.assertRaises(Refused):
            pilot.slot("2026-12-29T08:06:00", "synthetic", self.began)

    def test_01_predecessor_must_be_successful_and_same_registration(self):
        receipt = {
            "stage": "synthetic", "passed": True, "registration_sha256": digest("registration"),
            "release": self.release, "start": (self.began + timedelta(seconds=5)).isoformat(),
            "end": (self.began + timedelta(seconds=18)).isoformat(), "exit": 0, "guard": {
                "launches": 1, "stable_s": 10, "peak_bytes": 40000, "pressure": 1,
                "initial_swapouts": 10, "swapouts": 10, "growth_mib": 0, "min_free_swap_mib": 810,
                "min_free_inactive_gib": 8.9, "min_file_backed_gib": 4,
                "preflight": {"min_free_inactive_gib": 9.9, "min_file_backed_gib": 5.3},
            },
        }
        def check(data):
            pilot.validate_prior(data, "synthetic", digest("registration"), self.began + timedelta(seconds=240))

        check(receipt)
        for key, value in (
            ("stage", "preparation"), ("registration_sha256", digest("other")), ("passed", False),
            ("end", (self.began + timedelta(seconds=121)).isoformat()), ("stop", {}), ("exit", 75),
        ):
            with self.assertRaises(Refused):
                check(receipt | {key: value})
        for key, value in (("peak_bytes", 512 * 2**20), ("growth_mib", 0.01), ("swapouts", 11), ("pressure", 2)):
            with self.assertRaises(Refused):
                check(receipt | {"guard": receipt["guard"] | {key: value}})

    def test_02_unneeded_corpus_import_is_inert(self):
        with patch.dict(sys.modules), patch.object(sys.modules["scripts"], "v6_map_audio", None, create=True):
            pilot.exclude_training_frontend()
            from scripts import v6_map_audio as frames

            self.assertNotIn("scripts.maptask_download", sys.modules)
            with self.assertRaises(Refused):
                frames.wave({})

    def test_03_sanitized_error(self):
        try:
            raise ValueError("private example")
        except ValueError as error:
            data = pilot.failure(error)
        self.assertEqual(data["type"], "ValueError")
        self.assertNotIn("private", str(data))
        self.assertEqual(data["module"], "test_decode_d18_protocol.py")
