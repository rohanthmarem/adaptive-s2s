from __future__ import annotations

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.reasoning_styletalk_stage import enforce

from . import slim_cap as policy, slim_cap_stage as stage
from .common import Rejected


WINDOW = ["2026-01-01T00:00:00Z", "2026-01-01T00:07:00Z"]
START = policy.prior.utc(WINDOW[0])
RECEIPT = "a" * 64
DESIGN = "b" * 40


def record(kind=policy.PILOT):
    real = kind == policy.PILOT
    row = {"study": "P30", "stage": kind, "window": WINDOW.copy(), "authorized_window": WINDOW.copy(),
           "controllers": [], "metal": real, "generation": real, "design": DESIGN,
           "registered_utc": "2026-01-01T00:00:06Z", "limits": policy.limits(kind)}
    if real:
        row["previous"] = {"stage": policy.CHECK, "receipt": RECEIPT, "record": "slot", "pin": "d" * 40}
        row["status_window_utc"] = [WINDOW[0], "2026-01-01T00:00:05Z"]
        row["status"] = {
            "checked": True, "ready": True, "exit_code": 0, "allocation": False, "accounts": ["FREE", "FREE"],
            "route": "local_offline_apple_decoder", "observed_utc": row["status_window_utc"][1],
            "design": DESIGN, "limits": policy.limits(kind), "window": WINDOW.copy(), "fixture_receipt": RECEIPT,
            "host": {"pressure": 1, "minimum_gib": 11.5, "growth_mib": 0, "new_swapouts": 0,
                     "swap_change_mib": 0, "controllers": 0, "controller_rss_kib": {}},
        }
    return row


def environment():
    memory = SimpleNamespace(available=Mock(return_value=11.5), stats=SimpleNamespace(remaining=[0, 0, 0, 77]))
    return memory, Mock(return_value=1), Mock(return_value=(40, 500))


def supervisor(row):
    with patch.object(stage, "window", side_effect=lambda a, b, cap: {
        "window_utc": [a, b], "combined_mib": cap, "pressure": 1,
    }):
        return stage.supervisor_limits(row)


class CapAdmission(unittest.TestCase):
    def test_new_launch_and_live_boundaries(self):
        row = record()
        policy.admission(row, START + 6)
        bounds, seconds = supervisor(row)
        self.assertEqual(seconds, 300)
        self.assertEqual(bounds["disk_gib"], {"launch": 2, "live": 2})
        for launching, floor in ((True, 11.5), (False, 7)):
            enforce(bounds, START + 10, launching, floor, 1, 0, 0, 4096)
            with self.assertRaisesRegex(ValueError, "available"):
                enforce(bounds, START + 10, launching, floor - 2**-20, 1, 0, 0, 4096)
            with self.assertRaisesRegex(ValueError, "memory"):
                enforce(bounds, START + 10, launching, floor, 1, 0, 0, 4096 + 2**-10)

    def test_bad_host_evidence(self):
        row = record()
        for change in ({"minimum_gib": 11.5 - 2**-20}, {"minimum_gib": float("inf")}, {"pressure": 2},
                       {"new_swapouts": 1}, {"growth_mib": 1, "swap_change_mib": -5}, {"swap_change_mib": 1},
                       {"controllers": 1}, {"controller_rss_kib": {"123": 400}}):
            with self.subTest(change=change), patch.dict(row["status"]["host"], change):
                with self.assertRaises(Rejected):
                    policy.admission(row, START + 10)
                with self.assertRaises(Rejected):
                    supervisor(row)

    def test_status_origin_and_target_binding(self):
        row = record()
        for change in ({"design": "c" * 40}, {"fixture_receipt": "c" * 64}, {"window": WINDOW[::-1]},
                       {"route": "remote"}, {"allocation": True}, {"ready": False}, {"checked": False},
                       {"exit_code": 1}, {"accounts": ["FREE", "BUSY"]}, {"stop": "available"}):
            with patch.dict(row["status"], change), self.assertRaisesRegex(Rejected, "status_gate"):
                policy.admission(row, START + 10)

    def test_old_and_partially_changed_limits_refused(self):
        row = record()
        for change in ({"combined_mib": 5120}, {"combined_mib": 4097}, {"minimum_gib": {"launch": 12, "live": 7}},
                       {"minimum_gib": {"launch": 11.5, "live": 6.9}}, {"worker_seconds": 301},
                       {"max_pressure": 2}, {"swap_growth_mib": 1}, {"new_swapouts": 1}, {"attempts": 2}):
            with patch.dict(row["status"]["limits"], change):
                with self.assertRaises(Rejected):
                    policy.admission(row, START + 10)
                with patch.dict(row["limits"], change), self.assertRaises(Rejected):
                    supervisor(row)

    def test_no_stale_or_future_status(self):
        row = record()
        policy.admission(row, START + 35)
        for offset in (4, 5, 35.01):
            with self.assertRaises(Rejected):
                policy.admission(row, START + offset)
        with patch.dict(row, status_window_utc=["2026-01-01T00:00:01Z", row["status"]["observed_utc"]]):
            with self.assertRaisesRegex(Rejected, "status_clock"):
                policy.admission(row, START + 7)
        with patch.dict(row, registered_utc="2026-01-01T00:00:36Z"), self.assertRaises(Rejected):
            supervisor(row)

    def test_remaining_time_and_immutable_window(self):
        for kind, remaining in ((policy.CHECK, 40), (policy.PILOT, 360)):
            row = record(kind)
            row["window"][1] = row["authorized_window"][1] = "2026-01-01T00:06:20Z"
            if kind == policy.PILOT:
                row["status"]["window"] = row["window"].copy()
            policy.admission(row, START + 380 - remaining)
            with self.assertRaisesRegex(Rejected, "pilot_window"):
                policy.admission(row, START + 381 - remaining)
            row["authorized_window"] = WINDOW
            with self.assertRaisesRegex(Rejected, "pilot_limits"):
                policy.admission(row, START + 8)

    def test_synthetic_stage_stays_small_and_isolated(self):
        row = record(policy.CHECK)
        bounds, seconds = supervisor(row)
        self.assertEqual((bounds["combined_mib"], seconds), (150, 25))
        self.assertEqual(bounds["minimum_gib"], {"launch": 7, "live": 5.5})
        self.assertNotIn("disk_gib", bounds)
        args = SimpleNamespace(record="slim_pilot_slot_cap_toy", pin="e" * 40, stage=policy.CHECK,
                               prior_receipt=None, worker=False)
        with patch.object(stage.prior, "spec", return_value=row), patch.object(stage, "sources"), \
                patch.object(stage, "inputs") as inputs, patch.object(stage.prior, "comparison") as comparison, \
                patch.object(policy, "status") as status, patch.object(stage, "fixtures") as previous:
            self.assertEqual(stage.registration(args, START + 7), (row, None))
            for change in ({"status": {}}, {"previous": {}}, {"controllers": [1]}, {"metal": True},
                           {"generation": True}, {"status_window_utc": []}, {"limits": policy.limits(policy.PILOT)}):
                with patch.dict(row, change), self.assertRaises(Rejected):
                    stage.registration(args, START + 7)
            for change in ({"worker": True}, {"prior_receipt": RECEIPT}):
                with patch.dict(vars(args), change), self.assertRaises(Rejected):
                    stage.registration(args, START + 7)
            for operation in (inputs, comparison, status, previous):
                operation.assert_not_called()

    def test_no_cross_revision_fixture_or_missing_checks(self):
        guard = {"freeze": "proof", "previous": None, "report": {"tests": 52}, "worker_seconds": 25,
                 "max_pressure": 1, "peak_mib": 150, "controller_count": 0, "controller_rss_kib": {},
                 "growth_mib": 0, "new_swapouts": 0, "limits": policy.limits(policy.CHECK)}
        row = record(policy.CHECK)
        with patch.object(stage.stages, "guard_receipt", return_value=guard), \
                patch.object(stage, "checkpoint", return_value="proof"):
            stage.fixtures(row, DESIGN, RECEIPT)
            for change in ({"freeze": "old"}, {"report": {"tests": 38}}, {"peak_mib": 150.01},
                           {"worker_seconds": 26}, {"new_swapouts": 1}, {"controller_count": 1},
                           {"limits": policy.limits(policy.PILOT)}):
                with patch.dict(guard, change), self.assertRaises(Rejected):
                    stage.fixtures(row, DESIGN, RECEIPT)

    def test_current_status_checked_before_historical_inputs(self):
        row = record()
        args = SimpleNamespace(record="slim_pilot_slot_cap_real", pin="e" * 40, stage=policy.PILOT,
                               prior_receipt=RECEIPT, worker=False)
        row["status"]["host"]["minimum_gib"] = 11
        with patch.object(stage.prior, "spec", return_value=row), patch.object(stage, "sources") as sources, \
                patch.object(stage, "inputs") as inputs:
            for when in (START + 10, None):
                with self.assertRaisesRegex(Rejected, "available"):
                    stage.registration(args, when)
            sources.assert_not_called()
            inputs.assert_not_called()

    def test_historical_link_preserved_at_new_floor(self):
        row = record()
        archive = {"tests_receipt": "old", "status": {"host": {"minimum_gib": 13.5}}}
        before = deepcopy(archive)
        history = {"acceptance": {"prepared": "a", "asr_pilot": {"asr": "b"}, "asr_completion": {"asr": "c"}}}
        gate = {"pin": "g", "tasks": 6, "clips": 19, "eligible": 24, "total_tokens": 5340, "overflow": 0}
        link = {"record": "archive", "pin": "origin", "receipt": "receipt", "gate": "g",
                "dialogues": 6, "clips": 19, "requests": 24}
        base = {"prompts": link, "original": "original"}
        args = SimpleNamespace(record="slim_pilot_slot_cap_real", pin="e" * 40, stage=policy.PILOT,
                               prior_receipt=RECEIPT, worker=True)
        row["previous"]["record"] = "slim_pilot_slot_cap_check"
        with patch.object(stage.prior, "spec", side_effect=[row, record(policy.CHECK)]), \
                patch.object(stage, "sources", return_value=base), patch.object(stage, "fixtures"), \
                patch.object(stage.prior, "comparison", return_value=("proof", "runtime")), \
                patch.object(stage.stages, "registered", side_effect=[archive, {}]), \
                patch.object(stage.paired, "check_prior", return_value=history) as prior, \
                patch.object(stage.stages, "guard_receipt", return_value={"report": gate}), \
                patch.object(stage.paired, "validate_prompt"):
            self.assertEqual(stage.registration(args), (row, (("a", "b", "c"), gate, "proof", "runtime")))
            prior.assert_called_once_with(before)
            self.assertEqual(archive, before)


class Preflight(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch.object(policy, "time"))
        self.clock.monotonic.side_effect = [0, 0, 5]
        self.inspect = self.enterContext(patch.object(policy.stages, "inspect_bounded", return_value={}))
        self.pool = self.enterContext(patch.object(policy.subprocess, "run"))
        self.pool.return_value = SimpleNamespace(returncode=0, stdout="FREE FREE")
        self.memory, self.pressure, self.swap = environment()

    def collect(self):
        report = {}
        policy.preflight(report, self.memory, self.pressure, self.swap)
        return report

    def test_exact_floor_and_single_status_call(self):
        report = self.collect()
        self.assertEqual(report["host"]["minimum_gib"], 11.5)
        self.assertEqual(report["accounts"], ["FREE", "FREE"])
        self.assertEqual(self.inspect.call_count, 2)
        self.pool.assert_called_once_with(["colab-pool", "status"], stdin=policy.subprocess.DEVNULL,
                                          capture_output=True, timeout=15, check=False, text=True)

    def test_shortfall_prevents_status(self):
        self.memory.available.side_effect = [12, 11.5 - 2**-20]
        with self.assertRaisesRegex(Rejected, "available"):
            self.collect()
        self.pool.assert_not_called()

    def test_swap_rebound_even_below_initial_prevents_status(self):
        self.swap.side_effect = [(40, 500), (32, 508), (33, 507)]
        with self.assertRaisesRegex(Rejected, "swap"):
            self.collect()
        self.pool.assert_not_called()

    def test_decline_during_status_invalidates_pass(self):
        self.memory.available.side_effect = [12, 12, 12, 12, 11.49]
        with self.assertRaisesRegex(Rejected, "available"):
            self.collect()
        self.pool.assert_called_once()
