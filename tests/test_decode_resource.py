from __future__ import annotations

import sys
import unittest
from datetime import datetime
from unittest.mock import Mock, patch

from scripts import decode_resource as shared
from scripts.decode_d18_pilot_guard import Refused

PIN = "1" * 64
START = "2026-12-29T21:00:00Z"
BEGIN = datetime.fromisoformat(START)


def controls():
    return dict(entry=str(shared.ENTRY), suites=shared.SUITES, stage="synthetic", explicit_go=True,
                controllers_absent=True, stop_first=True, model=False, status_command=False, setup=False,
                measurement=False, attempts=1, retries=0, limits=shared.reserve.contract(512), start=START,
                deadline="2026-12-29T21:02:00Z", resource_plan_sha256=PIN)


def allocation():
    return dict(id=shared.veto.STUDY, stage="allocation", entry=str(shared.veto.ENTRY), explicit_go=True,
                controllers_absent=True, models=False, remote_jobs=False, allow_metal=True, attempts=1,
                retries=0, stop_first=True, guard=shared.reserve.contract(512), start=START,
                end="2026-12-29T21:03:00Z", observer_entry=str(shared.ENTRY), registration_sha256=PIN,
                resource_go=True, resource_plan_sha256=PIN, resource_checks=dict.fromkeys(shared.RECEIPT, PIN))


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.supervisor = Mock(guard=dict(launches=0, preflight={}, reserve=shared.reserve.contract(512)))
        self.record = dict(stage="allocation", slot_sha256=PIN)
        self.slot = allocation()
        self.plan = {"d19": dict(worker=str(shared.veto.ENTRY), observer_entry=str(shared.ENTRY),
                                 registration_sha256=PIN, guard=shared.reserve.contract(512),
                                 wall_s=180, identity_route_changed=False)}

    def test_one_checked_observer_with_frozen_setup(self):
        steps = []
        self.supervisor.admission.side_effect = lambda: steps.append("admit")
        self.supervisor.sample.side_effect = lambda: steps.append("sample")
        with patch.object(shared.pool, "check_executable", side_effect=lambda: steps.append("cli")), \
             patch.object(shared.pool, "collect", side_effect=lambda *a: steps.append("collect")), \
             patch.object(shared.pool, "verify", side_effect=lambda *a: steps.append("verify")):
            shared.checked_status(self.supervisor, self.record, lambda guard: steps.append("limits"))
            self.assertEqual(steps, ["cli", "admit", "sample", "collect", "admit", "sample", "limits", "verify"])
            self.supervisor.guard["preflight"]["changed"] = True
            self.assertEqual(self.record["setup_guard"]["preflight"], {})
            self.assertEqual(self.record["status_command"], ["colab-pool", "status"])
            self.assertIs(self.record["status_checked"], True)

    def test_status_requires_fresh_setup(self):
        with patch.object(shared.pool, "check_executable") as check:
            for row in ({"launches": 1, "preflight": {}}, {"launches": 0}):
                with self.assertRaisesRegex(Refused, "setup_phase"):
                    shared.checked_status(Mock(guard=row), {}, Mock())
            with self.assertRaisesRegex(Refused, "setup_phase"):
                shared.checked_status(self.supervisor, {"status_command": []}, Mock())
            check.assert_not_called()

    def test_collection_fault_has_no_fallback(self):
        with patch.object(shared.pool, "check_executable"), \
             patch.object(shared.pool, "collect", side_effect=Refused("unconfirmed")) as collect, \
             patch.object(shared.pool, "verify") as verify, self.assertRaisesRegex(Refused, "unconfirmed"):
            shared.checked_status(self.supervisor, self.record, Mock())
        collect.assert_called_once()
        verify.assert_not_called()
        self.assertNotIn("status_checked", self.record)

    def test_failed_tree_review_cannot_leave_checked_status(self):
        with patch.object(shared.pool, "check_executable"), patch.object(shared.pool, "collect"), \
             patch.object(shared.pool, "verify", side_effect=Refused("tree")), self.assertRaisesRegex(Refused, "tree"):
            shared.checked_status(self.supervisor, self.record, Mock())
        self.assertIs(self.record["status_checked"], False)

    def test_allocation_keeps_480_and_requires_checked_zero_launches(self):
        with patch.object(shared.veto, "read", return_value=self.slot) as read, \
             patch.object(shared, "reviewed", return_value=(self.plan, None)) as prior, \
             patch.object(shared, "checked_status") as checked, patch.object(shared.reserve, "verify") as verify:
            shared.allocation_status(self.supervisor, self.record)
            read.assert_called_once_with(shared.veto.path("allocation", "slot"), PIN)
            prior.assert_called_once_with(self.slot, BEGIN)
            checked.call_args.args[-1](self.supervisor.guard)
            verify.assert_called_once_with(self.supervisor.guard, 512, launches=0)
            self.assertEqual(self.supervisor.guard["reserve"]["combined_mib"], 480)

    def test_allocation_refuses_other_caps_and_identity(self):
        with patch.object(shared.veto, "read") as read:
            for key, limit in (("identity", 512), ("allocation", 400), ("allocation", 3072)):
                self.supervisor.guard["reserve"] = shared.reserve.contract(limit)
                with self.assertRaisesRegex(Refused, "allocation_guard"):
                    shared.allocation_status(self.supervisor, self.record | {"stage": key})
            read.assert_not_called()

    def test_rejects_original_route_or_window_changes(self):
        with patch.object(shared, "reviewed", return_value=(self.plan, None)), \
             patch.object(shared, "checked_status") as checked:
            for field, value in (("observer_entry", "other"), ("entry", "other"), ("registration_sha256", "bad"),
                                 ("allow_metal", False), ("controllers_absent", False), ("models", True),
                                 ("end", START), ("retries", 1)):
                with patch.object(shared.veto, "read", return_value=self.slot | {field: value}), \
                     self.assertRaises(Refused):
                    shared.allocation_status(self.supervisor, self.record)
            checked.assert_not_called()

    def test_original_launch_and_marker_scope_restored_on_failure(self):
        original = shared.veto.pool
        marker = shared.veto.path("allocation", "attempt")

        def launch(stage, pin):
            self.assertEqual((stage, pin), ("allocation", PIN))
            self.assertEqual(shared.veto.path(stage, "attempt"), marker)
            self.assertIs(shared.veto.pool, shared.allocation_status)
            raise Refused("stop")

        with patch.object(shared, "initialize"), patch.object(sys, "argv", ["entry", "--go-allocation", PIN]), \
             patch.object(shared.veto, "run", side_effect=launch), self.assertRaisesRegex(Refused, "stop"):
            shared.main()
        self.assertIs(shared.veto.pool, original)

    def test_shared_entry_cannot_launch_identity_or_measurement(self):
        with patch.object(shared, "initialize"), patch.object(shared.veto, "run") as run:
            for args in (["--go-identity", PIN], ["--go-proof", PIN], ["--worker", "measurement", PIN, "0", "1", "2"]):
                with patch.object(sys, "argv", ["entry", *args]), \
                     self.assertRaisesRegex(Refused, "synthetic_arguments"):
                    shared.main()
            run.assert_not_called()

    def test_synthetic_entry_is_model_and_status_free(self):
        record = dict(stage="synthetic", release=START, registration_sha256=PIN, prior_sha256=None, grant_sha256=None)
        entry, suites = shared.status.ENTRY, shared.status.SUITES
        with patch.object(shared, "protocol", return_value=(self.plan, None)), \
             patch.object(shared.veto, "read", return_value=controls()):
            self.assertEqual(shared.synthetic(record)[1], self.plan)
        for key in ("model", "status_command", "setup", "measurement"):
            with patch.object(shared.veto, "read", return_value=controls() | {key: True}), \
                 self.assertRaisesRegex(Refused, "checks_scope"):
                shared.synthetic(record)
        self.assertEqual((shared.status.ENTRY, shared.status.SUITES), (entry, suites))

    def test_synthetic_success_required_for_both_routes(self):
        with patch.object(shared.status.bridge, "documents", return_value=(controls(), {}, {})), \
             patch.object(shared, "protocol", return_value=(self.plan, None)), \
             patch.object(shared.status, "verify_receipt", side_effect=Refused("receipt")) as check, \
             self.assertRaisesRegex(Refused, "receipt"):
            shared.reviewed(self.slot, BEGIN)
        check.assert_called_once_with(controls(), {}, {}, self.slot["resource_checks"], BEGIN)

    def test_rejects_missing_or_cross_plan_checks(self):
        for field, value in (("resource_checks", {}), ("resource_go", False), ("resource_plan_sha256", "different")):
            with patch.object(shared.status.bridge, "documents", return_value=(controls(), {}, {})), \
                 self.assertRaises(Refused):
                shared.reviewed(self.slot | {field: value}, BEGIN)

    def test_prior_observer_cannot_be_substituted(self):
        plan = dict(id="D18c-D19-observer", suites=shared.SUITES, observer_sha256="other",
                    observer_checks=shared.RECEIPT, files={}, authorized_at_registration=False, promotion=False)
        with patch.object(shared.veto, "read", return_value=plan), patch.object(shared.pilot, "verify") as verify, \
             self.assertRaisesRegex(Refused, "resource_plan"):
            shared.protocol(PIN, BEGIN)
        verify.assert_not_called()
