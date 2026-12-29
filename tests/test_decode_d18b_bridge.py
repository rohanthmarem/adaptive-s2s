from __future__ import annotations

import copy
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from scripts import decode_d18b_bridge as bridge
from scripts.decode_d18_pilot_guard import Refused


class ProofTests(unittest.TestCase):
    def setUp(self):
        self.slot, self.attempt, self.result = bridge.documents(bridge.isolated.ROOT, bridge.ISOLATED)
        self.suites = bridge.read(bridge.continuation.PLAN, bridge.isolated.PLAN_SHA)["suites"]
        self.start = datetime.fromisoformat(self.result["end"]) + timedelta(seconds=1)

    def check(self):
        bridge.evidence(self.slot, self.attempt, self.result, self.suites, bridge.ISOLATED, self.start)

    def reject(self, target, key, values):
        for value in values:
            before = target.copy()
            with self.subTest(key=key, value=value), self.assertRaises(Refused):
                target[key] = value
                self.check()
            target.clear()
            target.update(before)

    def test_actual_pinned_proof(self):
        self.check()
        self.assertEqual(self.result["data"]["tests"], 95)
        self.assertEqual(self.result["guard"]["peak_bytes"], 68_681_728)
        self.assertEqual(self.result["guard"]["departures"][0]["empty"], 2)

    def test_disallow_old_refusal_or_other_result(self):
        for name in bridge.ISOLATED:
            altered = dict(bridge.ISOLATED, **{name: "b" * 64})
            with self.subTest(name=name), self.assertRaises(ValueError):
                bridge.documents(bridge.isolated.ROOT, altered)
        with self.assertRaises(ValueError):
            bridge.documents(bridge.continuation.ROOT, bridge.ISOLATED)

    def test_authorization_and_scope(self):
        for key in ("explicit_go", "cpu_only", "synthetic_only", "controllers_absent", "stop_on_first_failure"):
            self.reject(self.slot, key, [False])
        self.reject(self.slot, "pilot_authorized", [True])
        self.reject(self.slot, "stage", ["measurement"])
        self.reject(self.slot, "attempts", [2])
        self.reject(self.slot, "retries", [1])
        self.reject(self.slot, "continuation_sha256", ["c" * 64])

    def test_suite_substitution_cannot_preserve_total(self):
        suites = dict(self.suites)
        suites["tests.other"] = suites.pop("tests.test_decode_d18b_shutdown")
        self.reject(self.slot, "suites", [suites])
        self.reject(self.slot, "required_checks", [94])
        self.reject(self.result["data"], "tests", [94, 96, True])

    def test_incomplete_and_nonzero_outcomes(self):
        for key in ("skipped", "errors", "failures", "catalog_opens"):
            self.reject(self.result["data"], key, [1, False])
        self.reject(self.result, "passed", [False, 1])
        self.reject(self.result, "step", ["admission"])
        self.reject(self.result, "exit", [75, False])
        self.reject(self.result, "stop", [{"reason": "free_inactive"}])

    def test_cross_attempt_or_forged_supervisor(self):
        self.reject(self.result, "attempt_sha256", ["d" * 64])
        self.reject(self.attempt, "supervisor", [self.result["supervisor"] + 1])
        self.reject(self.attempt, "stage", ["measurement"])
        self.reject(self.attempt, "grant_sha256", ["a" * 64])
        self.reject(self.attempt, "registration_sha256", ["a" * 64])

    def test_unfinished_or_outside_slot(self):
        self.reject(self.result, "end", [self.result["start"], self.slot["deadline"]])
        self.reject(self.slot, "deadline", [self.slot["starts"]["synthetic"]])
        self.start = datetime.fromisoformat(self.result["start"])
        with self.assertRaises(Refused):
            self.check()

    def test_wrong_floors_or_pressure(self):
        for row in (self.result["guard"], self.result["guard"]["preflight"], self.slot):
            self.reject(row, "synthetic_floors", [{"free_inactive_gib": [7.44, 6.5]}])
        for row in (self.result["guard"], self.result["guard"]["preflight"]):
            self.reject(row, "pressure", [2, True])
            self.reject(row, "growth_mib", [0.01, -1])
            self.reject(row, "min_free_swap_mib", [799.999])
            self.reject(row, "swapouts", [row["swapouts"] + 1])
            self.reject(row, "peak_bytes", [0, 512 * 2**20])
            self.reject(row, "samples", [0])
            self.reject(row, "stable_s", [9.99, float("nan")])

    def test_limits_apply_to_distinct_intervals(self):
        guard = self.result["guard"]
        before = guard["preflight"]
        self.reject(before, "min_free_inactive_gib", [7.449])
        self.reject(before, "min_file_backed_gib", [3.999])
        self.reject(guard, "min_free_inactive_gib", [6.499])
        self.reject(guard, "min_file_backed_gib", [3.499])
        before.update(min_free_inactive_gib=7.45, min_file_backed_gib=4.0)
        guard.update(min_free_inactive_gib=6.5, min_file_backed_gib=3.5)
        self.check()

    def test_rebased_or_nonmonotonic_counters(self):
        guard = self.result["guard"]
        before = guard["preflight"]
        self.reject(before, "samples", [guard["samples"]])
        self.reject(before, "peak_bytes", [guard["peak_bytes"] + 1])
        self.reject(guard, "min_free_swap_mib", [before["min_free_swap_mib"] + 1])
        before["initial_swapouts"] = before["swapouts"] = 42
        with self.assertRaises(Refused):
            self.check()

    def test_extra_worker_or_reused_root(self):
        guard = self.result["guard"]
        self.reject(guard, "launches", [0, 2])
        self.reject(guard, "processes", [0, 2])
        self.reject(guard["preflight"], "launches", [1])
        self.reject(guard, "departures", [[], guard["departures"] * 2])
        self.reject(guard["departures"][0], "root", [self.result["supervisor"], 0])

    def test_proof_of_empty_group_and_bounded_teardown(self):
        departure = self.result["guard"]["departures"][0]
        self.reject(departure, "empty", [1])
        self.reject(departure, "polls", [1, 3])
        self.reject(departure, "elapsed_ms", [200, -1, float("inf")])
        for key in ("late", "prior"):
            self.reject(departure, key, [[{"pid": 1}]])

    def test_unexpected_payload_or_missing_cpu(self):
        self.reject(self.result, "operations", [[], self.result["operations"] * 2])
        op = self.result["operations"][0]
        self.reject(op, "received", [1])
        self.reject(op, "cpu_s", [0, -1])
        self.reject(op, "wall_s", [0, 120])

    def test_pin_checks_include_every_suite(self):
        pin = bridge.parse(bridge.PLAN.read_bytes())
        bridge.verify_sources(pin, self.slot)
        path = "tests/test_decode_d18b_shutdown.py"
        self.assertIn(path, pin["files"])
        self.assertIn("tests/test_decode_d18b_bridge.py", pin["files"])
        for path in tuple(pin["files"]):
            if path.startswith("tests/"):
                edited = copy.deepcopy(pin)
                edited["files"][path] = "a" * 64
                with self.subTest(path=path), self.assertRaises(Refused):
                    bridge.verify_sources(edited, self.slot)

    def test_unchanged_measurement_and_refusal(self):
        self.assertIs(bridge.supervisor("measurement"), bridge.continuation.Supervisor)
        self.assertIs(bridge.supervisor("synthetic"), bridge.isolated.SyntheticSupervisor)
        with self.assertRaises(Refused):
            bridge.supervisor("preparation")
        with self.assertRaises(Refused):
            bridge.output("preparation", "preparation", "attempt")
        self.assertEqual(bridge.output("measurement", "synthetic", "result"),
                         bridge.pilot.ROOT / "pilot.synthetic.result.json")
        self.assertNotEqual(bridge.output("synthetic", "synthetic", "result"),
                            bridge.continuation.ROOT / "pilot.synthetic.result.json")
        with self.assertRaises(Refused):
            bridge.pilot.validate_prior(self.result, "synthetic", bridge.ISOLATED["slot"], self.start)

    def test_missing_bridge_checks_cannot_authorize_measurement(self):
        grant = {"bridge_" + key + "_sha256": "d" * 64 for key in bridge.ISOLATED}
        with patch.object(bridge, "documents", side_effect=ValueError("missing")) as inspect:
            with self.assertRaises(ValueError):
                bridge.bridge_proof(grant, {"suites": {}}, self.start)
        inspect.assert_called_once_with(bridge.ROOT, {key: "d" * 64 for key in bridge.ISOLATED})


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.plan = bridge.parse(bridge.PLAN.read_bytes())
        self.extension = bridge.read(bridge.continuation.PLAN, bridge.isolated.PLAN_SHA)
        self.original = bridge.read(
            bridge.continuation.EARLIER, self.extension["files"][str(bridge.continuation.EARLIER)]
        )
        self.result = bridge.documents(bridge.isolated.ROOT, bridge.ISOLATED)[-1]
        self.start = datetime.fromisoformat(self.result["end"]) + timedelta(seconds=5)
        self.slot = bridge.documents(bridge.isolated.ROOT, bridge.ISOLATED)[0]
        self.slot.update(entry=str(bridge.ENTRY), suites=self.plan["suites"],
                         required_checks=sum(self.plan["suites"].values()),
                         continuation_sha256=bridge.isolated.PLAN_SHA)
        self.slot.update({"synthetic_" + k + "_sha256": v for k, v in bridge.ISOLATED.items()})

    def test_reject_each_wrong_receipt_link_before_payload(self):
        bridge.check_slot(self.slot, self.plan)
        for key in ("synthetic_slot_sha256", "synthetic_attempt_sha256", "synthetic_result_sha256",
                    "continuation_sha256"):
            with self.subTest(key=key), self.assertRaises(Refused):
                bridge.check_slot(self.slot | {key: "a" * 64}, self.plan)

    def test_original_verifier_and_refused_slot_still_distinct(self):
        refusal = bridge.read(
            bridge.continuation.ROOT / "pilot.synthetic.result.json",
            self.slot["synthetic_files"][str(bridge.continuation.ROOT / "pilot.synthetic.result.json")],
        )
        self.assertEqual(refusal["exit"], 75)
        self.assertEqual(refusal["stop"]["reason"], "free_inactive")
        self.assertEqual(refusal["guard"]["launches"], 0)
        self.assertNotEqual(refusal["attempt_sha256"], self.result["attempt_sha256"])

    def test_bridge_requires_its_own_checks_and_slot(self):
        for field, value in (("entry", str(bridge.isolated.ENTRY)), ("suites", self.extension["suites"]),
                             ("pilot_authorized", True), ("files", {}), ("guard", {}),
                             ("stage", "measurement"), ("explicit_go", False)):
            with self.subTest(field=field), self.assertRaises(Refused):
                bridge.check_slot(self.slot | {field: value}, self.plan)

    def test_old_status_cannot_authorize_new_pilot(self):
        with self.assertRaisesRegex(Refused, "fresh_status"):
            bridge.measurement(self.original, self.extension, self.start)
        newer = self.original | {"status_checked_at": (self.start + timedelta(seconds=1)).isoformat()}
        with self.assertRaisesRegex(Refused, "fresh_status"):
            bridge.measurement(newer, self.extension, self.start)

    def test_synthetic_floors_cannot_propagate_to_pilot(self):
        candidate = self.original | {"status_checked_at": self.result["end"]}
        bridge.measurement(candidate, self.extension, self.start)
        self.assertEqual(candidate["guard"]["free_inactive_gib"], [9.9, 8.9])
        self.assertEqual(candidate["guard"]["file_backed_gib"], [5.3, 4])
        for field, value in (("synthetic_floors", bridge.isolated.FLOORS),
                             ("guard", candidate["guard"] | bridge.isolated.FLOORS),
                             ("guard_override_keys", [])):
            with self.subTest(field=field), self.assertRaisesRegex(Refused, "workload"):
                bridge.measurement(candidate | {field: value}, self.extension, self.start)

    def test_protect_every_frozen_measurement_field(self):
        candidate = self.original | {"status_checked_at": self.result["end"]}
        for key in self.extension["unchanged_grant_fields"]:
            with self.subTest(key=key), self.assertRaisesRegex(Refused, "workload"):
                bridge.measurement(candidate | {key: "substituted"}, self.extension, self.start)

    def test_preparation_chain_remains_on_original_receipts(self):
        worker = bridge.read(bridge.continuation.ORIGINAL, self.original["registration_sha256"])
        record = dict(self.original, stage="measurement", start=self.start.isoformat())
        with patch.object(bridge.pilot, "path", lambda s, n: bridge.output("measurement", s, n)):
            proof = bridge.pilot.predecessor(worker, record)
        self.assertEqual(proof["windows"], 24)
        self.assertFalse(any(proof["zero"].values()))

    def test_status_after_bridge_and_exact_duration(self):
        begin = datetime.fromisoformat(self.original["release"])
        status = datetime.fromisoformat(self.original["status_checked_at"])
        bridge.setup(self.original, status - timedelta(seconds=1), begin)
        with self.assertRaises(Refused):
            bridge.setup(self.original, status + timedelta(seconds=1), begin)
        with self.assertRaises(Refused):
            bridge.setup(self.original | {"deadline": self.original["release"]}, status, begin)

    def test_setup_keeps_original_floors_and_combined_cap(self):
        guard = self.original["setup_guard"]
        bridge.resources(guard, setup=True)
        invalid = [
            guard | {"peak_bytes": 400 * 2**20},
            guard | {"min_free_inactive_gib": 8.89},
            guard | {"min_file_backed_gib": 3.99},
            guard | {"launches": 1},
            guard | {"synthetic_floors": bridge.isolated.FLOORS},
            guard | {"preflight": guard["preflight"] | {"min_free_inactive_gib": 9.89}},
            guard | {"preflight": guard["preflight"] | {"min_file_backed_gib": 5.29}},
        ]
        for index, row in enumerate(invalid):
            with self.subTest(index=index), self.assertRaises(Refused):
                bridge.resources(row, setup=True)

    def test_reject_missing_inherited_test_or_weakened_lineage(self):
        prior = bridge.documents(bridge.isolated.ROOT, bridge.ISOLATED)[0]
        for key in ("tests/test_decode_d18_cases.json", "tests/test_decode_d18_paced.py",
                    "tests/test_decode_d18b_bridge.py"):
            changed = copy.deepcopy(self.plan)
            del changed["files"][key]
            with self.subTest(key=key), self.assertRaisesRegex(Refused, "test_pins"):
                bridge.verify_sources(changed, prior)
        for key, value in (("result_commit", "a53d115e"), ("slot_commit", "34f1766b"),
                           ("inherited_pins", 143), ("promotion", True), ("isolated", {})):
            with self.subTest(key=key), self.assertRaises(Refused):
                bridge.verify_sources(self.plan | {key: value}, prior)

    def test_old_checks_cannot_substitute_for_new_bridge_result(self):
        grant = {"bridge_" + key + "_sha256": value for key, value in bridge.ISOLATED.items()}
        grant["bridge_sha256"] = "f" * 64
        with self.assertRaisesRegex(Refused, "reused_proof"):
            bridge.bridge_proof(grant, self.plan, self.start)

    def test_prior_invalidated_and_unscored(self):
        receipt = bridge.continuation.OLD / "pilot.measurement.result.json"
        previous = bridge.read(receipt, self.extension["files"][str(receipt)])
        self.assertEqual(previous["stop"]["reason"], "descendant")
        self.assertTrue(previous["invalid_study"])
        self.assertEqual(previous["valid_windows"], 0)
        self.assertEqual(previous["total_credit_ms"], 0)
        self.assertEqual(previous["operations"][0]["received"], 12)
        self.assertFalse(previous["promotion"])
