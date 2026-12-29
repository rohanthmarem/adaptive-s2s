from __future__ import annotations

import copy
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock, patch

from scripts import decode_d19_veto as veto
from scripts.decode_d18_pilot_guard import Refused

START = datetime(2026, 12, 29, 20, 0, tzinfo=UTC)
DURATIONS = {"checks": 120, "identity": 120, "allocation": 180}
PLAN = {"suites": {"tests.fixture": 7}}


def stamp(time):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ")


def slot(stage):
    begin = START + timedelta(minutes=5 * list(DURATIONS).index(stage))
    return dict(id="D19-allocator", stage=stage, entry="scripts/decode_d19_veto.py",
                explicit_go=True, controllers_absent=True, models=False, remote_jobs=False,
                allow_metal=stage == "allocation", attempts=1, retries=0, stop_first=True,
                guard=veto.reserve.contract(veto.CAPS[stage]), registration_sha256="f" * 64,
                start=stamp(begin), end=stamp(begin + timedelta(seconds=DURATIONS[stage])),
                prior=None, identity_sha256=None)


def receipt(stage):
    phase = slot(stage)
    since = datetime.fromisoformat(phase["start"])
    guard = dict(reserve=phase["guard"], pressure=1, initial_swapouts=19, swapouts=19, growth_mib=0,
                 min_free_swap_mib=900, min_file_backed_gib=5.6, min_free_inactive_gib=11.1,
                 samples=251, max_interval_s=0.043, launches=0, stable_s=10.03, peak_bytes=1000000,
                 service_checks=[{"admitted": True, "present": False}], archiver=False)
    guard["preflight"] = copy.deepcopy(guard)
    guard["service_checks"].append({"admitted": True, "present": False})
    guard.update(launches=1, samples=261, peak_bytes=2000000, departures=[
        {"root": 155, "prior": [], "late": [], "empty": 2, "polls": 2, "elapsed_ms": 0.1}
    ])
    pins = {"slot": "a" * 64, "attempt": "b" * 64, "result": "c" * 64}
    attempt = dict(stage=stage, supervisor=140, started=stamp(since + timedelta(seconds=1)), slot_sha256=pins["slot"])
    result = dict(**attempt, passed=True, exit=0, guard=guard, operation={"wall_s": 0.12, "cpu_s": 0.10},
                  attempt_sha256=pins["attempt"], end=stamp(since + timedelta(seconds=12)),
                  data=veto.counts(7), rows=[], model_authorized=False)
    if stage == "identity":
        result["data"] = {"runtime": {"versions": {"mlx": "fixture"}}, "core": "fixture/core.so"}
        result["identity_sha256"] = veto.release.digest(result["data"])
    return phase, attempt, result, pins


def chain():
    checks, request, first, a = receipt("checks")
    identity, scan, second, b = receipt("identity")
    identity["prior"] = a
    allocation = slot("allocation")
    allocation.update(prior=b, identity_sha256=second["identity_sha256"], reviewed=True)
    registry = {}
    for stage, records in (("checks", [checks, request, first]), ("identity", [identity, scan, second])):
        for key, data in zip(("slot", "attempt", "result"), records, strict=True):
            registry[veto.path(stage, key)] = data
    return allocation, registry


class GrantTests(unittest.TestCase):
    def test_exact_single_use_utc_duration_and_explicit_permissions(self):
        for kind, seconds in DURATIONS.items():
            record = slot(kind)
            begin, end = veto.window(record, kind)
            self.assertEqual((end - begin).total_seconds(), seconds)
            for key, change in (("attempts", True), ("attempts", 2), ("retries", 1), ("stop_first", False),
                                ("explicit_go", False), ("models", True), ("remote_jobs", True),
                                ("controllers_absent", False), ("allow_metal", kind != "allocation"),
                                ("end", stamp(end + timedelta(seconds=1))), ("start", begin.isoformat()),
                                ("guard", {}), ("entry", "other.py")):
                with self.subTest(kind=kind, key=key), self.assertRaises(Refused):
                    veto.window(record | {key: change}, kind)

    def test_control_counts_and_all_direct_dependencies_are_required_before_launch(self):
        dependencies = {name.replace(".", "/") + ".py" for name in veto.SUITES} | {
            "scripts/decode_d18b_reserve.py", "scripts/decode_d18b_reserved.py", "scripts/decode_d19_release.py",
            "scripts/decode_d19_memory.py", "scripts/decode_d19_veto.py", "scripts/local_gpu.py",
            "experiments/decode/d18b/reserve/proposal.json",
        }
        plan = dict(id="D19-allocator", wall_s=DURATIONS, original_caps_mib=veto.CAPS,
                    profile="D18b-reserve32", models=False, source_only_at_registration=True,
                    files=dict.fromkeys(dependencies, "f" * 64), suites=dict(veto.SUITES))
        self.assertEqual(sum(plan["suites"].values()), 55)
        with patch.object(veto.pilot, "verify") as verify:
            veto.verify_plan(plan)
            for missing in dependencies:
                with self.assertRaisesRegex(Refused, "registration"):
                    veto.verify_plan(plan | {"files": dict.fromkeys(dependencies - {missing}, "a" * 64)})
            for change in ({"models": True}, {"suites": {}}, {"source_only_at_registration": False},
                           {"profile": "other"}, {"original_caps_mib": {}}):
                with self.assertRaisesRegex(Refused, "registration"):
                    veto.verify_plan(plan | change)
            verify.assert_called_once_with(plan["files"])

    def test_grant_cannot_switch_stage_or_output_scope(self):
        with self.assertRaises(Refused):
            veto.window(slot("identity"), "allocation")
        for stage, name in (("other", "result"), ("../checks", "attempt"), ("identity", "../rows")):
            with self.assertRaises(Refused):
                veto.path(stage, name)

    def test_chain_requires_prior_checks_fresh_identity_and_review(self):
        allocation, registry = chain()
        with patch.object(veto, "read", side_effect=lambda path, _: registry[path]):
            received = veto.previous("allocation", allocation, PLAN, datetime.fromisoformat(allocation["start"]))
        self.assertEqual(received, registry[veto.path("identity", "result")]["data"])

    def test_chain_denies_drift_in_denominator_receipts_and_release(self):
        for stage, name, changes in (
            ("checks", "result", {"data": veto.counts(6)}),
            ("checks", "result", {"checks_failed": {}}),
            ("checks", "result", {"model_authorized": True}),
            ("checks", "slot", {"registration_sha256": "0" * 64}),
            ("identity", "result", {"data": {"core": "wrong"}}),
            ("identity", "result", {"attempt_sha256": "wrong"}),
            ("identity", "result", {"exit": 75}),
            ("identity", "attempt", {"stage": "checks"}),
            ("identity", "result", {"end": "2026-12-29T20:11:00Z"}),
        ):
            allocation, registry = chain()
            registry[veto.path(stage, name)].update(changes)
            with patch.object(veto, "read", side_effect=lambda path, _: registry[path]), self.assertRaises(Refused):
                veto.previous("allocation", allocation, PLAN, datetime.fromisoformat(allocation["start"]))

    def test_receipt_approval_and_matching_identity_are_both_required(self):
        allocation, registry = chain()
        with patch.object(veto, "read", side_effect=lambda path, _: registry[path]):
            for key, value in (("reviewed", False), ("identity_sha256", "x" * 64)):
                with self.assertRaises(Refused):
                    veto.previous("allocation", allocation | {key: value}, PLAN,
                                  datetime.fromisoformat(allocation["start"]))

    def test_refuses_earlier_results_with_descendant_or_missing_admission(self):
        for change in (
            lambda r: r["guard"]["departures"][0].update(prior=[{"pid": 99}]),
            lambda r: r["guard"]["departures"][0].update(empty=1),
            lambda r: r["guard"]["service_checks"].pop(),
            lambda r: r["guard"].update(growth_mib=0.1),
            lambda r: r["guard"].update(pressure=2),
            lambda r: r["guard"].update(min_free_swap_mib=831.99),
            lambda r: r["guard"].update(peak_bytes=368 * 2**20),
        ):
            phase, request, result, pins = receipt("identity")
            change(result)
            with self.assertRaises(Refused):
                veto.completed("identity", phase, request, result, pins, START + timedelta(hours=1))

    def test_pool_status_must_confirm_both_accounts(self):
        self.assertEqual(veto.availability(b"MAC : FREE\nvm  \x1b[32mfree\x1b[0m\n", 0),
                         {"mac": "FREE", "vm": "FREE"})
        for value, status in ((b"MAC FREE\nVM FREE", 1), (b"mac FREE\nvm BUSY", 0),
                              (b"mac FREE\nvm UNAUTHENTICATED", 0), (b"mac FREE\nvm NOT FREE", 0),
                              (b"mac FREE", 0), (b"", 0)):
            with self.assertRaises(Refused):
                veto.availability(value, status)

    def test_single_status_invocation_monitors_memory_and_verifies_departure(self):
        supervisor = Mock()
        record = {}
        command = ["colab-pool", "status"]
        proc = Mock(pid=261, args=command, returncode=0)
        proc.poll.return_value = 0
        proc.communicate.side_effect = [veto.subprocess.TimeoutExpired(command, 0.04), (b"MAC FREE\nVM FREE", None)]
        shutdown = veto.reserve.shutdown
        with patch.object(veto.subprocess, "Popen", return_value=proc) as start, \
                patch.object(shutdown, "Kernel"), patch.object(shutdown, "drain") as drain, \
                patch.object(veto.resource, "getrusage", return_value=Mock(ru_maxrss=100)), \
                patch.object(veto.os, "times", return_value=Mock(children_user=0, children_system=0)):
            veto.pool(supervisor, record)
        self.assertEqual(start.call_count, 1)
        self.assertTrue(start.call_args.kwargs["start_new_session"])
        self.assertEqual(supervisor.sample.call_count, 2)
        self.assertEqual(record["availability"], {"mac": "FREE", "vm": "FREE"})
        self.assertEqual(drain.call_args.args[0], proc.pid)
        self.assertEqual(drain.call_args.args[2], [])
        supervisor.admission.assert_called_once()
        proc.kill.assert_not_called()

    def test_status_aborts_without_a_second_invocation(self):
        proc = Mock(pid=261)
        proc.poll.return_value = None
        supervisor = Mock()
        supervisor.sample.side_effect = Refused("pressure")
        with patch.object(veto.subprocess, "Popen", return_value=proc) as start, \
                patch.object(veto.os, "getpgid", return_value=261), patch.object(veto.os, "killpg") as stop, \
                patch.object(veto.os, "times"), self.assertRaisesRegex(Refused, "pressure"):
            veto.pool(supervisor, {})
        self.assertEqual(start.call_count, 1)
        stop.assert_called_once_with(261, veto.signal.SIGKILL)
        proc.wait.assert_called_once_with(timeout=1)
        supervisor.admission.assert_not_called()

    def test_status_failure_cannot_authorize_allocation(self):
        supervisor = Mock()
        record = {}
        with patch.object(veto, "monitored_status", return_value=Mock(stdout=b"busy", returncode=0)):
            with self.assertRaises(Refused):
                veto.pool(supervisor, record)
        supervisor.admission.assert_not_called()
        self.assertIn("status_sha256", record)
        self.assertNotIn("availability", record)

    def test_identity_never_imports_the_allocator(self):
        with patch.object(veto.release, "install") as install, \
                patch.object(veto.release, "identity", return_value={"core": "fixture"}), \
                patch.object(veto.release, "allocate") as allocate:
            self.assertEqual(veto.execute("identity", PLAN, None, {}, self.fail), {"core": "fixture"})
            install.assert_called_once_with({}, allow_core=False)
            allocate.assert_not_called()

    def test_no_allocation_with_missing_reviewed_release(self):
        with patch.object(veto.release, "install"), patch.object(veto.release, "allocate") as allocate:
            with self.assertRaises(Refused):
                veto.execute("allocation", PLAN, None, {}, self.fail)
            allocate.assert_not_called()

    def test_rows_preserved_and_decision_recomputed_independently(self):
        _, _, record, _ = receipt("allocation")
        del record["data"]
        for arm in ("original", "compact", "compact", "original"):
            veto.accept(record, "row", dict(tokens=104, arm=arm, retained=663552, released=0, exact=True,
                                             peak=20000000, cpu_ns=2, wall_ns=3))
        veto.accept(record, "complete", {"data": {"decision": "funded_prefill_only"}})
        with self.assertRaisesRegex(Refused, "decision"):
            veto.conclude(record, PLAN)
        record["data"] = {"decision": "veto", "credits": [0], "first_unfunded_tokens": 104}
        veto.conclude(record, PLAN)
        self.assertEqual(len(record["rows"]), 4)

    def test_no_payload_or_extra_rows_in_checks_and_identity(self):
        for stage in ("checks", "identity"):
            with self.assertRaises(Refused):
                veto.accept({"stage": stage, "rows": []}, "row", {})
        with self.assertRaises(Refused):
            veto.accept({"stage": "allocation", "rows": [{}] * 12}, "row", {})
        with self.assertRaises(Refused):
            veto.accept({"stage": "allocation", "rows": []}, "complete", {"data": {}, "extra": []})
