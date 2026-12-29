from __future__ import annotations

import copy
import hashlib
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import decode_d18b_status as trial
from scripts.decode_d18_pilot_guard import Refused
from tests.test_decode_d18b_pool import evidence
from tests.test_decode_d18b_reserved import schedule as earlier


START = datetime(2026, 12, 29, 19, 0, tzinfo=UTC)
PINS = {"slot": "a" * 64, "attempt": "b" * 64, "result": "c" * 64}


def slot():
    return dict(entry=str(trial.ENTRY), suites=trial.SUITES, stage="synthetic", explicit_go=True,
                controllers_absent=True, stop_first=True, model=False, status_command=False, setup=False,
                measurement=False, attempts=1, retries=0, limits=trial.reserve.contract(512),
                start=trial.stamp(START), deadline=trial.stamp(START + timedelta(seconds=120)))


def receipt():
    spec = slot()
    attempt = dict(stage="synthetic", start=trial.stamp(START + timedelta(seconds=1)), release=spec["start"],
                   registration_sha256=PINS["slot"], prior_sha256=None, grant_sha256=None)
    guard = {"departures": [{"prior": [], "late": [], "polls": 2}]}
    result = dict(**attempt, passed=True, exit=0, step="payload", attempt_sha256=PINS["attempt"], guard=guard,
                  end=trial.stamp(START + timedelta(seconds=13)), operations=[{"received": 0, "cpu_s": 0.1, "wall_s": 0.1}],
                  data={"tests": 37, "errors": 0, "skipped": 0, "failures": 0, "catalog_opens": 0})
    return spec, attempt, result


def schedule():
    return earlier() | dict(status_entry=str(trial.ENTRY), status_refusal_sha256=trial.FAILURE_SHA,
                            account_status="synchronous_group_observer", status_go=True, measurement_go=True,
                            status_result_root=str(trial.ROOT), latest_deadline="2026-12-29T20:11:00Z",
                            status_checks=PINS, status_plan_sha256="1" * 64)


class StatusSlotTests(unittest.TestCase):
    def test_no_current_path_collides_with_any_previous_attempt_or_grant(self):
        for stage in ("synthetic", "measurement"):
            for kind in ("attempt", "result"):
                self.assertEqual(trial.output(stage, stage, kind).parent, trial.ROOT)
                self.assertNotEqual(trial.output(stage, stage, kind), trial.base.output(stage, kind))
                self.assertEqual(trial.output("measurement", "preparation", kind),
                                 trial.base.output("preparation", kind))
        self.assertEqual(trial.output("measurement", "synthetic", "result").parent, trial.pilot.ROOT)
        with self.assertRaises(Refused):
            trial.output("preparation", "measurement", "attempt")
        self.assertNotEqual(trial.GRANT.parent, trial.base.ROOT)

    def test_only_one_synthetic_worker_in_exact_slot_with_reserve(self):
        self.assertEqual(sum(trial.SUITES.values()), 37)
        self.assertEqual(trial.synthetic(slot()), START)
        for key, value in (
            ("explicit_go", False), ("stop_first", False), ("model", True), ("status_command", True),
            ("setup", True), ("measurement", True), ("attempts", True), ("retries", 1),
            ("controllers_absent", False), ("stage", "measurement"), ("suites", {}),
            ("limits", trial.reserve.contract(400)), ("deadline", trial.stamp(START + timedelta(seconds=121))),
        ):
            with self.subTest(key=key), self.assertRaises(Refused):
                trial.synthetic(slot() | {key: value})

    def test_receipt_link_exact_counts_and_departure_required_before_setup(self):
        spec, request, result = receipt()
        before = START + timedelta(minutes=3)
        with patch.object(trial.reserve, "verify") as verify:
            trial.verify_receipt(spec, request, result, PINS, before)
            verify.assert_called_once_with(result["guard"], 512, launches=1)
            for change in (
                lambda r: r.update(passed=False), lambda r: r.update(checks_failed={}),
                lambda r: r["data"].update(tests=36), lambda r: r["data"].update(skipped=1),
                lambda r: r.update(attempt_sha256="0" * 64), lambda r: r.update(end=trial.stamp(before)),
                lambda r: r["guard"]["departures"][0].update(prior=[{"pid": 888}]),
                lambda r: r["operations"][0].update(cpu_s=0),
            ):
                candidate = copy.deepcopy(result)
                change(candidate)
                with self.assertRaises(Refused):
                    trial.verify_receipt(spec, request, candidate, PINS, before)
            verify.side_effect = Refused("pressure")
            with self.assertRaisesRegex(Refused, "pressure"):
                trial.verify_receipt(spec, request, result, PINS, before)

    def test_synthetic_registration_never_enters_setup_or_status(self):
        record = dict(stage="synthetic", registration_sha256=PINS["slot"], release=slot()["start"],
                      grant_sha256=None, prior_sha256=None)
        request = slot() | {"status_plan_sha256": "1" * 64}
        plan = {"files": {}}
        with patch.object(trial, "read", return_value=request), \
                patch.object(trial, "protocol", return_value=(plan, {}, START)), \
                patch.object(trial, "setup") as setup, patch.object(trial.pool, "check") as check:
            self.assertEqual(trial.registered(record), (request, plan, None, None, None))
            for change in ({"grant_sha256": "x"}, {"prior_sha256": "y"}, {"release": "earlier"}):
                with self.assertRaises(Refused):
                    trial.registered(record | change)
            setup.assert_not_called()
            check.assert_not_called()

    def test_schedule_must_preserve_refusal_service_limits_and_comparison(self):
        previous = earlier() | {"order": ["A", "B"], "setup_idle_helpers": {"cpu_pct": 0}}
        current = previous | schedule()
        begin, latest = trial.timing(current, previous)
        self.assertEqual((latest - begin).total_seconds(), 180)
        for key, value in (
            ("order", []), ("setup_idle_helpers", {}), ("status_refusal_sha256", "x"),
            ("measurement_go", False), ("status_result_root", str(trial.base.ROOT)), ("status_go", False),
            ("status_entry", "other"), ("account_status", "unchecked"), ("latest_deadline", current["setup"]),
            ("reserve_measurement", {}), ("prior_pairs_reused", 1),
        ):
            with self.subTest(key=key), self.assertRaises(Refused):
                trial.timing(current | {key: value}, previous)

    def test_previous_registration_is_still_checked_before_additional_status_evidence(self):
        data = dict(stage="measurement", start=trial.stamp(START))
        with patch.object(trial.base.bound, "registered", side_effect=Refused("old")) as prior, \
                patch.object(trial, "schedule") as new:
            with self.assertRaisesRegex(Refused, "old"):
                trial.registered(data)
            prior.assert_called_once_with(data)
            new.assert_not_called()

    def test_only_expected_idle_helpers_or_absence_during_setup(self):
        rule = dict(pid_ppid_pgid=[[222, 201, 212]], bytes=7, sha256=hashlib.sha256(b"fixture").hexdigest(),
                    cpu_pct=0, states=["S", "I"], max_rss_kib_exclusive=102400)
        spec = {"setup_idle_helpers": rule}
        original = (201, 212, "Ss", 0.0, 102399, "fixture")
        with patch.object(trial.reserve, "processes") as rows:
            rows.return_value = {}
            self.assertEqual(trial.helpers(spec), {})
            rows.return_value = {222: original}
            self.assertEqual(trial.helpers(spec), {"222": 102399})
            for i, replacement in enumerate((199, 201, "R", 0.1, 102400, "changed")):
                altered = list(original)
                altered[i] = replacement
                rows.return_value = {222: tuple(altered)}
                with self.assertRaises(Refused):
                    trial.helpers(spec)

    def test_grant_preserves_original_measurement_window_and_requires_strict_setup_verifiers(self):
        prior = {"files": {"pinned.py": "a" * 64}, "safety": {"tts": False}}
        extension = {"unchanged_grant_fields": ["safety"]}
        now = START + timedelta(hours=1, seconds=24)
        spec = schedule()
        with patch.object(trial.bridge, "measurement") as workload, patch.object(trial.bridge, "setup") as guard, \
                patch.object(trial.base, "bind") as bind:
            grant = trial.issue(spec, evidence(), prior, extension, START, now)
            self.assertEqual(grant["files"], prior["files"])
            self.assertEqual(grant["safety"], prior["safety"])
            first = datetime.fromisoformat(grant["release"])
            self.assertEqual((datetime.fromisoformat(grant["deadline"]) - first).total_seconds(), 480)
            workload.assert_called_once_with(grant, extension, first)
            guard.assert_called_once_with(grant, START, first)
            bind.assert_called_once_with(spec, grant, first)
            with self.assertRaisesRegex(Refused, "status_proof"):
                trial.issue(spec, evidence() | {"status_fault": {}}, prior, extension, START, now)

    def test_status_fault_writes_only_the_refusal_and_never_issues_a_grant(self):
        owner = Mock(guard={"pressure": 1})
        now = datetime.now(UTC)
        with patch.object(Path, "exists", return_value=False), \
                patch.object(trial, "schedule", return_value=(schedule(), now - timedelta(minutes=1),
                                                             now + timedelta(minutes=1))), \
                patch.object(trial, "workload", return_value=({}, {}, START)), \
                patch.object(trial.reserve, "Supervisor", return_value=owner), \
                patch.object(trial.reserve, "original"), patch.object(trial, "helpers", return_value={}), \
                patch.object(trial.pool, "check", side_effect=Refused("status_read_error")), \
                patch.object(trial, "issue") as issue, patch.object(trial, "save", return_value="a" * 64) as save, \
                patch("builtins.print"):
            self.assertEqual(trial.setup("b" * 64), 75)
            self.assertEqual(save.call_count, 1)
            path, record = save.call_args.args
            self.assertEqual(path, trial.REFUSAL)
            self.assertEqual(record["measurement_launches"], 0)
            self.assertEqual(record["stop"]["reason"], "status_read_error")
            issue.assert_not_called()

    def test_existing_refusal_or_grant_prevents_any_reentry(self):
        for path in (trial.REFUSAL, trial.GRANT, trial.output("measurement", "measurement", "attempt"),
                     trial.output("measurement", "measurement", "result")):
            with patch.object(Path, "exists", lambda p: p == path), patch.object(trial, "schedule") as enter, \
                    self.assertRaisesRegex(Refused, "spent"):
                trial.setup("c" * 64)
            enter.assert_not_called()
