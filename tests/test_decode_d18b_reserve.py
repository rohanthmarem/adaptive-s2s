from __future__ import annotations

import copy
import hashlib
import math
import unittest
from dataclasses import replace
from unittest.mock import patch

from scripts import decode_d18b_reserve as reserve
from scripts.decode_d18_pilot_guard import Refused, Sample, controllers


def link(pid, parent, group, command, cap):
    return dict(pid=pid, ppid=parent, pgid=group, bytes=len(command.encode()),
                sha256=hashlib.sha256(command.encode()).hexdigest(), max_rss_kib=cap)


def fake_spec():
    return {
        "archive": link(1310, 1, 1310, "fixture-archive", 102399) | {"state": "Ss"},
        "chain": [link(321, 101, 321, "remote", 512), link(322, 321, 321, "subjob", 128)],
        "retired_groups": [12], "retired_pids": [9], "state_first_character": ["S", "I"],
    }


def archive(rss=104880, cpu=0.0):
    return {1310: (1, 1310, "Ss", cpu, rss, "fixture-archive")}


def sample(active=False, cap=3072):
    return Sample(8.93125 if active else 9.93125, 4.03125 if active else 5.33125, 832,
                  10.0, 23, 1, (cap - 32) * 2**20 - 1)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.spec = fake_spec()
        original = patch.object(reserve, "original", side_effect=fake_spec)
        original.start()
        self.addCleanup(original.stop)

    def test_stock_cap_is_unchanged_and_new_limit_is_strict(self):
        for rss in (102399, 102400, 104848, 104880, 131071):
            rows = archive(rss)
            if rss <= 102399:
                self.assertEqual(controllers(self.spec, rows), {1310: rss})
            else:
                with self.assertRaisesRegex(Refused, "controller_rss"):
                    controllers(self.spec, rows)
            journal = {}
            reserve.admit(self.spec, rows, journal)
            self.assertEqual(journal["service_checks"][0]["rss_kib"], rss)
            self.assertTrue(journal["archiver"])
            self.assertEqual(self.spec, fake_spec())
        for rss in (0, 131072):
            journal = {}
            with self.assertRaisesRegex(Refused, "controller_rss"):
                reserve.admit(self.spec, archive(rss), journal)
            record = journal["service_checks"][0]
            self.assertEqual(record["rss_kib"], rss)
            self.assertEqual(record["reason"], "controller_rss")
            self.assertFalse(record["admitted"])

    def test_no_service_is_allowed_and_does_not_raise_the_worker_cap(self):
        journal = {}
        reserve.admit(self.spec, {}, journal)
        self.assertFalse(journal["archiver"])
        self.assertEqual(reserve.ReserveBudget(3072).cap_mib, 3040)

    def test_every_nonzero_cpu_observation_still_vetoes(self):
        for cpu in (0.1, 0.001, -0.1, math.nan):
            with self.assertRaisesRegex(Refused, "activity"):
                reserve.admit(self.spec, archive(cpu=cpu), {})

    def test_exact_pid_parent_group_state_and_command_only(self):
        for index, changed in ((0, 2), (1, 1311), (2, "S"), (2, "Is"), (5, "fixture-archivf")):
            fields = list(archive()[1310])
            fields[index] = changed
            journal = {}
            with self.assertRaises(Refused):
                reserve.admit(self.spec, {1310: tuple(fields)}, journal)
            self.assertNotIn("fixture", str(journal))
            if index in (0, 1, 5):
                self.assertNotIn("rss_kib", journal["service_checks"][0])
        with self.assertRaisesRegex(Refused, "extra_member"):
            reserve.admit(self.spec, {1800: archive()[1310]}, {})

    def test_identity_or_unrelated_spec_changes_cannot_expand_policy(self):
        for key in ("archive", "chain", "retired_groups", "state_first_character"):
            spec = fake_spec()
            spec[key] = {}
            with self.assertRaisesRegex(Refused, "controller_pin"):
                reserve.admit(spec, {}, {})

    def test_child_group_retired_and_other_workers_still_rejected(self):
        for pid, parent, group, command in (
            (55, 1310, 55, "child"), (55, 1, 1310, "sibling"),
            (9, 1, 1, "retired"), (11, 1, 12, "retired"),
            (55, 1, 55, "python -m scripts.run_v6_x"),
            (55, 1, 55, "llama-server"), (55, 1, 55, "colab-pool run"),
        ):
            with self.assertRaises(Refused):
                reserve.admit(self.spec, archive() | {pid: (parent, group, "S", 0, 200, command)}, {})

    def test_even_exact_remote_controllers_must_be_absent(self):
        remote = {321: (101, 321, "S", 0, 300, "remote")}
        with self.assertRaisesRegex(Refused, "partial_chain"):
            reserve.admit(self.spec, remote, {})
        remote[322] = (321, 321, "S", 0, 90, "subjob")
        with self.assertRaisesRegex(Refused, "remote_present"):
            reserve.admit(self.spec, remote, {})

    def test_controller_rss_identifies_the_rejected_member_without_argv(self):
        rows = archive() | {321: (101, 321, "S", 0, 300, "remote"), 322: (321, 321, "S", 0, 129, "subjob")}
        journal = {}
        with self.assertRaisesRegex(Refused, "controller_rss"):
            reserve.admit(self.spec, rows, journal)
        result = journal["service_checks"][0]["out_of_range"]
        self.assertEqual([(item["pid"], item["rss_kib"], item["max_rss_kib"]) for item in result],
                         [(322, 129, 128)])
        self.assertNotIn("subjob", str(journal))

    def test_audit_retains_each_admission_and_sanitizes_identity_failure(self):
        journal = {}
        reserve.admit(self.spec, archive(), journal)
        first = journal.copy()
        drift = {1310: (1, 1310, "Ss", 0, 120000, "unknown")}
        with self.assertRaisesRegex(Refused, "link"):
            reserve.admit(self.spec, drift, journal)
        self.assertEqual(len(first["service_checks"]), 1)
        self.assertEqual(len(journal["service_checks"]), 2)
        self.assertNotIn("unknown", str(journal))
        self.assertFalse(journal["service_checks"][-1]["verified"])


class ReserveTests(unittest.TestCase):
    def test_every_stage_fully_funds_the_reserved_service_limit(self):
        for original in (400, 512, 3072):
            current = reserve.ReserveBudget(original)
            self.assertEqual(current.cap_mib, original - 32)
            self.assertEqual((original * 1024 + 102399) - (current.cap_mib * 1024 + 131071), 4096)
            current.observe(sample(cap=original), active=False)
            current.observe(sample(True, original), active=True)
            with self.assertRaisesRegex(Refused, "rss"):
                current.observe(replace(sample(True, original), rss_bytes=current.cap_mib * 2**20), active=True)
        with self.assertRaisesRegex(Refused, "original_cap"):
            reserve.ReserveBudget(3040)

    def test_both_stages_charge_the_full_reserve_on_every_floor(self):
        for active in (False, True):
            row = sample(active)
            for key in ("free_inactive_gib", "file_backed_gib", "free_swap_mib"):
                budget = reserve.ReserveBudget(3072)
                changed = replace(row, **{key: math.nextafter(getattr(row, key), 0)})
                with self.assertRaisesRegex(Refused, "reserve_"):
                    budget.observe(changed, active=active)
                with self.assertRaisesRegex(Refused, "previous_failure"):
                    budget.observe(row, active=active)

    def test_running_low_swap_growth_and_pressure_remain_hard_stops(self):
        for field, value in (("pressure", 2), ("swapouts", 24), ("swap_used_mib", 9.01),
                             ("rss_bytes", 0), ("file_backed_gib", math.inf)):
            budget = reserve.ReserveBudget(3072)
            budget.observe(sample(), active=False)
            budget.observe(replace(sample(True), swap_used_mib=9), active=True)
            with self.assertRaises(Refused):
                budget.observe(replace(sample(True), **({"swap_used_mib": 9} | {field: value})), active=True)

    @staticmethod
    def record():
        budget = reserve.ReserveBudget(512)
        budget.observe(sample(cap=512), active=False)
        guard = budget.report
        guard.update(launches=0, stable_s=10.1, max_interval_s=0.043)
        with patch.object(reserve, "original", side_effect=fake_spec):
            reserve.admit(fake_spec(), archive(), guard)
            guard["preflight"] = guard.copy()
            reserve.admit(fake_spec(), archive(105000), guard)
        budget.observe(sample(True, 512), active=True)
        guard.update(launches=1, departures=[dict(empty=2, polls=2, root=52, elapsed_ms=0.1)])
        return guard

    def test_receipt_requires_all_floors_both_admissions_and_two_empty_observations(self):
        good = self.record()
        reserve.verify(good, 512, launches=1)
        for mutate in (
            lambda r: r["service_checks"].pop(),
            lambda r: r["service_checks"][-1].update(cpu_percent=0.1),
            lambda r: r["service_checks"][-1].update(rss_kib=131072),
            lambda r: r["departures"][0].update(empty=1),
            lambda r: r.update(min_free_swap_mib=831.9),
            lambda r: r["preflight"].update(min_file_backed_gib=5.31),
            lambda r: r.update(peak_bytes=480 * 2**20),
            lambda r: r.update(swapouts=24),
            lambda r: r.update(growth_mib=0.1),
        ):
            record = copy.deepcopy(good)
            mutate(record)
            with self.assertRaises(Refused):
                reserve.verify(record, 512, launches=1)
