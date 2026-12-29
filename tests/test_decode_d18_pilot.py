from __future__ import annotations

import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path

from scripts import decode_d18_pilot_guard as guard


ROOT = Path("experiments/decode/d18")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def spec():
    original = json.loads((ROOT / "pilot.controllers.json").read_bytes())
    pairs = {}
    for link in [*original["chain"], original["archive"]]:
        text = "synthetic job " + str(link["pid"])
        link.update(bytes=len(text), sha256=sha(text.encode()))
        pairs[link["pid"]] = (
            link["ppid"], link["pgid"], link.get("state", "S"), 0.0, link["max_rss_kib"], text
        )
    return original, pairs


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.spec, self.rows = spec()
        self.archive = self.spec["archive"]["pid"]
        self.remote = self.spec["chain"][1]["pid"]

    def inspect(self, rows):
        return guard.controllers(self.spec, rows)

    def test_00_absence_and_independent_archive(self):
        self.assertEqual(self.inspect({}), {})
        archive = {self.archive: self.rows[self.archive]}
        self.assertEqual(set(self.inspect(archive)), {self.archive})
        rest = self.rows.copy()
        rest.pop(self.archive)
        self.assertEqual(set(self.inspect(rest)), set(rest))
        self.assertEqual(set(self.inspect(self.rows)), set(self.rows))
        for pid, (_, _, _, _, rss, _) in self.rows.items():
            self.assertEqual(self.inspect(self.rows)[pid], rss)

    def test_01_idle_state_is_controller_specific(self):
        changed = list(self.rows[self.remote])
        changed[2] = "I"
        rows = self.rows | {self.remote: tuple(changed)}
        self.assertEqual(set(self.inspect(rows)), set(rows))
        changed = list(self.rows[self.archive])
        changed[2] = "I"
        with self.assertRaises(guard.Refused):
            self.inspect(self.rows | {self.archive: tuple(changed)})

    def test_02_every_link_and_resource_must_match(self):
        for link in [*self.spec["chain"], self.spec["archive"]]:
            pid = link["pid"]
            row = self.rows[pid]
            for index, value in enumerate((99999, 99999, "R", 0.1, row[4] + 1, row[5][::-1])):
                with self.subTest(pid=pid, index=index), self.assertRaises(guard.Refused):
                    self.inspect(self.rows | {pid: row[:index] + (value,) + row[index + 1:]})
            if pid != self.archive:
                with self.assertRaises(guard.Refused):
                    self.inspect({p: v for p, v in self.rows.items() if p != pid})

    def test_03_unauthorized_work_is_rejected(self):
        for parent, group, name in (
            (self.remote, 5, "python3"), (7, self.rows[self.remote][1], "zsh"),
            (self.archive, 10, "zsh"), (1, 10, "colab-pool run"),
            (1, 10, "python3 -m scripts.run_v6_dummy --launch"), (1, 10, "llama-server --port 9999"),
        ):
            with self.assertRaises(guard.Refused):
                self.inspect({907: (parent, group, "S", 0.0, 512, name)})
        self.assertEqual(self.inspect({907: (1, 10, "S", 0.0, 512, "python3 service.py")}), {})

    def test_04_retired_workers_and_groups_are_not_allowed(self):
        for pid in self.spec["retired_pids"]:
            with self.assertRaises(guard.Refused):
                self.inspect({pid: (1, 1, "S", 0.0, 500, "python")})
        for group in self.spec["retired_groups"]:
            with self.assertRaises(guard.Refused):
                self.inspect({910: (1, group, "S", 0.0, 500, "python")})


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.reading = guard.Sample(10.0, 5.5, 830.0, 410.0, 90, 1, 42)
        self.limit = guard.Budget(3072)

    def test_05_strict_pilot_admission(self):
        for key, value in (
            ("free_inactive_gib", 9.89), ("file_backed_gib", 5.29), ("free_swap_mib", 799.9),
            ("pressure", 2), ("rss_bytes", 3072 * 2**20), ("file_backed_gib", float("nan")),
        ):
            with self.subTest(key=key), self.assertRaises(guard.Refused):
                guard.Budget(3072).observe(replace(self.reading, **{key: value}), active=False)

    def test_06_first_violation_is_terminal(self):
        for key, value in (
            ("free_inactive_gib", 8.89), ("file_backed_gib", 3.99), ("swapouts", 91),
            ("free_swap_mib", 799), ("rss_bytes", 400 * 2**20), ("pressure", 0),
        ):
            limit = guard.Budget(400)
            limit.observe(self.reading, active=False)
            with self.assertRaises(guard.Refused):
                limit.observe(replace(self.reading, **{key: value}), active=True)
            with self.assertRaises(guard.Refused):
                limit.observe(self.reading, active=True)

    def test_07_running_low_not_initial_swap(self):
        self.limit.observe(self.reading, active=False)
        self.limit.observe(replace(self.reading, swap_used_mib=400), active=True)
        with self.assertRaises(guard.Refused):
            self.limit.observe(replace(self.reading, swap_used_mib=401), active=True)

    def test_08_hard_active_floor_and_tree_rss(self):
        self.limit.observe(self.reading, active=False)
        self.limit.observe(replace(self.reading, free_inactive_gib=8.9, file_backed_gib=4), active=True)
        self.assertEqual(self.limit.report["min_file_backed_gib"], 4)
        self.assertEqual(self.limit.report["min_free_inactive_gib"], 8.9)
        self.assertEqual(self.limit.report["growth_mib"], 0)
        with self.assertRaises(guard.Refused):
            self.limit.observe(replace(self.reading, rss_bytes=3073 * 2**20), active=True)
