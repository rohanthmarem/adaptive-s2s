from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import decode_d18_supervision as supervisor
from scripts.decode_d18_pilot_guard import Refused


class SupervisionTests(unittest.TestCase):
    def setUp(self):
        self.proc = SimpleNamespace(pid=111, poll=Mock(return_value=None))
        self.tree = SimpleNamespace(group=Mock(return_value=[111, 112]), task=Mock(return_value=(1110, 3)))

    def test_00_combined_group_not_root_alone(self):
        self.assertEqual(supervisor.group_memory(self.proc, self.tree), (2220, 6, 2))
        self.tree.task.side_effect = PermissionError()
        with self.assertRaises(PermissionError):
            supervisor.group_memory(self.proc, self.tree)

    def test_01_exited_during_read(self):
        self.tree.task.side_effect = PermissionError()
        self.proc.poll.return_value = 0
        self.assertEqual(supervisor.group_memory(self.proc, self.tree), (0, 0, 0))

    def test_02_missing_root_fail_closed(self):
        self.tree.group.return_value = [112]
        with self.assertRaises(Refused):
            supervisor.group_memory(self.proc, self.tree)

    def test_03_transient_finished_child(self):
        self.tree.task.side_effect = [(201, 1), ProcessLookupError()]
        with patch.object(supervisor.os, "getpgid", side_effect=ProcessLookupError):
            self.assertEqual(supervisor.group_memory(self.proc, self.tree), (201, 1, 1))

    def test_04_protocol_flushes_complete_records_only(self):
        seen = []
        parser = supervisor.Records(lambda k, v: seen.append((k, v)))
        parser.feed(b'["part", {"n": ')
        self.assertFalse(seen)
        parser.feed(b'1}]\n["complete", {"a": 1}]\n')
        parser.finish()
        self.assertEqual(seen, [("part", {"n": 1}), ("complete", {"a": 1})])
        with self.assertRaises(Refused):
            parser.feed(b'["more", {}]\n')

    def test_05_incomplete_missing_or_duplicate_return(self):
        for raw in (b"", b"[", b'["part", {}]\n', b'["complete", {}]\n["complete", {}]\n'):
            parser = supervisor.Records(lambda *args: None)
            with self.subTest(raw=raw), self.assertRaises(Refused):
                parser.feed(raw)
                parser.finish()
