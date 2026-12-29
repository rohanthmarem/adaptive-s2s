from __future__ import annotations

import hashlib
import json
import unittest
from dataclasses import replace
from unittest.mock import Mock

from scripts import decode_d18b_shutdown as shutdown
from scripts.decode_d18_pilot_guard import Refused


class ShutdownTests(unittest.TestCase):
    def setUp(self):
        self.root = 108
        self.child = shutdown.Member(109, self.root, self.root, 3, 700, 31, "a" * 64, "resource_tracker")
        self.orphan = replace(self.child, ppid=1)
        self.journal = {}
        self.clock = 0.0
        self.kernel = Mock()
        self.sample = Mock()

    def wait(self, delay):
        self.clock += delay

    def drain(self, groups, observations, prior=True):
        self.kernel.group.side_effect = groups
        self.kernel.member.side_effect = observations
        history = [self.child] if prior else []
        shutdown.drain(self.root, self.kernel, history, self.sample, self.journal,
                       now=lambda: self.clock, wait=self.wait)

    def test_empty_requires_confirmation(self):
        self.drain([[], []], [], prior=False)
        self.assertEqual(self.kernel.group.call_count, 2)
        self.assertEqual(self.journal["empty"], 2)
        self.assertFalse(self.kernel.member.called)

    def test_pinned_child_gone_after_reparenting(self):
        self.drain([[109], [109], [], []], [self.orphan, replace(self.orphan, state=2)])
        self.assertEqual(self.journal["empty"], 2)
        self.assertEqual(self.journal["late"][0]["pid"], 109)
        self.assertEqual(self.journal["prior"][0]["ppid"], 108)
        self.assertNotIn("born", json.dumps(self.journal))
        self.sample.assert_any_call(700)
        self.assertGreater(self.clock, 0)

    def test_late_tracker_without_prior_witness_fails_even_when_it_exits(self):
        with self.assertRaisesRegex(Refused, "new_member"):
            self.drain([[109], []], [self.orphan], prior=False)
        self.assertEqual(self.journal["late"][0]["pid"], 109)
        self.assertEqual(self.clock, 0)

    def test_unreadable_new_member_is_never_forgiven(self):
        with self.assertRaisesRegex(Refused, "new_member"):
            self.drain([[110], []], [ProcessLookupError()], prior=False)
        self.assertEqual(self.journal["late"][0]["pid"], 110)

    def test_unreadable_known_member_requires_proof_of_exit(self):
        self.drain([[109], [], []], [ProcessLookupError()])
        self.assertEqual(self.journal["empty"], 2)

    def test_unreadable_live_member_stops_immediately(self):
        with self.assertRaisesRegex(Refused, "unreadable"):
            self.drain([[109], [109]], [PermissionError()])
        self.assertEqual(self.clock, 0)

    def test_replacement_or_exec_or_ownership_change_fails(self):
        for delta in (dict(born=32), dict(command_sha256="b" * 64), dict(ppid=440),
                      dict(pgid=440), dict(kind="unknown"), dict(pid=12), dict(state=4)):
            with self.subTest(delta=delta), self.assertRaises(Refused):
                self.drain([[109]], [replace(self.orphan, **delta)])

    def test_new_member_during_drain_stops(self):
        with self.assertRaisesRegex(Refused, "new_member"):
            self.drain([[109], [109, 110]], [self.orphan, self.orphan, replace(self.orphan, pid=110)])
        self.assertEqual(self.journal["late"][-1]["pid"], 110)

    def test_reappearance_after_empty_stops(self):
        with self.assertRaisesRegex(Refused, "new_member"):
            self.drain([[], [109]], [self.orphan])

    def test_leaked_child_hits_time_bound(self):
        with self.assertRaisesRegex(Refused, "drain_timeout"):
            self.drain([[109]] * 100, [self.orphan] * 100)
        self.assertLessEqual(self.clock, 0.201)
        self.assertGreaterEqual(self.sample.call_count, 10)

    def test_guard_failure_is_final(self):
        self.sample.side_effect = Refused("swap")
        with self.assertRaisesRegex(Refused, "swap"):
            self.drain([[109], []], [self.orphan])
        self.assertEqual(self.clock, 0)

    def test_unknown_or_nonchild_preexit_cannot_be_authorized(self):
        for delta in (dict(kind="unknown"), dict(ppid=1), dict(pgid=1), dict(pid=108),
                      dict(command_sha256=""), dict(born=0), dict(rss_bytes=0)):
            with self.subTest(delta=delta), self.assertRaises(Refused):
                shutdown.authorize(self.root, [replace(self.child, **delta)], 109)
        with self.assertRaises(Refused):
            shutdown.authorize(self.root, [self.child], None)
        with self.assertRaises(Refused):
            shutdown.authorize(self.root, [self.child, self.child], 109)

    def test_exact_tracker_handle_and_direct_parent(self):
        self.assertEqual(shutdown.authorize(self.root, [self.child], 109), {109: self.child})
        self.assertEqual(shutdown.authorize(self.root, [], None), {})

    def test_argument_hash_ignores_environment_and_rejects_lookalikes(self):
        args = [b"/test/bin/python", b"-I", b"-S", b"-B", b"-c",
                b"from multiprocessing.resource_tracker import main;main(28)"]
        for last, kind in ((args[-1], "resource_tracker"), (args[-1] + b";extra()", "unknown")):
            vector = b"\0".join([*args[:-1], last])
            raw = b"\x06\0\0\0/bin/python\0\0" + vector + b"\0SECRET=private\0"
            result = shutdown.command(raw)
            self.assertEqual(result, (hashlib.sha256(vector).hexdigest(), kind))
            self.assertNotIn("private", str(result))
        with self.assertRaises(Refused):
            shutdown.command(b"\x06\0\0\0/bin/python\0\0foo\0")

    def test_fails_if_observation_costs_more_than_deadline(self):
        self.sample.side_effect = lambda rss: self.wait(0.210)
        with self.assertRaisesRegex(Refused, "drain_timeout"):
            self.drain([[], []], [])

    def test_corroborate_absence_with_group_existence_check(self):
        self.kernel.prove_gone.side_effect = Refused("group_exists")
        with self.assertRaisesRegex(Refused, "group_exists"):
            self.drain([[], []], [])

    def test_unexpected_worker_in_terminal_group_cannot_be_ignored(self):
        with self.assertRaisesRegex(Refused, "new_member"):
            self.drain([[108]], [replace(self.child, pid=108)])

    def test_no_raw_identity_from_unreadable_command(self):
        with self.assertRaisesRegex(Refused, "unreadable"):
            self.drain([[109], [109]], [PermissionError("private")])
        self.assertNotIn("private", json.dumps(self.journal))

    def test_worker_reports_only_child_handle_after_measurement(self):
        tracker = Mock(_pid=109)
        modules = {"multiprocessing.resource_tracker": Mock(_resource_tracker=tracker)}
        self.assertEqual(shutdown.tracker_pid(modules), 109)
        self.assertIsNone(shutdown.tracker_pid({}))

    def test_prior_identity_only_contains_sanitized_fields(self):
        self.drain([[109], [], []], [self.orphan])
        allowed = {"pid", "ppid", "pgid", "state", "rss_bytes", "command_sha256", "kind"}
        self.assertEqual(set(self.journal["prior"][0]), allowed)
        self.assertEqual(set(self.journal["late"][0]), allowed)

    def test_failure_never_credits_partial_measurement(self):
        receive = Mock()
        departure = shutdown.Departure(108, receive, self.journal)
        departure("window", {"n": 2})
        receive.assert_called_once_with("window", {"n": 2})
        with self.assertRaisesRegex(Refused, "witness"):
            departure("complete", {"windows": 12})
        self.assertNotIn("private", json.dumps(self.journal))

    def test_witness_is_removed_from_score_payload(self):
        receive = Mock()
        departure = shutdown.Departure(108, receive, self.journal)
        packet = {"windows": 12, "departure": {"handle": 109, "children": [shutdown.asdict(self.child)]}}
        departure("complete", packet)
        receive.assert_called_once_with("complete", {"windows": 12})
        self.assertEqual(departure.history, [self.child])

    def test_same_executable_does_not_authorize_another_worker(self):
        receive = Mock()
        departure = shutdown.Departure(108, receive, self.journal)
        with self.assertRaises(Refused):
            departure("complete", {"departure": {"handle": 110, "children": [shutdown.asdict(self.child)]}})
        self.assertEqual(self.journal["prior"][0]["pid"], 109)
        receive.assert_not_called()


class ContinuationTests(unittest.TestCase):
    def test_route_only_current_stage_into_fresh_files(self):
        from scripts import decode_d18b as entry

        self.assertEqual(entry.output("synthetic", "synthetic", "attempt"),
                         entry.ROOT / "pilot.synthetic.attempt.json")
        self.assertEqual(entry.output("measurement", "measurement", "result"),
                         entry.ROOT / "pilot.measurement.result.json")
        self.assertEqual(entry.output("measurement", "synthetic", "result"),
                         entry.OLD / "pilot.synthetic.result.json")
        self.assertEqual(entry.output("measurement", "preparation", "attempt"),
                         entry.OLD / "pilot.preparation.attempt.json")

    def test_wrapped_payload_does_not_change_order_or_values(self):
        from scripts import decode_d18b as entry

        events = []

        def execute(*args, **kwargs):
            events.append((args, kwargs))
            return {"windows": 12}

        def witness():
            events.append("exit")
            return {"children": [], "handle": None}

        result = entry.observed(execute, witness)(1, arm="tap")
        self.assertEqual(events, [((1,), {"arm": "tap"}), "exit"])
        self.assertEqual(result, {"windows": 12, "departure": {"children": [], "handle": None}})

    def test_no_completion_or_replay_on_failure(self):
        from scripts import decode_d18b as entry

        execute = Mock(side_effect=Refused("runtime"))
        witness = Mock()
        with self.assertRaisesRegex(Refused, "runtime"):
            entry.observed(execute, witness)()
        execute.assert_called_once_with()
        witness.assert_not_called()

    def test_no_slot_without_exact_guard_and_suites(self):
        from scripts import decode_d18b as entry

        old = {"guard": {"pressure": 1}, "files": {"prior": "pin"}, "suites": {"original": 9}}
        plan = {"suites": {"original": 9, "new": 1}}
        current = old | {"suites": plan["suites"]}
        entry.synthetic_rules(current, old, plan)
        for delta in (dict(guard={}), dict(files={}), dict(suites={"new": 1})):
            with self.subTest(delta=delta), self.assertRaises(Refused):
                entry.synthetic_rules(current | delta, old, plan)

    def test_unknown_ownership_cannot_hide_in_exit_race(self):
        from scripts import decode_d18b as entry

        self.assertIs(entry.Supervisor, shutdown.Supervisor)
        with self.assertRaises(Refused):
            entry.output("preparation", "preparation", "attempt")

    def test_progress_bar_uses_a_reentrant_thread_lock_before_verification(self):
        import sys
        from unittest.mock import patch
        from scripts import decode_d18b as entry

        module = Mock()
        seen = []

        def runtime(path):
            lock = module.tqdm.set_lock.call_args.args[0]
            with lock, lock:
                self.assertFalse(hasattr(lock, "_semlock"))
                seen.append(path)

        with patch.dict(sys.modules, {"tqdm": module}), patch.object(entry, "original_runtime", runtime):
            entry.runtime("synthetic")
        self.assertEqual(seen, ["synthetic"])

    def test_prior_pid_outside_the_group_blocks_next_worker(self):
        kernel = Mock()
        kernel.group.side_effect = [[], []]
        kernel.prove_retired.side_effect = Refused("still_present")
        history = [shutdown.Member(109, 108, 108, 3, 700, 31, "a" * 64, "resource_tracker")]
        with self.assertRaisesRegex(Refused, "still_present"):
            shutdown.drain(108, kernel, history, Mock(), {}, now=lambda: 0)
        kernel.prove_retired.assert_called_once_with(109)

    def test_live_or_inaccessible_group_does_not_prove_exit(self):
        from unittest.mock import patch

        kernel = object.__new__(shutdown.Kernel)
        with patch.object(shutdown.os, "killpg", side_effect=PermissionError()), self.assertRaises(PermissionError):
            kernel.prove_gone(108)
        with patch.object(shutdown.os, "killpg", return_value=None), self.assertRaises(Refused):
            kernel.prove_gone(108)
        with patch.object(shutdown.os, "killpg", side_effect=ProcessLookupError()) as check:
            kernel.prove_gone(108)
        check.assert_called_once_with(108, 0)

    def test_birth_stamp_and_memory_layout_use_distinct_fields(self):
        import ctypes

        self.assertEqual(shutdown.ProcessInfo.pgid.offset, 100)
        self.assertEqual(shutdown.ProcessInfo.seconds.offset, 120)
        self.assertEqual(shutdown.ProcessInfo.task.offset, 136)
        self.assertEqual(ctypes.sizeof(shutdown.ProcessInfo), 232)


class CollectionTests(unittest.TestCase):
    def collect(self, groups, payload):
        from unittest.mock import patch

        supervisor = object.__new__(shutdown.Supervisor)
        supervisor.guard = {}
        supervisor.last = 0.0
        supervisor.sample = Mock()
        proc = Mock(pid=108, returncode=0)
        kernel = Mock()
        kernel.group.side_effect = groups
        kernel.member.return_value = shutdown.Member(109, 1, 108, 3, 700, 31, "a" * 64, "resource_tracker")
        receive = Mock()
        self.guard = supervisor.guard
        self.proc = proc
        reads = [(json.dumps(["complete", payload]) + "\n").encode(), b""]
        with patch.object(shutdown.selectors, "DefaultSelector") as selector, \
                patch.object(shutdown.os, "read", side_effect=reads), \
                patch.object(shutdown, "Kernel", return_value=kernel):
            selector.return_value.__enter__.return_value.select.return_value = [True]
            supervisor.collect(proc, 17, receive)
        proc.wait.assert_called_once()
        receive.assert_called_once_with("complete", {"windows": 12})
        kernel.prove_gone.assert_called_once_with(108)
        return supervisor.guard["departures"][0]

    def test_completed_worker_reaped_before_zero_proof(self):
        result = self.collect([[], []], {"windows": 12, "departure": {"handle": None, "children": []}})
        self.assertEqual(result["empty"], 2)
        self.assertEqual(result["late"], [])

    def test_unknown_member_after_completed_worker_is_retained_and_rejected(self):
        with self.assertRaisesRegex(Refused, "new_member"):
            self.collect([[109]], {"windows": 12, "departure": {"handle": None, "children": []}})
        self.proc.wait.assert_called_once()
        self.assertEqual(self.guard["departures"][0]["late"][0]["pid"], 109)
