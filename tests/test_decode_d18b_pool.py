from __future__ import annotations

import ctypes as c
import errno
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

from scripts import decode_d18b_pool as pool
from scripts.decode_d18_pilot_guard import Refused

OWNER = 177
ROOT = 2101
CHILD = 2102
GONE = {"errno": errno.ESRCH}
RAW = (
    b"Local Host: fixture\n  Memory: fixture\n  Active compute processes: none\n\nColab GPU Pool:\n"
    b"  mac    | FREE             | synthetic |  12.30 CU (0.00/hr)\n"
    b"  vm     | FREE             | synthetic |   4.07 CU (0.00/hr)\n\nGuidance: fixture\n"
)


def frame(pid):
    return pool.Frame(pid, OWNER if pid == ROOT else ROOT, ROOT, pid * 7, 2, 0, pid * 100, 2)


def event(pid=CHILD):
    groups = [[], []] if pid == ROOT else [[ROOT], [ROOT]]
    return dict(pid=pid, errno=errno.ESRCH, returned=0, expected=c.sizeof(pool.shutdown.ProcessInfo),
                flavor=pool.TASK, bsd=GONE, usage=GONE, pgid=GONE, kill_zero=GONE, groups=groups,
                group_zero=GONE, root_exit=0 if pid == ROOT else None, root_exit_at_read=None, read_ns=1000,
                confirmation_ns=100, charged_bytes=frame(pid).rss, prior=frame(pid)._asdict(), confirmed=True)


def evidence():
    return dict(status_owner=OWNER, status_command=list(pool.COMMAND), status_cli_sha256=pool.CLI_SHA,
                status_sha256="1" * 64, status_checked=True, status_cleanup_errors=[], status_reads=[event()],
                status_exit=0, availability={"mac": "FREE", "vm": "FREE"}, status_cpu_s=0.2, status_wall_s=1.0,
                status_tree={"peak_bytes": 500000, "threads": 4, "processes": 2, "samples": 5},
                status_departure={"prior": [], "late": [], "root": ROOT, "empty": 2, "polls": 2, "verified": True,
                                  "elapsed_ms": 1.5}, setup_guard={"peak_bytes": 1100000})


class EvidenceTests(unittest.TestCase):
    def test_read_captures_errno_and_byte_count_before_other_calls(self):
        kernel = object.__new__(pool.Kernel)

        def short(pid, kind, zombies, output, size):
            self.assertEqual((pid, kind, zombies, size), (CHILD, 2, 0, 232))
            self.assertEqual(c.get_errno(), 0)
            c.set_errno(errno.EPERM)
            return 19

        kernel.info = short
        c.set_errno(errno.ESRCH)
        with self.assertRaises(pool.ReadError) as failed:
            kernel.frame(CHILD)
        self.assertEqual((failed.exception.errno, failed.exception.returned, failed.exception.expected),
                         (errno.EPERM, 19, 232))

    def test_independent_bsd_read_includes_zombies_and_returns_identity(self):
        kernel = object.__new__(pool.Kernel)

        def read(pid, kind, zombies, output, size):
            self.assertEqual((pid, kind, zombies, size), (CHILD, 3, 1, 136))
            info = c.cast(output, c.POINTER(pool.shutdown.ProcessInfo)).contents
            info.pid, info.ppid, info.pgid = pid, ROOT, ROOT
            info.seconds, info.micros, info.state, info.exit = 5, 8, 5, 9
            return size

        kernel.info = read
        self.assertEqual(kernel.frame(CHILD, pool.BSD), pool.Frame(CHILD, ROOT, ROOT, 5000008, 5, 9, 0, 0))

    def test_rusage_v0_reports_cached_resident_bytes_and_both_clocks(self):
        kernel = object.__new__(pool.Kernel)

        def read(pid, kind, output):
            self.assertEqual((pid, kind, c.sizeof(pool.Usage)), (CHILD, 0, 96))
            value = c.cast(output, c.POINTER(pool.Usage)).contents
            value.rss, value.start, value.exit = 7654, 99, 108
            return 0

        kernel.rusage = read
        self.assertEqual(kernel.usage(CHILD), {"rss": 7654, "started": 99, "exited": 108})
        kernel.rusage = Mock(return_value=-1)
        with self.assertRaises(OSError):
            kernel.usage(CHILD)

    def test_root_must_be_reaped_successfully_and_group_absent(self):
        root = event(ROOT)
        self.assertEqual(pool.confirm(root, ROOT, frame(ROOT), OWNER), frame(ROOT).rss)
        for change in ({"root_exit": None}, {"root_exit": -9}, {"root_exit": 1}, {"root_exit_at_read": 9},
                       {"group_zero": None}, {"groups": [[CHILD], []]}):
            with self.assertRaises(Refused):
                pool.confirm(root | change, ROOT, frame(ROOT), OWNER)

    def test_child_only_removed_after_independent_absence_with_known_identity(self):
        sample = event()
        self.assertEqual(pool.confirm(sample, ROOT, frame(CHILD), OWNER), frame(CHILD).rss)
        for prior in (None, frame(ROOT), frame(CHILD)._replace(born=0), frame(CHILD)._replace(parent=900),
                      frame(CHILD)._replace(group=99), frame(CHILD)._replace(rss=0)):
            with self.assertRaisesRegex(Refused, "status_unseen"):
                pool.confirm(sample, ROOT, prior, OWNER)

    def test_cached_terminal_usage_charged_and_nonzero_or_live_exit_refused(self):
        prior = frame(CHILD)
        sample = event() | {"bsd": prior._replace(state=5)._asdict(),
                            "usage": {"started": 130, "exited": 140, "rss": prior.rss + 10}}
        self.assertEqual(pool.confirm(sample, ROOT, prior, OWNER), prior.rss + 10)
        for key, bad in (("state", 2), ("status", 1), ("born", prior.born + 1), ("parent", OWNER),
                         ("pid", CHILD + 8), ("group", 99)):
            with self.assertRaisesRegex(Refused, "status_identity"):
                pool.confirm(sample | {"bsd": sample["bsd"] | {key: bad}}, ROOT, prior, OWNER)
        for key, bad in (("started", 0), ("exited", 0), ("exited", 129), ("rss", -1)):
            with self.assertRaisesRegex(Refused, "status_live"):
                pool.confirm(sample | {"usage": sample["usage"] | {key: bad}}, ROOT, prior, OWNER)

    def test_no_unknown_or_partial_read_is_recovered(self):
        sample = event()
        for change in ({"errno": 0}, {"errno": errno.EPERM}, {"errno": errno.EACCES}, {"errno": errno.EIO},
                       {"returned": 1}, {"expected": 1}, {"flavor": pool.BSD}, {"root_exit": 8},
                       {"pgid": ROOT}, {"kill_zero": None}, {"usage": {"errno": errno.EPERM}},
                       {"bsd": {"errno": errno.EPERM}}, {"pgid": {"errno": errno.EPERM}},
                       {"groups": [[ROOT]]}, {"groups": [[ROOT, CHILD], [ROOT]]},
                       {"groups": [[ROOT], [ROOT, 902]]}, {"groups": [GONE, [ROOT]]}):
            with self.subTest(change=change), self.assertRaises(Refused):
                pool.confirm(sample | change, ROOT, frame(CHILD), OWNER)

    def test_status_requires_both_real_rows_and_all_output_sections(self):
        self.assertEqual(pool.verify_output(RAW, 0), {"mac": "FREE", "vm": "FREE"})
        for raw in (RAW.replace(b"FREE", b"BUSY"), RAW.replace(b"vm ", b"mac "), RAW.replace(b"vm ", b"vm2 "),
                    RAW.split(b"Guidance")[0], RAW.replace(b"12.30", b"unknown"), RAW.split(b"Pool:")[1],
                    RAW.replace(b"Colab GPU Pool:", b"Colab GPU Pool:\n session x"),
                    RAW.replace(b"Memory:", b"Mem:"), b"mac FREE\nvm FREE\n", RAW + b"a" * 65536):
            with self.assertRaises(Refused):
                pool.verify_output(raw, 0)
        with self.assertRaises(Refused):
            pool.verify_output(RAW, 1)

    def test_changed_account_command_or_cli_hash_cannot_pass(self):
        pool.verify(evidence())
        for changed in ({"status_command": ["colab-pool", "run"]}, {"status_cli_sha256": "0" * 64},
                        {"status_checked": False}, {"status_cleanup_errors": [{}]}, {"status_fault": {}},
                        {"status_sha256": None}, {"status_exit": 75}):
            with self.assertRaises(Refused):
                pool.verify(evidence() | changed)

    def test_proof_replays_every_event_and_every_resource_charge(self):
        for change in ({"charged_bytes": 1}, {"confirmed": False}, {"confirmation_ns": 40000001},
                       {"errno": errno.EPERM}, {"kill_zero": None}, {"groups": [[], [CHILD]]}):
            with self.assertRaises(Refused):
                pool.verify(evidence() | {"status_reads": [event() | change]})
        with self.assertRaises(Refused):
            pool.verify(evidence() | {"status_reads": [event(), event()]})
        record = evidence()
        record["status_departure"]["verified"] = False
        with self.assertRaises(Refused):
            pool.verify(record)


class MonitorTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        stack.enter_context(patch.object(pool.os, "getpid", return_value=OWNER))
        for name in ("getpgid", "kill", "killpg"):
            stack.enter_context(patch.object(pool.os, name, side_effect=ProcessLookupError(errno.ESRCH, "absent")))
        stack.enter_context(patch.object(pool, "monotonic_ns", side_effect=[100000, 100300]))
        self.kernel = Mock()
        self.kernel.group.return_value = [ROOT, CHILD]
        self.kernel.frame.side_effect = frame
        self.kernel.usage.return_value = GONE
        self.supervisor = Mock()
        self.process = Mock(pid=ROOT)
        self.process.poll.return_value = None
        self.record = {}
        self.monitor = pool.Monitor(self.supervisor, self.kernel, self.process, self.record)

    def test_active_group_charged_in_full_without_a_second_probe(self):
        self.monitor.observe()
        self.supervisor.sample.assert_called_once_with(peak=frame(CHILD).rss + frame(ROOT).rss)
        self.assertEqual(self.monitor.tree["processes"], 2)
        self.assertEqual(self.monitor.tree["threads"], 4)
        self.kernel.usage.assert_not_called()
        self.assertEqual(self.record["status_reads"], [])

    def test_same_tick_child_departure_logged_once_and_cannot_reappear(self):
        self.monitor.observe()
        gone = pool.ReadError(errno.ESRCH, 0, 232)
        self.kernel.group.side_effect = [[ROOT, CHILD], [ROOT], [ROOT], [ROOT, CHILD]]
        self.kernel.frame.side_effect = [frame(ROOT), gone, gone]
        self.monitor.observe()
        log, = self.record["status_reads"]
        self.assertEqual(log["pid"], CHILD)
        self.assertTrue(log["confirmed"])
        self.assertEqual(log["confirmation_ns"], 300)
        self.assertEqual(log["root_exit"], None)
        self.assertEqual(log["charged_bytes"], frame(CHILD).rss)
        self.supervisor.sample.assert_called_with(peak=frame(ROOT).rss + frame(CHILD).rss)
        with self.assertRaisesRegex(Refused, "status_reused"):
            self.monitor.observe()

    def test_no_prior_observation_needs_independent_terminal_bsd_and_usage_evidence(self):
        self.kernel.frame.side_effect = [frame(ROOT), pool.ReadError(errno.ESRCH, 0, 232),
                                          frame(CHILD)._replace(state=5, rss=0, threads=0)]
        self.kernel.group.side_effect = [[ROOT, CHILD], [ROOT], [ROOT]]
        self.kernel.usage.return_value = {"rss": 400000, "started": 11, "exited": 20}
        self.monitor.observe()
        self.supervisor.sample.assert_called_once_with(peak=frame(ROOT).rss + 400000)
        self.assertEqual(self.record["status_reads"][0]["prior"]["state"], 5)

    def test_vanished_child_without_birth_or_accounting_is_still_refused(self):
        gone = pool.ReadError(errno.ESRCH, 0, 232)
        self.kernel.group.side_effect = [[ROOT, CHILD], [ROOT], [ROOT]]
        self.kernel.frame.side_effect = [frame(ROOT), gone, gone]
        with self.assertRaisesRegex(Refused, "status_unseen"):
            self.monitor.observe()
        self.assertFalse(self.record["status_reads"][0]["confirmed"])

    def test_root_needs_clean_wait_status_and_no_group_or_pid(self):
        self.kernel.group.return_value = [ROOT]
        self.monitor.observe()
        self.kernel.group.side_effect = [[ROOT], [], []]
        self.kernel.frame.side_effect = pool.ReadError(errno.ESRCH, 0, 232)
        self.process.poll.side_effect = [None, 0]
        self.monitor.observe()
        log, = self.record["status_reads"]
        self.assertTrue(log["confirmed"])
        self.assertIsNone(log["root_exit_at_read"])
        self.assertEqual(log["root_exit"], 0)
        self.assertEqual(log["group_zero"], GONE)

    def test_permission_denied_is_logged_and_never_retried_as_success(self):
        self.monitor.observe()
        self.kernel.group.side_effect = [[ROOT, CHILD], [ROOT], [ROOT]]
        self.kernel.frame.side_effect = [frame(ROOT), pool.ReadError(errno.EPERM, 0, 232),
                                          ProcessLookupError(errno.ESRCH, "absent")]
        with self.assertRaisesRegex(Refused, "status_read_error"):
            self.monitor.observe()
        log, = self.record["status_reads"]
        self.assertEqual((log["pid"], log["errno"], log["confirmed"]), (CHILD, errno.EPERM, False))
        self.assertEqual(log["groups"], [[ROOT], [ROOT]])
        self.assertEqual(self.supervisor.sample.call_count, 1)

    def test_group_drift_pid_reuse_and_spurious_duplicates_all_fail(self):
        self.monitor.observe()
        for group, root in (([CHILD], frame(ROOT)), ([ROOT, ROOT], frame(ROOT)),
                            ([ROOT], frame(ROOT)._replace(born=100)), ([ROOT], frame(ROOT)._replace(parent=5)),
                            ([ROOT], frame(ROOT)._replace(group=7)), ([ROOT], frame(ROOT)._replace(rss=0))):
            self.kernel.group.return_value = group
            self.kernel.frame.side_effect = [root]
            with self.assertRaises(Refused):
                self.monitor.observe()


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.kernel = stack.enter_context(patch.object(pool, "Kernel")).return_value
        self.kernel.frame.side_effect = frame
        self.kernel.group.side_effect = [[ROOT], [], []]
        self.spawn = stack.enter_context(patch.object(pool.subprocess, "Popen"))
        self.process = self.spawn.return_value
        self.process.pid = ROOT
        self.process.returncode = 0
        self.process.poll.return_value = 0
        self.process.communicate.return_value = (RAW, None)
        self.signal = stack.enter_context(patch.object(pool.os, "killpg"))
        stack.enter_context(patch.object(pool.os, "getpid", return_value=OWNER))
        stack.enter_context(patch.object(pool.os, "getpgid", return_value=ROOT))
        stack.enter_context(patch.object(pool.os, "times", return_value=Mock(children_user=0, children_system=0)))
        stack.enter_context(patch.object(pool.resource, "getrusage", return_value=Mock(ru_maxrss=250000)))
        self.supervisor = Mock()
        self.record = {}

    def test_exact_command_once_no_shell_no_exposed_output_and_two_empty_polls(self):
        pool.collect(self.supervisor, self.record)
        self.spawn.assert_called_once_with(["colab-pool", "status"], stdin=pool.subprocess.DEVNULL,
                                           stdout=pool.subprocess.PIPE, stderr=pool.subprocess.STDOUT,
                                           start_new_session=True)
        self.assertNotIn("synthetic", str(self.record))
        self.assertEqual(self.record["status_exit"], 0)
        self.assertTrue(self.record["status_departure"]["verified"])
        self.assertEqual(self.record["status_departure"]["empty"], 2)
        self.assertEqual(self.record["status_tree"]["samples"], 3)
        self.assertEqual(self.record["status_tree"]["peak_bytes"], 250000)
        self.assertLessEqual(self.process.communicate.call_args.kwargs["timeout"], 0.04)
        self.kernel.prove_gone.assert_called_once_with(ROOT)
        self.kernel.prove_retired.assert_called_once_with(ROOT)
        self.signal.assert_not_called()

    def test_status_timeout_tick_resamples_without_relaunch(self):
        self.kernel.group.side_effect = [[ROOT], [ROOT], [], []]
        self.process.communicate.side_effect = [pool.subprocess.TimeoutExpired(pool.COMMAND, 0.04), (RAW, None)]
        pool.collect(self.supervisor, self.record)
        self.assertEqual(self.spawn.call_count, 1)
        self.assertEqual(self.record["status_tree"]["samples"], 4)
        self.assertEqual(self.process.communicate.call_count, 2)

    def test_guard_failure_kills_only_owned_group_and_still_drains_with_sticky_guard(self):
        self.process.returncode = -9
        self.process.poll.return_value = None
        self.supervisor.sample.side_effect = Refused("pressure")
        with self.assertRaisesRegex(Refused, "pressure"):
            pool.collect(self.supervisor, self.record)
        self.signal.assert_called_once_with(ROOT, pool.signal.SIGKILL)
        self.process.wait.assert_called_once_with(timeout=1)
        self.process.stdout.close.assert_called_once()
        self.assertEqual(self.record["status_fault"]["reason"], "pressure")
        self.assertEqual(self.record["status_exit"], -9)
        self.assertTrue(self.record["status_departure"]["verified"])
        self.assertEqual([e["step"] for e in self.record["status_cleanup_errors"]], ["memory", "memory"])
        self.assertNotIn("availability", self.record)

    def test_cleanup_error_does_not_mask_primary_failure(self):
        self.process.poll.return_value = None
        self.process.wait.side_effect = pool.subprocess.TimeoutExpired(pool.COMMAND, 1)
        self.kernel.frame.side_effect = OSError(errno.EIO, "failure")
        with self.assertRaises(OSError):
            pool.collect(self.supervisor, self.record)
        self.assertEqual(self.record["status_fault"]["errno"], errno.EIO)
        self.assertEqual(self.record["status_cleanup_errors"][0]["step"], "reap")
        self.assertTrue(self.record["status_departure"]["verified"])
        self.assertEqual(self.spawn.call_count, 1)

    def test_post_exit_sample_failure_vetoes_an_otherwise_valid_reply(self):
        self.supervisor.sample.side_effect = [None, Refused("swap"), None]
        with self.assertRaisesRegex(Refused, "status_cleanup"):
            pool.collect(self.supervisor, self.record)
        self.assertEqual(self.record["status_departure"]["polls"], 2)
        self.assertNotIn("availability", self.record)

    def test_late_member_is_drained_but_invalidates_status(self):
        self.kernel.group.side_effect = [[ROOT], [CHILD], [], []]
        with patch.object(pool, "Event"), self.assertRaisesRegex(Refused, "status_cleanup"):
            pool.collect(self.supervisor, self.record)
        terminal = self.record["status_departure"]
        self.assertEqual((terminal["late"], terminal["empty"], terminal["polls"]), ([[CHILD]], 2, 3))
        self.assertTrue(terminal["verified"])
        self.assertEqual(self.record["status_cleanup_errors"][0]["reason"], "late_member")

    def test_hard_drain_deadline_even_if_a_child_never_leaves(self):
        self.kernel.group.side_effect = None
        self.kernel.group.return_value = [CHILD]
        journal = {"root": ROOT}
        clock = Mock(side_effect=[0.0, 0.01, 0.02, 0.03, 0.2])
        with self.assertRaisesRegex(Refused, "drain_timeout"):
            pool.drain(self.kernel, journal, Mock(), now=clock, pause=Mock())
        self.assertFalse(journal["verified"])
        self.assertEqual(journal["late"], [[CHILD]])

    def test_nonzero_exit_rejects_even_complete_output_after_clean_drain(self):
        self.process.returncode = 3
        self.process.poll.return_value = 3
        with self.assertRaisesRegex(Refused, "pool_status"):
            pool.collect(self.supervisor, self.record)
        self.assertEqual(self.record["status_exit"], 3)
        self.assertTrue(self.record["status_departure"]["verified"])
        self.assertNotIn("availability", self.record)

    def test_executable_pin_mismatch_stops_before_spawn(self):
        self.supervisor.guard = {"launches": 0, "preflight": {}, "reserve": pool.admission.reserve.contract(400)}
        with patch.object(pool.shutil, "which", return_value=None), self.assertRaisesRegex(Refused, "status_path"):
            pool.check(self.supervisor, self.record)
        self.spawn.assert_not_called()

    def test_deadline_failure_never_suppresses_group_cleanup(self):
        with patch.object(pool, "monotonic", side_effect=[0.0, 18.01, 18.02, 18.03]), \
                self.assertRaisesRegex(Refused, "status_timeout"):
            pool.collect(self.supervisor, self.record)
        self.assertTrue(self.record["status_departure"]["verified"])
        self.process.communicate.assert_not_called()
