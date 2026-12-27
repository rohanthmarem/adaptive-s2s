import fcntl
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_direct_headroom import END, START, Headroom, exclusive, released, thresholds, window
from reasoning_direct_native import Monitor, stable


LAUNCH = {
    "ram": 10800, "backing": 6800, "budget": 900, "free_pct": 63,
    "pressure": 1, "out": 817, "swap_mib": 10250,
}
LIVE = LAUNCH | {"ram": 4800, "budget": 800, "free_pct": 34, "backing": 10, "swap_mib": 10258}


class HostLimits(unittest.TestCase):
    def test_exact_window_and_dev_only(self):
        second = timedelta(seconds=1)
        window("dev", START, END)
        for args in [
            ("blind", START, END), ("dev", START - second, END), ("dev", END, END),
            ("dev", START, END + second),
        ]:
            with self.assertRaises(ValueError):
                window(*args)

    def test_launch_floors_are_independent(self):
        thresholds(LAUNCH, LAUNCH, True)
        for key, value in {"ram": 10799, "backing": 6799, "budget": 899, "free_pct": 62}.items():
            with self.subTest(key=key), self.assertRaises((ValueError, RuntimeError)):
                thresholds(LAUNCH, LAUNCH | {key: value}, True)

    def test_running_floors_and_corrupt_samples_fail_closed(self):
        thresholds(LAUNCH, LIVE, False)
        for key, value in {
            "ram": 4799, "budget": 799, "free_pct": 33, "pressure": 2, "out": 818,
            "backing": float("nan"), "swap_mib": 10258.01,
        }.items():
            with self.subTest(key=key), self.assertRaises((ValueError, RuntimeError)):
                thresholds(LAUNCH, LIVE | {key: value}, False)

    def test_ignore_only_own_decoder_and_controller(self):
        own = f"{os.getpid()} 300000 33 python\n876543 1 0 /x/inkling\n"
        exclusive(own, 876543)
        for other in ["1 0 /tmp/llama-server", "1 0 inkling", "122880 1 /usr/bin/Python", "200000 9 ffmpeg"]:
            with self.subTest(other=other), self.assertRaises(ValueError):
                exclusive(own + "876544 " + other, 876543)

    def test_confirm_both_locks_and_pid_absence(self):
        child = Mock(pid=876543)
        child.poll.return_value = -15
        with tempfile.TemporaryDirectory() as tmp, patch("reasoning_direct_headroom.os.kill") as probe:
            paths = [Path(tmp) / f"{k}.lock" for k in ("study", "gpu")]
            for path in paths:
                path.touch()
            with self.assertRaises(RuntimeError):
                released([child], paths)
            probe.assert_called_once_with(child.pid, 0)
            probe.side_effect = ProcessLookupError()
            with paths[1].open("r+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    released([child], paths)
            self.assertEqual(released([child], paths), {"reaped": 1, "locks_verified": 2})
            child.poll.return_value = None
            with self.assertRaises(ValueError):
                released([child], paths)


class MonitorChecks(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)

        def mock(path, **kwargs):
            return stack.enter_context(patch(path, **kwargs))

        self.stats = SimpleNamespace(free=0, inactive=12288 * 2**20 // os.sysconf("SC_PAGE_SIZE"),
                                     purgeable=1 << 30, remaining=[0, 0, 0, 817])
        memory = Mock(stats=self.stats)
        mock("reasoning_direct_native.MacMemory", return_value=memory)
        mock("reasoning_direct_native.time.monotonic", return_value=20)
        self.wait = mock("reasoning_direct_native.time.sleep")
        self.swap = mock("reasoning_direct_native.swap", return_value=(10250, 1000))
        self.pressure = mock("reasoning_direct_native.pressure", return_value=1)
        self.usage = mock("reasoning_direct_native.usage")
        self.sample = mock("reasoning_direct_headroom.host_sample", return_value=LAUNCH)
        self.processes = mock("reasoning_direct_headroom.subprocess.check_output", return_value="")
        self.guard = Monitor(200, Headroom("test"))

    def test_default_guard_still_rejects_original_ceiling(self):
        with patch("inkling_decode.memory_sample", return_value=LAUNCH), self.assertRaises(RuntimeError):
            Monitor(200).check(launching=True)
        self.sample.assert_not_called()

    def test_every_stability_sample_uses_the_launch_floor(self):
        stable(self.guard)
        self.assertEqual(self.sample.call_count, 25)
        self.assertEqual(sum(c.args[0] for c in self.wait.call_args_list), 6)
        self.sample.side_effect = [LAUNCH, LAUNCH | {"budget": 880}]
        with self.assertRaises(ValueError):
            stable(self.guard)

    def test_exact_launch_memory_without_extra_purgeable_pages(self):
        self.stats.inactive = 10800 * 2**20 // os.sysconf("SC_PAGE_SIZE")
        self.guard.check(launching=True)
        self.stats.inactive -= 1
        with self.assertRaises(ValueError):
            self.guard.check(launching=True)

    def test_stability_forbids_swap_growth_despite_runtime_allowance(self):
        self.swap.return_value = (10250.05, 999)
        with self.assertRaises(ValueError):
            stable(self.guard)

    def test_growth_uses_lowest_usage_and_every_tick_checks_swapouts(self):
        self.swap.return_value = (10220, 1030)
        self.guard.check(launching=True)
        self.swap.return_value = (10228.01, 1022)
        with self.assertRaises(ValueError):
            self.guard.check()
        separate = Monitor(200, Headroom("test"))
        self.stats.remaining[3] += 1
        with self.assertRaises(ValueError):
            separate.check()

    def test_fast_checks_exclude_purgeable_and_fail_between_samples(self):
        self.guard.check(launching=True)
        self.stats.inactive = 4799 * 2**20 // os.sysconf("SC_PAGE_SIZE")
        with self.assertRaises(ValueError):
            self.guard.check()
        self.sample.assert_called_once()

    def test_peak_pressure_and_deadline_still_apply(self):
        proc = Mock(pid=876543)
        proc.poll.return_value = None
        self.usage.return_value = SimpleNamespace(
            resident_bytes=10, physical_bytes=9, peak_physical_bytes=12288 * 2**20,
        )
        with self.assertRaises(ValueError):
            self.guard.check(proc)
        self.pressure.return_value = 2
        with self.assertRaises(ValueError):
            Monitor(200, Headroom("test")).check()
        self.pressure.return_value = 1
        with self.assertRaises(ValueError):
            Monitor(21, Headroom("test")).check()
