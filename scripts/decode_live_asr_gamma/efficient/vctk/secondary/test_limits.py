from __future__ import annotations

import math
import unittest
from datetime import UTC, datetime, timedelta
from threading import Event, current_thread
from types import SimpleNamespace
from unittest.mock import patch

from decode_live_asr_gamma.efficient.vctk.secondary import design, limits


def initial(**updates):
    return {
        "samples": 13, "stable_s": 10, "available_gib": 10.6, "min_free_mib": 800,
        "pressure": 1, "growth_mib": 0, "min_file_backed_gib": 5.3,
        "launch_file_backed_gib": 5.3, "initial_swapouts": 700, "swapouts": 700,
    } | updates


def event(**updates):
    return SimpleNamespace(**(
        {"free": 800, "available": 10.6, "pressure": 1, "used": 330, "backed": 5.3, "outs": 700}
        | updates
    ))


def live(*events, record=None):
    pending = iter(events)
    memory = SimpleNamespace(stats=None)

    def next_sample():
        sample = next(pending)
        memory.stats = (sample.backed, sample.outs)
        return sample

    source = SimpleNamespace(
        end=datetime(2026, 12, 27, 20, 55, tzinfo=UTC), remaining=1300, low=330,
        slot=SimpleNamespace(sample=next_sample, memory=memory), record=lambda: record or initial(),
    )
    return limits.LiveGuard(source, lambda values: values)


class LaunchTests(unittest.TestCase):
    def test_only_live_availability_swap_and_slot_change(self):
        previous = {
            "available_gib": 10.6, "launch_file_backed_gib": 5.3, "running_file_backed_gib": 4.0,
            "stable_s": 10, "swap_free_mib": 800, "preflight_growth_mib": 0, "new_swapouts": 0,
            "swap_growth_mib": 8, "max_mib": 2048, "cutoff_margin_mib": 32, "pressure": 1, "nice": 19,
            "requires_separate_slot_authorization": True, "earliest": "2026-12-27T15:00:00+00:00",
        }
        self.assertEqual(limits.live_limits(previous), previous | {
            "available_gib": 8.9, "swap_growth_mib": 0, "earliest": "2026-12-27T20:30:00+00:00",
        })
        self.assertEqual(previous["available_gib"], 10.6)
        self.assertEqual(previous["swap_growth_mib"], 8)
        for key, value in (("pressure", 2), ("max_mib", 2200), ("available_gib", 8.9), ("swap_growth_mib", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                limits.live_limits(previous | {key: value})

    def test_slot_bounds(self):
        first = datetime(2026, 12, 27, 20, 30, tzinfo=UTC)
        full = first + timedelta(minutes=25)
        limits.slot(first, full)
        for start, end in (
            (first - timedelta(seconds=1), full - timedelta(seconds=1)), (first, first),
            (first, full + timedelta(microseconds=1)), (first.replace(tzinfo=None), full),
        ):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                limits.slot(start, end)

    def test_reserve_for_four_workers(self):
        budgets = [287, 287, 288.8531875, 288.8531875]
        self.assertEqual(limits.required_time(budgets), 1171.706375)
        with self.assertRaises(ValueError):
            limits.required_time(budgets[1:])

    def test_retaining_a_marker_prevents_restart(self):
        marker = SimpleNamespace(exists=lambda: True)
        for key in ("ATTEMPT", "SEAL", "FAILURE", "FINISH", "RESULT", "PRIVATE"):
            with self.subTest(key=key), patch.object(design, key, marker), self.assertRaises(FileExistsError):
                design.assert_empty()

    def test_preflight_cannot_use_running_allowances(self):
        for key, value in (
            ("available_gib", 10.599), ("min_file_backed_gib", 5.299), ("stable_s", 9.999),
            ("growth_mib", 0.001), ("min_free_mib", 799.999), ("pressure", 2), ("swapouts", 701),
            ("samples", 0), ("available_gib", math.nan),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                live(record=initial(**{key: value}))

    def test_each_worker_requires_launch_reserve(self):
        conditions = (({"available": 10.599}, "launch_headroom"), ({"backed": 5.299}, "launch_file_backed"))
        for fields, reason in conditions:
            for previous in range(4):
                prior = [event(), event(available=8.9, backed=4)] * previous
                guard = live(*prior, event(**fields))
                for _ in range(previous):
                    guard.require()
                    guard.checkpoint()
                with self.subTest(previous=previous, reason=reason), self.assertRaisesRegex(SystemExit, reason):
                    guard.require()

    def test_fresh_launch_after_lower_usage_samples(self):
        readings = [event(), event(available=8.9, backed=4.0)] * 4
        guard = live(*readings, event(available=9.0, backed=4.1))
        previous = initial()
        for i in range(1, 5):
            guard.require()
            self.assertIsNone(guard.observe(2016 * 2**20 - 1))
            current = guard.record()
            limits.check_sequence(previous, current, i)
            self.assertEqual(current["available_gib"], 8.9)
            self.assertEqual(current["launch_available_gib"], 10.6)
            previous = current
        guard.checkpoint()
        limits.check_final(previous, guard.record())
        with self.assertRaises(RuntimeError):
            guard.require()

    def test_rejects_forged_sequence_and_reset(self):
        guard = live(event(), event(available=9, backed=4.5))
        guard.require()
        guard.checkpoint()
        record = guard.record()
        for invalid in (
            {"launch_sample": 13}, {"launch_sample": record["samples"]}, {"launch_number": 2},
            {"available_gib": 11}, {"min_file_backed_gib": 6}, {"min_free_mib": 801},
            {"launch_available_gib": 10.5}, {"launch_file_backed_gib": 5.2},
            {"initial_swapouts": 10, "swapouts": 10}, {"stable_s": 11},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                limits.check_sequence(initial(), record | invalid, 1)
        with self.assertRaises(ValueError):
            limits.check_final(record, record)
        with self.assertRaises(ValueError):
            limits.check_final(record, record | {"samples": 16, "available_gib": 10})


class SafetyTests(unittest.TestCase):
    def test_initial_swap_low_survives_registration(self):
        with self.assertRaisesRegex(SystemExit, "swap_growth"):
            live(event(used=330.001)).require()

    def test_running_swap_low_survives_between_workers(self):
        guard = live(event(), event(used=300), event(used=300.001))
        guard.require()
        guard.checkpoint()
        with self.assertRaisesRegex(SystemExit, "swap_growth"):
            guard.require()

    def test_live_thresholds_are_fail_closed(self):
        for readings, reason in (
            ({"available": 8.899}, "headroom"), ({"backed": 3.999}, "file_backed"),
            ({"pressure": 0}, "pressure"), ({"pressure": 2}, "pressure"), ({"free": 799.999}, "free_swap"),
            ({"used": 330.0001}, "swap_growth"), ({"outs": 701}, "swapouts"), ({"outs": 1}, "swapouts"),
            ({"available": math.nan}, "invalid_measurement"), ({"used": math.inf}, "invalid_measurement"),
        ):
            with self.subTest(readings=readings):
                guard = live(event(), event(**readings))
                guard.require()
                self.assertEqual(guard.observe(), reason)
                self.assertEqual(guard.observe(), reason)
                with self.assertRaisesRegex(SystemExit, reason):
                    guard.checkpoint()

    def test_memory_and_deadline(self):
        guard = live(event(), event())
        guard.require()
        self.assertEqual(guard.observe(2016 * 2**20), "memory_cap")
        guard = live(event(), event(), event())
        guard.require()
        guard.origin.remaining = 3
        guard.checkpoint()
        guard.origin.remaining = 2.99
        self.assertEqual(guard.observe(), "deadline")

    def test_monitor_remembers_a_transient_stop_during_registration(self):
        caller = current_thread()
        observed = Event()

        def sample():
            if current_thread() is not caller:
                observed.set()
                raise SystemExit("swap_growth")

        with self.assertRaisesRegex(SystemExit, "swap_growth"):
            limits.watched(lambda: self.assertTrue(observed.wait(1)), sample)

    def test_preflight_monitor_blocks_before_or_after_setup(self):
        calls = []
        with self.assertRaisesRegex(SystemExit, "stability"):
            limits.watched(lambda: calls.append(1), lambda: self.exit_guard("stability"))
        self.assertFalse(calls)

        def sample():
            if calls:
                raise SystemExit("headroom")

        with self.assertRaisesRegex(SystemExit, "headroom"):
            limits.watched(lambda: calls.append(1), sample)
        self.assertEqual(calls, [1])

    @staticmethod
    def exit_guard(reason):
        raise SystemExit(reason)


if __name__ == "__main__":
    unittest.main()
