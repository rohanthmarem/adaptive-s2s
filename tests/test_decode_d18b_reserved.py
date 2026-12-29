from __future__ import annotations

import copy
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import decode_d18b_reserved as entry
from scripts.decode_d18_pilot_guard import Refused


def schedule():
    return dict(entry="scripts/decode_d18b_reserved.py", profile_sha256=entry.PROFILE_SHA,
                prior_refusal_sha256=entry.REFUSAL_SHA, binding_sha256=entry.BINDING_SHA,
                explicit_go=True, cpu_only=True, controllers_absent=True, promotion=False,
                attempts=1, retries=0, prior_pairs_reused=0, worker_limit_seconds=480,
                reserve_setup=entry.reserve.contract(400), reserve_measurement=entry.reserve.contract(3072),
                reserve_checks={"slot": "a" * 64, "attempt": "b" * 64, "result": "c" * 64},
                setup="2026-12-29T20:00:00Z", measurement_latest="2026-12-29T20:03:00Z",
                host_reserved_until="2026-12-29T20:12:00Z")


def grant():
    return schedule() | dict(setup_checked_at="2026-12-29T20:00:01Z", status_checked_at="2026-12-29T20:00:18Z",
                             release="2026-12-29T20:00:30Z", deadline="2026-12-29T20:08:30Z",
                             setup_guard={"peak_bytes": 2000}, status_exit=0, status_cpu_s=0.1, status_wall_s=1.0,
                             status_tree={"peak_bytes": 1500, "threads": 2, "processes": 1, "samples": 6},
                             status_departure={"prior": [], "late": [], "polls": 2, "empty": 2, "elapsed_ms": 1.2},
                             availability={"mac": "FREE", "vm": "FREE"})


class ReserveSlotTests(unittest.TestCase):
    def test_no_write_to_any_prior_result_or_nonmeasurement_path(self):
        for name in ("attempt", "result"):
            new = entry.output("measurement", name)
            self.assertEqual(new.parent, entry.ROOT)
            self.assertNotEqual(new, entry.bound.output("measurement", "measurement", name))
            for key in ("preparation", "synthetic"):
                self.assertEqual(entry.output(key, name), entry.pilot.ROOT / f"pilot.{key}.{name}.json")
        with self.assertRaises(Refused):
            entry.output("measurement", "slot")

    def test_requires_original_denominator_budget_and_preserved_refusal(self):
        entry.design(schedule())
        for key, value in (
            ("entry", "scripts/decode_d18b_bound.py"), ("profile_sha256", "f" * 64),
            ("binding_sha256", "f" * 64), ("prior_refusal_sha256", "0" * 64),
            ("explicit_go", False), ("cpu_only", False), ("controllers_absent", False),
            ("promotion", True), ("prior_pairs_reused", 1), ("retries", 1), ("attempts", 2),
            ("attempts", True), ("retries", False), ("prior_pairs_reused", False),
            ("worker_limit_seconds", 479), ("reserve_setup", entry.reserve.contract(512)),
            ("reserve_measurement", entry.reserve.contract(400)),
        ):
            with self.subTest(field=key), self.assertRaisesRegex(Refused, "reserve_schedule"):
                entry.design(schedule() | {key: value})

    def test_short_window_and_invalid_stage_order_cannot_launch(self):
        for key, value in (("setup", "2026-12-29T20:03:00Z"), ("host_reserved_until", "2026-12-29T20:10:59Z")):
            with self.assertRaisesRegex(Refused, "reserve_window"):
                entry.design(schedule() | {key: value})

        with self.assertRaisesRegex(Refused, "reserve_utc"):
            entry.design(schedule() | {"setup": "2026-12-29T20:00:00"})

    def test_status_memory_uses_same_guard_without_changing_model_counts(self):
        supervisor = Mock()
        supervisor.guard = {"launches": 0, "reserve": entry.reserve.contract(400), "preflight": {}, "threads": 0,
                            "processes": 0}
        process = object()
        record = {}

        def check(status, data):
            self.assertIs(data, record)
            status.sample(process)
            status.sample(peak=1700)
            status.sample(peak=1700)
            status.admission()

        with patch.object(entry.checks, "pool", side_effect=check) as pool, \
                patch.object(entry.reserve.shutdown.baseline, "group_memory", return_value=(1500, 2, 1)) as group, \
                patch.object(entry.reserve, "verify") as verify:
            entry.check_status(supervisor, record)
            group.assert_called_once_with(process, supervisor.kernel)
            self.assertEqual(record["status_tree"], {"samples": 3, "peak_bytes": 1700, "processes": 1, "threads": 2})
            self.assertEqual([args.kwargs for args in supervisor.sample.call_args_list],
                             [{"peak": 1500}, {"peak": 1700}, {"peak": 1700}, {}])
            self.assertEqual([supervisor.guard[k] for k in ("launches", "threads", "processes")], [0, 0, 0])
            supervisor.admission.assert_called_once()
            verify.assert_called_once_with(supervisor.guard, 400, launches=0)
            with self.assertRaisesRegex(Refused, "setup_phase"):
                entry.check_status(supervisor, record)
            self.assertEqual(pool.call_count, 1)

    def test_setup_rejects_missing_preflight_or_wrong_budget_before_status(self):
        with patch.object(entry.checks, "pool") as pool:
            for guard in ({"launches": 1}, {"launches": 0},
                          {"launches": 0, "preflight": {}, "reserve": entry.reserve.contract(512)}):
                with self.assertRaisesRegex(Refused, "setup_phase"):
                    entry.check_status(SimpleNamespace(guard=guard), {})
            pool.assert_not_called()

    def test_status_tree_evidence_and_free_accounts_are_both_required(self):
        entry.verify_status(grant())
        for change in (
            lambda g: g["availability"].update(vm="BUSY"),
            lambda g: g.update(status_exit=1),
            lambda g: g.update(status_wall_s=18.01),
            lambda g: g["status_tree"].update(samples=2),
            lambda g: g["status_tree"].update(peak_bytes=2001),
            lambda g: g["status_departure"].update(empty=1),
            lambda g: g["status_departure"].update(late=[1]),
            lambda g: g["status_departure"].update(elapsed_ms=200),
        ):
            record = grant()
            change(record)
            with self.assertRaisesRegex(Refused, "setup_status"):
                entry.verify_status(record)

    def test_checked_profile_does_not_substitute_for_fresh_setup(self):
        spec = schedule()
        slot = grant()
        started = datetime.fromisoformat(slot["release"])
        with patch.object(entry, "scheduled", side_effect=entry.design), \
                patch.object(entry.reserve, "verify") as verify:
            entry.bind(spec, slot, started)
            verify.assert_called_once_with(slot["setup_guard"], 400, launches=0)
            verify.side_effect = Refused("reserve_swap")
            with self.assertRaisesRegex(Refused, "reserve_swap"):
                entry.bind(spec, slot, started)

    def test_switched_limits_or_earlier_status_do_not_pass(self):
        original = grant()
        started = datetime.fromisoformat(original["release"])
        with patch.object(entry, "scheduled", side_effect=entry.design), \
                patch.object(entry.reserve, "verify") as verify:
            for key, value in (("reserve_setup", {}), ("reserve_checks", {}), ("reserve_measurement", {}),
                               ("prior_pairs_reused", 1), ("status_checked_at", "2026-12-29T19:59:59Z"),
                               ("setup_checked_at", "2026-12-29T20:00:20Z"),
                               ("deadline", "2026-12-29T20:08:31Z")):
                with self.subTest(field=key), self.assertRaises(Refused):
                    entry.bind(schedule(), original | {key: value}, started)
            verify.assert_not_called()

    def test_original_measurement_receipt_chain_is_required_first(self):
        record = {"stage": "measurement", "start": "2026-12-29T20:00:31Z"}
        with patch.object(entry.bound, "registered", side_effect=Refused("binding")) as pinned, \
                patch.object(entry, "bind") as admission:
            with self.assertRaisesRegex(Refused, "binding"):
                entry.registered(record)
            pinned.assert_called_once_with(record)
            admission.assert_not_called()
            with self.assertRaisesRegex(Refused, "reserved_measurement"):
                entry.registered({"stage": "preparation"})

    def test_checks_need_same_launcher_guard_and_complete_suite(self):
        spec = schedule()
        pins = spec["reserve_checks"]
        plan = {
            "profile": entry.reserve.PROFILE, "id": entry.checks.STUDY,
            "suites": dict(entry.checks.SUITES), "wall_s": entry.checks.WALL,
            "original_caps_mib": entry.checks.CAPS, "models": False, "source_only_at_registration": True,
            "files": {str(entry.ROOT / "proposal.json"): entry.PROFILE_SHA,
                      str(entry.ENTRY): "1" * 64, "scripts/decode_d18b_reserve.py": "2" * 64,
                      "scripts/decode_d19_memory.py": "3" * 64, "scripts/decode_d19_release.py": "4" * 64,
                      "scripts/decode_d19_veto.py": "5" * 64, "scripts/local_gpu.py": "6" * 64,
                      **{name.replace(".", "/") + ".py": "7" * 64 for name in entry.checks.SUITES}},
        }
        before = datetime.fromisoformat(spec["setup"])
        with patch.object(entry.checks, "completed") as complete, patch.object(entry.pilot, "verify") as verify:
            for change in (None, "count", "source", "profile"):
                candidate = copy.deepcopy(plan)
                if change == "count":
                    candidate["suites"]["tests.test_decode_d18b_reserve"] -= 1
                elif change == "source":
                    del candidate["files"][str(entry.ENTRY)]
                elif change == "profile":
                    candidate["profile"] = "different"
                counts = entry.checks.counts(sum(entry.checks.SUITES.values()))
                reads = [{"registration_sha256": "a" * 64}, {}, {"data": counts}, candidate]
                with patch.object(entry.checks, "read", side_effect=reads):
                    if change is None:
                        entry.proof(pins, before)
                    else:
                        with self.assertRaises(Refused):
                            entry.proof(pins, before)
            self.assertEqual(complete.call_count, 4)
            verify.assert_called_once_with(plan["files"])

    def test_only_the_stock_scoring_path_can_supply_results(self):
        replay = object.__new__(entry.Replay)
        supervisor = SimpleNamespace(guard={"launches": 4})
        original = {"windows": 24, "promotion": False}
        score = Mock(return_value=original)
        with patch.object(entry.pilot.Study, "run", score), patch.object(entry.reserve, "verify") as verify:
            self.assertIs(replay.run(supervisor, "measurement"), original)
            score.assert_called_once_with(supervisor, "measurement")
            verify.assert_called_once_with(supervisor.guard, 3072, launches=4)
            verify.side_effect = Refused("departure")
            with self.assertRaisesRegex(Refused, "departure"):
                replay.run(supervisor, "measurement")
