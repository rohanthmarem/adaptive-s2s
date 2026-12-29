import json
import os
import resource
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from scripts import policy_ami_yeah_continuation as c


def fake_monitor(gib=8, pressure=1, used=20, outs=0, peak=0):
    monitor = object.__new__(c.Monitor)
    stats = SimpleNamespace(free=int(gib * 2**30 / resource.getpagesize()), inactive=0, remaining=[0, 0, 0, outs])
    sample = SimpleNamespace(used=used, pressure=pressure)
    monitor.slot = SimpleNamespace(sample=lambda: sample, memory=SimpleNamespace(stats=stats))
    monitor.record = dict(ok=False, peak_mib=0, minimum_gib=1000, growth_mib=0, samples=0, scans=0)
    usage = SimpleNamespace(resident_bytes=2**20, physical_bytes=2**21, peak_physical_bytes=peak * 2**20)
    monitor.usage = c.Probe(lambda pid: usage, monitor.record)
    monitor.busy = monitor.active = False
    monitor.low = 20
    monitor.initial = 0
    process_peak = sum(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    monitor.cap = 512 if peak >= 512 else max(512, 32 + process_peak / 2**20)
    monitor.end = time.time() + 90
    monitor.policy = {"retired": []}
    monitor.next_scan = float("inf")
    return monitor


def fixture(root):
    inventory = {name: {"exists": False} for name in c.OUTPUTS}
    for name in c.PRIOR:
        path = root / name
        path.write_bytes(name.encode())
        inventory[name] = {"exists": True, "bytes": path.stat().st_size, "sha256": c.floor.digest(path)}
    return {"previous": {"inventory": inventory}, "evaluation_fields": ["n", "valid", "matched"],
            "evaluation": {"offset": [4, 4, 3]}}


def registration():
    return dict(continuation=c.NAME, freeze="science", permit="permit", lineage={"code": "a"},
                sources={"original": "b"}, checks_sha256="c", original_reservation_sha256="d",
                checks_c1_sha256="e")


def packet(root):
    heads, outputs = (root / name for name in c.OUTPUTS)
    heads.write_bytes(b"parameters")
    outputs.write_bytes(b"predictions")
    return {"labels_opened": ["fit", "calibration"], "parameters_sha256": c.floor.digest(heads),
            "predictions_sha256": c.floor.digest(outputs), "evaluation": {"offset": {"n": 4, "valid": 4, "matched": 3}}}


def proof_data():
    return registration() | dict(stage="checks", ok=True, result={"original": 44, "continuation": 14},
                                 pressure=1, growth_mib=0, swapouts=0, minimum_launch_gib=8, active_gib=7,
                                 minimum_gib=7.9, stable_seconds=5.2, peak_mib=90, cap_mib=180,
                                 scans=6, host_states=[{"helpers": 0, "remote_kib": {}}], peak_location=["fake"],
                                 maxima_mib=dict(resident=85, physical=70, peak_physical=80, peak_rss=85, peak_child_rss=5))


class MonitorTests(unittest.TestCase):
    def test_peak_stop_and_receipt_without_real_allocation(self):
        monitor = fake_monitor(peak=512)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stop.json"
            with self.assertRaisesRegex(SystemExit, "memory"), c.capture(path, monitor.record):
                monitor.check()
            saved = json.loads(path.read_bytes())
            self.assertFalse(saved["ok"])
            self.assertEqual(saved["stop"], "memory")
            self.assertGreaterEqual(saved["peak_mib"], 512)
            self.assertEqual(saved["maxima_mib"]["peak_physical"], 512)
            self.assertEqual(saved["maxima_mib"]["resident"], 1)
            self.assertEqual(list(saved["by_operation_mib"].values()), [2])
            self.assertIn("peak_child_rss", saved["maxima_mib"])
            self.assertGreaterEqual(saved["sampled_peak_mib"], 512)
            self.assertTrue(saved["peak_location"])
            with self.assertRaises(FileExistsError), c.capture(path, {}):
                self.fail("reopened failed receipt")
            self.assertEqual(json.loads(path.read_bytes()), saved)

    def test_stack_has_names_without_locals_or_paths(self):
        confidential = "do not serialize me"
        phase, stack = c.location(sys._getframe())
        self.assertTrue(stack)
        self.assertNotIn(confidential, str(stack))
        self.assertTrue(all(Path(module).name == module for module, _, _ in stack))
        self.assertIn(phase, ("checks", "admission"))

    def test_initial_and_active_headroom_and_pressure(self):
        for active, gib in ((False, 7.999), (True, 6.999)):
            monitor = fake_monitor(gib=gib)
            monitor.active = active
            with self.assertRaisesRegex(SystemExit, "headroom"):
                monitor.check()
        monitor = fake_monitor(pressure=2)
        with self.assertRaisesRegex(SystemExit, "pressure"):
            monitor.check()
        monitor.slot.sample().pressure = 1
        with self.assertRaisesRegex(SystemExit, "pressure"):
            monitor.check()

    def test_new_swap_growth_and_swapouts_stop_independently(self):
        for monitor in (fake_monitor(used=20.01), fake_monitor(outs=1)):
            with self.assertRaisesRegex(SystemExit, "swap activity"):
                monitor.check()

    def test_deadline_and_retired_process_stop(self):
        expired = fake_monitor()
        expired.end = time.time() + 1
        with self.assertRaisesRegex(SystemExit, "deadline"):
            expired.check()
        retired = fake_monitor()
        retired.policy["retired"] = [os.getpid()]
        with self.assertRaisesRegex(SystemExit, "retired controller"):
            retired.check()


class CustodyTests(unittest.TestCase):
    def test_prior_file_size_and_bytes_are_separately_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inventory = fixture(root)["previous"]["inventory"]
            c.untouched(root, inventory)
            for name in c.PRIOR:
                path = root / name
                original = path.read_bytes()
                for changed in (original + b"x", b"x" * len(original)):
                    path.write_bytes(changed)
                    with self.assertRaisesRegex(ValueError, "changed original"):
                        c.untouched(root, inventory)
                path.write_bytes(original)

    def test_reject_surviving_artifact_and_broken_link(self):
        for name in c.OUTPUTS:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                inventory = fixture(root)["previous"]["inventory"]
                (root / name).write_bytes(b"sealed")
                with self.assertRaisesRegex(ValueError, "prior output"):
                    c.untouched(root, inventory)
                (root / name).unlink()
                (root / name).symlink_to(root / "missing")
                with self.assertRaisesRegex(ValueError, "prior output"):
                    c.untouched(root, inventory)

    def test_reserve_before_packet_then_keep_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = fixture(root)
            record = registration()

            def save():
                receipt = json.loads((root / c.RESERVATION).read_bytes())
                self.assertEqual(receipt["checks_c1_sha256"], record["checks_c1_sha256"])
                return packet(root)

            result = c.make_packet(root, plan, record, save)
            self.assertEqual(result["labels_opened"], ["fit", "calibration"])
            self.assertEqual(c.floor.digest(root / c.RESERVATION), record["reservation_sha256"])
            self.assertEqual((root / "seal.reservation").read_bytes(), b"seal.reservation")

    def test_interrupted_empty_reservation_is_spent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = fixture(root)
            abort = Mock(side_effect=SystemExit("memory"))
            with self.assertRaisesRegex(SystemExit, "memory"):
                c.make_packet(root, plan, registration(), abort)
            with self.assertRaisesRegex(ValueError, "already reserved"):
                c.make_packet(root, plan, registration(), abort)
            abort.assert_called_once_with()

    def test_refuse_changed_packet_label_scope_or_coverage(self):
        for field, value in (("predictions_sha256", "different"), ("parameters_sha256", "different"),
                             ("labels_opened", ["fit", "calibration", "evaluation"]), ("evaluation", {})):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                plan = fixture(root)
                with self.assertRaises(ValueError):
                    c.make_packet(root, plan, registration(), lambda: packet(root) | {field: value})
                self.assertTrue((root / c.RESERVATION).exists())


class ProofTests(unittest.TestCase):
    def test_valid_synthetic_proof_with_absent_helpers(self):
        c.validate_checks(proof_data(), registration())

    def test_failed_incomplete_or_wrong_stage(self):
        for change in ({"ok": False}, {"stage": "seal"}, {"result": {"original": 44, "continuation": 13}}):
            with self.assertRaisesRegex(ValueError, "missing continuation"):
                c.validate_checks(proof_data() | change, registration())

    def test_changed_lock_rejected(self):
        for field in ("permit", "continuation", "freeze", "lineage", "sources", "checks_sha256", "original_reservation_sha256"):
            with self.assertRaisesRegex(ValueError, "different test"):
                c.validate_checks(proof_data() | {field: "changed"}, registration())

    def test_unsafe_or_incomplete_guard_rejected(self):
        for field, value in (("pressure", 2), ("growth_mib", 0.01), ("swapouts", 1), ("minimum_launch_gib", 7),
                             ("active_gib", 6), ("minimum_gib", 6.99), ("stable_seconds", 4.99),
                             ("peak_mib", 180), ("cap_mib", 181), ("scans", 0), ("host_states", []),
                             ("host_states", [{"remote_kib": {"1": 1}}]), ("guard_refusal", "memory"),
                             ("peak_location", []), ("maxima_mib", {})):
            with self.assertRaisesRegex(ValueError, "invalid test conditions"):
                c.validate_checks(proof_data() | {field: value}, registration())
