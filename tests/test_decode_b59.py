from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.decode_d59b import audit, contract, guard, pace, reference
from scripts.reasoning_audio_repair.common import encoded, sha


class ReplicationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.held = dict(study="D59", mode="synthetic", plan="a" * 64, status="hold", error="Rejected",
                         previous=None, limit=256, deadline=45, swap_initial=[0, 745.4375, 1],
                         samples=0, concurrent=0, rss=0, physical=0, combined=0)
        self.before = dict(initial=dict(ram=9394, diskpages=6394, out=12), swap_initial=[4, 810, 1])

    def test_frozen_engine_separate_paths(self):
        for module in (audit, pace, reference):
            self.assertEqual(Path(module.__file__).parent, contract.ROOT / contract.frozen.SOURCE)
            self.assertEqual(module.OUTPUT, contract.OUTPUT)
        self.assertNotEqual(contract.OUTPUT, contract.frozen.OUTPUT)
        self.assertNotEqual(contract.PUBLIC, contract.frozen.RESULT)
        self.assertEqual(contract.protocol(), contract.frozen.protocol() | {"study": "D59B"})

    def test_zero_work_only(self):
        contract.zero_work(self.held, self.held["plan"])
        for change in (dict(grant_ns=1), dict(receipt="f" * 64), dict(samples=1), dict(status="pass"),
                       dict(swap_initial=[0, 810, 1]), dict(plan="0" * 64)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                contract.zero_work(self.held | change, self.held["plan"])

    def test_exact_hold_and_no_other_work(self):
        folder = self.root / "synthetic"
        folder.mkdir()
        digest = contract.save(folder / "guard.json", self.held)
        contract.held_only(self.root, digest, self.held["plan"])
        with self.assertRaises(ValueError):
            contract.held_only(self.root, "0" * 64, self.held["plan"])
        for path in (folder / "receipt.json", folder / "admission.json", self.root / "screen"):
            path.touch()
            with self.assertRaises(ValueError):
                contract.held_only(self.root, digest, self.held["plan"])
            path.unlink()

    def test_no_claim_below_floor_no_second_claim_after_hold(self):
        output, public = self.root / "new", self.root / "aggregate"
        with self.assertRaises(ValueError):
            guard.claim(output, public, "synthetic", {}, self.before | dict(swap_initial=[4, 809.99, 1]))
        self.assertFalse(output.exists())
        guard.claim(output, public, "synthetic", {}, self.before)
        with self.assertRaises(FileExistsError):
            guard.claim(output, public, "synthetic", {}, self.before)

    def test_fresh_inner_sample_compared_to_precondition(self):
        first = self.before["initial"]
        guard.precondition(self.before, 6144, first, [4, 810, 1])
        for change, swap in (({}, [4, 809, 1]), ({}, [5, 810, 1]), ({}, [4, 810, 2]),
                             (dict(out=13), [4, 810, 1]), (dict(ram=9393), [4, 810, 1]),
                             (dict(diskpages=6393), [4, 810, 1])):
            with self.assertRaises(ValueError):
                guard.precondition(self.before, 6144, first | change, swap)

    def test_packet_rejects_unbound_engine(self):
        path = self.root / "packet"
        digest = contract.save(path, guard.envelope(self.held))
        self.assertEqual(guard.packet(path), (self.held, digest))
        for record in (self.held, guard.envelope(self.held) | {"d59_hold_sha256": sha(b"other")}):
            path.write_bytes(encoded(record) + b"\n")
            with self.assertRaises((KeyError, ValueError)):
                guard.packet(path)
