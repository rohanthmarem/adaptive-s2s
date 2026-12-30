from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.decode_d55 import pin, protocol, read, save
from scripts.decode_d55.guard import admitted, bounds
from scripts.decode_d55.receipts import Journal, recover


class Guards(TestCase):
    def test_requested_preflight_and_active_floor(self):
        settings = protocol()["limits"]
        for stage in ("block1", "block2", "block3", "block4"):
            self.assertEqual(bounds(stage), dict(mib=6144, seconds=246))
        with self.assertRaises(ValueError):
            bounds("block5")
        initial = dict(ram=9394, diskpages=6394, out=51)
        swap = [53, 810, 1]
        self.assertTrue(admitted(initial, swap, initial, swap, settings, 6144, True))
        active = dict(ram=3750, diskpages=2580, out=51)
        self.assertTrue(admitted(initial, swap, active, swap, settings, 6144, False))
        for altered in ([54, 810, 1], [53, 809, 1], [53, 810, 2]):
            self.assertFalse(admitted(initial, swap, initial, altered, settings, 6144, True))
        for field in ("ram", "diskpages", "out"):
            for reading, admission in ((initial, True), (active, False)):
                after = reading | {field: reading[field] - 1}
                self.assertFalse(admitted(initial, swap, after, swap, settings, 6144, admission))

    def test_only_partial_progress_after_interruption(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            journal = Journal(root, "block1", "a" * 64, "b" * 64)
            journal.start(0, "stock")
            completed = dict(slot=0, arm="stock", cpu=99)
            journal.finish(completed)
            journal.start(0, "shadow")
            partial = recover(root, "block1", "a" * 64, "b" * 64, [(0, "stock"), (0, "shadow")])
            self.assertEqual(partial["rows"], [completed])
            self.assertEqual(partial["pending"], 1)
            self.assertEqual(partial["head"], journal.head)
            with self.assertRaises(ValueError):
                recover(root, "block1", "a" * 64, "c" * 64, [(0, "stock"), (0, "shadow")])

    def test_wrong_arm_and_broken_link(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            journal = Journal(root, "block1", "a" * 64, "b" * 64)
            journal.start(0, "stock")
            with self.assertRaises(ValueError):
                journal.finish(dict(slot=0, arm="shadow"))
            journal.finish(dict(slot=0, arm="stock"))
            path = root / "event-00.json"
            data = read(path)
            path.unlink()
            save(path, data | {"extra": pin(data)})
            with self.assertRaises(ValueError):
                recover(root, "block1", "a" * 64, "b" * 64, [(0, "stock")])

    def test_exclusive_receipt(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "owned.json"
            save(path, {"a": 1})
            with self.assertRaises(FileExistsError):
                save(path, {"a": 2})
            self.assertEqual(read(path), {"a": 1})
