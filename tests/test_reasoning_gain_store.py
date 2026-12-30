from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.reasoning_gain_store import Journal, deadline, encode, reserve_seconds


class StoreTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "run"
        self.binding = "b" * 64

    def resume(self):
        return Journal(self.root, self.binding, 3)

    def test_partial_resume_and_immutable_prefix(self):
        journal = self.resume()
        journal.begin(40)
        journal.put({"data": [1, 2]})
        journal.close("partial", 4, 12)
        fresh = self.resume()
        self.assertEqual(fresh.count, 1)
        self.assertEqual(fresh.seconds, 4)
        self.assertEqual(fresh.read(0), {"data": [1, 2]})
        self.assertRaises(ValueError, Journal, self.root, "f" * 64, 3)
        fresh.begin(10)
        fresh.put({"data": 3})
        fresh.put({"data": 4})
        self.assertRaises(ValueError, fresh.put, {})
        fresh.close("complete", 7, 9)
        final = self.resume()
        self.assertEqual(final.seconds, 11)
        self.assertEqual(final.head, fresh.head)
        self.assertRaises(ValueError, final.begin, 4)

    def test_interruption_charged_in_full(self):
        journal = self.resume()
        journal.begin(16)
        journal.put({"ok": True})
        recovering = self.resume()
        self.assertEqual(recovering.seconds, 16)
        recovering.begin(30)
        recovering.close("failed", 7, 3)
        self.assertEqual(self.resume().seconds, 23)
        self.assertRaises(ValueError, self.resume().begin, 12)

    def test_tampering_missing_and_duplicate_events_fail_closed(self):
        journal = self.resume()
        journal.begin(15)
        journal.put({"n": 1})
        journal.close("partial", 4, 3)
        path = sorted(self.root.glob("*.json"))[1]
        original = path.read_bytes()
        path.write_bytes(original.replace(b'"n":1', b'"n":2'))
        self.assertRaises(ValueError, self.resume)
        path.write_bytes(original)
        other = self.root / "other.json"
        other.write_bytes(original)
        self.assertRaises(ValueError, self.resume)
        other.unlink()
        path.unlink()
        self.assertRaises(ValueError, self.resume)

    def test_explicit_utc_wall_budget(self):
        self.assertRaises(ValueError, encode, {"nonfinite": float("nan")})
        self.assertRaises(ValueError, deadline, "2027-01-01T00:00:00")
        self.assertEqual(deadline("1970-01-01T00:00:20Z"), 20)
        self.assertEqual(reserve_seconds(2000, 10000), 1800)
        self.assertEqual(reserve_seconds(100, 11), 11)
        self.assertRaises(ValueError, reserve_seconds, 4, 9)
        self.assertRaises(ValueError, reserve_seconds, 20, 0)
