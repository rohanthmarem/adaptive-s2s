from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.reasoning_gain_store import Journal, deadline, encode, reserve_seconds


class StoreTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "run"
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

    def test_write_refusal_cannot_publish_a_phantom_journal_block(self):
        from unittest.mock import patch

        journal = self.resume()
        journal.begin(15)
        initial = journal.summary()
        with patch("scripts.reasoning_gain_store.save", side_effect=OSError("refused")):
            self.assertRaises(OSError, journal.put, {"n": 1})
        self.assertEqual(journal.summary(), initial)
        self.assertEqual(self.resume().summary(), initial)

    def test_explicit_utc_wall_budget(self):
        self.assertRaises(ValueError, encode, {"nonfinite": float("nan")})
        self.assertRaises(ValueError, deadline, "2027-01-01T00:00:00")
        self.assertEqual(deadline("1970-01-01T00:00:20Z"), 20)
        self.assertEqual(reserve_seconds(2000, 10000), 1800)
        self.assertEqual(reserve_seconds(100, 11), 11)
        self.assertRaises(ValueError, reserve_seconds, 4, 9)
        self.assertRaises(ValueError, reserve_seconds, 20, 0)


class StageTests(unittest.TestCase):
    def test_custody_envelopes_and_order_are_bound(self):
        from unittest.mock import patch
        from scripts import reasoning_gain_data as data

        with TemporaryDirectory() as tmp, patch.object(data, "ROOT", Path(tmp).resolve()):
            options = [{"id": "a", "options": [[5], [8]]}]
            sealed = data._seal("references", options)
            panel = {"queries": [{"id": "a"}], "seals": {"references": sealed}}
            self.assertEqual(data.unlock(panel, "references"), options)
            self.assertRaises(ValueError, data._seal, "references", list(reversed(options)) + options)
            panel["queries"][0]["id"] = "b"
            self.assertRaises(ValueError, data.unlock, panel, "references")

    def test_replay_registered_on_opaque_ids_before_assignment(self):
        from scripts.reasoning_gain import replay_indices

        rows = [{"cap": 192 if i < 107 else 40, "id": f"{i:04}"} for i in range(178)]
        self.assertEqual(replay_indices(rows), [0, 53, 106, 107, 142, 177])
        rows[1], rows[2] = rows[2], rows[1]
        self.assertRaises(ValueError, replay_indices, rows)

    def test_stage_dispatch_never_admits_transfer_after_a_failed_gate(self):
        from unittest.mock import patch
        from scripts import reasoning_gain as runner
        from scripts.reasoning_gain_store import digest

        with TemporaryDirectory() as tmp, patch.object(runner, "ROOT", Path(tmp).resolve()):
            scope = digest({
                "manifest": "pin", "runtime": "runtime", "stage": "train", "previous": {}, "engine": "cpu",
            })
            journal = Journal(Path(tmp).resolve() / "journal/train", scope, 1)
            journal.begin(14)
            journal.put({"value": 1})
            journal.close("complete", 1, 1)
            proof = {
                "study": "P86", "stage": "train", "runtime": "runtime", "scope": scope,
                "manifest": "pin", "previous": {}, "engine": "cpu", "journal": journal.summary(),
                "passed": False,
            }
            op = {"max_seconds": {"cpu": 50}, "engines": {"mlx": []}}
            with patch.object(runner, "committed", return_value=encode(proof)):
                self.assertRaises(ValueError, runner._prior, "listen", "pin", op, "runtime")
