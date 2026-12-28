import contextlib
import io
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from scripts import policy_requests_mask as mask


def synthetic():
    return [
        {
            "id": f"hidden_{i}",
            "user": f"demo user {i}",
            "facts": "demo facts",
            "reply": "demo answer" if i else None,
        }
        for i in range(mask.RULES["n"])
    ]


class RequestMaskTests(unittest.TestCase):
    def test_digest_before_parse_and_duplicate_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dupe.json"
            raw = b'{"field":1,"field":2}'
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "digest"):
                mask.read_locked(path, "0" * 64)
            with self.assertRaisesRegex(ValueError, "Repeated"):
                mask.read_locked(path, mask.digest(raw))

    def test_rejects_incomplete_panel_unexpected_fields_and_collisions(self):
        for updates in (
            {"answer": "extra"}, {"user": 2}, {"facts": ""}, {"reply": False},
            {"id": "hidden_1"}, {"id": True}, {"id": ""}, {"user": "demo user 1"},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                rows = synthetic()
                rows[2].update(updates)
                mask.schedule(rows)
        with self.assertRaises(ValueError):
            mask.schedule(synthetic()[1:])

    def test_exact_whitespace_is_part_of_identity(self):
        rows = synthetic()
        rows[2]["user"] = rows[1]["user"] + " "
        mask.validate(rows)

    def test_separation_and_no_id_or_order_signal(self):
        rows = synthetic()
        schedule = mask.schedule(rows)
        positions = defaultdict(list)
        for index, row in enumerate(schedule):
            positions[row["id"]].append(index)
        self.assertEqual(len(schedule), 296)
        self.assertEqual(Counter(map(len, positions.values())), {1: 216, 2: 40})
        self.assertEqual({b - a for p in positions.values() if len(p) == 2 for a, b in [p]}, {148})
        changed = [{**r, "id": i} for i, r in enumerate(reversed(rows))]
        self.assertEqual(mask.binding(schedule), mask.binding(mask.schedule(changed)))
        self.assertNotEqual(mask.binding(schedule), mask.binding(list(reversed(schedule))))
        self.assertTrue(all(set(mask.visible(r)) == {"user", "facts", "reply"} for r in schedule))

    def test_rating_schema_includes_indeterminates(self):
        self.assertEqual(
            mask.decode("OD01?11", "demo answer"),
            {
                "heard_move": "offer", "named_option": "both", "supported": "no",
                "completed": "yes", "generic": "unclear", "natural": "yes", "mixed": "yes",
            },
        )
        self.assertEqual(set(mask.decode("???????", "x").values()), {"unclear"})
        self.assertEqual(set(mask.decode("!!!!!!!", None).values()), {"invalid"})

    def test_invalid_required_for_missing_unreadable_and_blank(self):
        for reply in (None, "", " \n"):
            for code in ("AA10010", "!!!!!!!x", "???????", "!!00000"):
                with self.subTest(code=code, reply=reply), self.assertRaises(ValueError):
                    mask.decode(code, reply)
        for code in ("", "XA!!!00", "XA11000!", "ZA11000", "XA12000", "Xx00000"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                mask.decode(code, "demo answer")

    def test_first_judgment_controls_all_counts_and_transitions(self):
        rows = synthetic()
        schedule = mask.schedule(rows)
        codes, seen = [], set()
        for r in schedule:
            code = "OB00011" if r["id"] in seen else "AA10010"
            codes.append(code if r["reply"] else mask.INVALID)
            seen.add(r["id"])
        private, public = mask.ballot(rows, schedule, codes)
        decoded = json.loads(private)
        self.assertEqual(decoded["codes"], codes)
        self.assertEqual([r["id"] for r in decoded["judgments"]], [r["id"] for r in rows])
        self.assertEqual(decoded["judgments"][0]["heard_move"], "invalid")
        self.assertEqual(public["counts"]["heard_move"], {"answer": 255, "invalid": 1})
        self.assertEqual(public["ballot_sha256"], mask.digest(private))
        repeats = public["agreement"]
        expected = 40 - int(sum(r["reply"] is None for r in schedule) == 2)
        self.assertEqual(repeats["exact"], 40 - expected)
        self.assertEqual(repeats["transitions"]["named_option"]["A>B"], expected)
        for field in mask.FIELDS:
            self.assertEqual(sum(public["counts"][field].values()), 256)
            self.assertEqual(sum(repeats["transitions"][field].values()), 40)
        for literal in ("hidden_", "demo user", "demo facts", "demo answer", "AA10010"):
            self.assertNotIn(literal, json.dumps(public))
        for broken in (codes[1:], codes + ["XA00000"]):
            with self.assertRaises(ValueError):
                mask.ballot(rows, schedule, broken)

    def test_write_once_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ignored" / "file"
            mask.write_once(path, b"first")
            with self.assertRaises(FileExistsError):
                mask.write_once(path, b"changed")
            self.assertEqual(path.read_bytes(), b"first")
            self.assertEqual(path.stat().st_mode & 0o077, 0)

    def test_private_join_round_trip_and_public_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "fake.json"
            private, public = root / "ballot.json", root / "counts.json"
            rows = synthetic()
            rows[1]["id"] = 12345
            raw = mask.canonical(rows)
            source.write_bytes(raw)
            sha = mask.digest(raw)
            fake = {
                "file": str(source),
                "sha256": sha,
                "destination": {"private": str(private), "public": str(public)},
            }
            with patch.dict(mask.RULES, fake):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    mask.run("ingest", sha, None)
                receipt = json.loads(output.getvalue())
                self.assertEqual(receipt["source"], sha)
                self.assertNotIn("demo", output.getvalue())
                order = receipt["displays"]
                for op, key, expected in (("ingest", "bad", None), ("view", sha, "bad"), ("seal", sha, None)):
                    with self.assertRaises(ValueError):
                        mask.run(op, key, expected)
                self.assertFalse(private.exists())
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    mask.run("view", sha, order)
                items = [json.loads(line) for line in output.getvalue().splitlines()]
                self.assertEqual(len(items), 296)
                self.assertTrue(all(set(r) == {"facts", "user", "reply"} for r in items))
                ratings = " ".join("XA00010" if r["reply"] else mask.INVALID for r in items)
                output = io.StringIO()
                with patch("sys.stdin", io.StringIO(ratings)), contextlib.redirect_stdout(output):
                    mask.run("seal", sha, order)
                self.assertEqual(json.loads(output.getvalue()), json.loads(public.read_bytes()))
                result = json.loads(private.read_bytes())
                self.assertEqual(result["judgments"][1]["id"], 12345)
                self.assertEqual(result["binding"], receipt)
                self.assertEqual(len(result["judgments"]), 256)
                with patch("sys.stdin", io.StringIO(ratings)), self.assertRaises(ValueError):
                    mask.run("seal", sha, order)
