import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import policy_spokenwoz as p87
from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_link as run
from scripts import policy_spokenwoz_link_audit as audit
from scripts import policy_spokenwoz_link_steps as steps


def fixture(place="East", initial="I want dinner", fill=True):
    def ask(text, key, area, food):
        return {
            "text": text, "dialog_act": {"Restaurant-Request": [[key, "?"]]} if key else {},
            "metadata": {"restaurant": {"semi": {"area": area, "food": food}}},
        }

    def answer(text, key=None, value=None):
        return {"text": text, "metadata": {}, "dialog_act": {"Restaurant-Inform": [[key, value]]} if key else {}}

    return {"log": [
        answer(initial), ask("Which area?", "Area", "", ""),
        answer("The " + place, "Area", place), ask("Any cuisine?", "Food", place, ""),
        answer("Italian", "Food", "Italian") if fill else answer("Let me think"),
        ask("Thanks", None, place, "Italian" if fill else ""),
    ]}


class Fake:
    def __init__(self, env):
        self.env = env

    def vector(self, text):
        rng = np.random.default_rng(int(data.digest(text.encode())[:8], 16))
        return "ok", rng.normal(size=(len(data.words(text)), 384)).astype("<f2")

    def admit(self, cell):
        return "ok"


class StageTests(unittest.TestCase):
    def test_training_supervision_uses_absolute_source_not_latest_match(self):
        record = fixture()
        report, cells, _ = audit.enumerate_cells([record])
        proof, rows, counts = steps.target_table([record], cells, lambda: None)
        self.assertEqual(proof, report)
        self.assertEqual((counts["rows"], counts["null"]), (8, 3))
        retained = next(i for i, c in enumerate(cells) if len(c.memory) == 3 and c.query == "Which area?")
        self.assertIn((retained, 2, 1, 1), rows)
        acquired = next(i for i, c in enumerate(cells) if len(c.memory) == 3 and c.query == "Any cuisine?")
        self.assertIn((acquired, 3, 0, 1), rows)
        cell = cells[acquired]
        for bad in ((4, 5), (0, 2), (99,), (-1,), None, (True,)):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                steps.localize(cell, bad)
        self.assertEqual(steps.localize(cell, ()), (0, 0, 0))

    def test_unresolved_positive_never_becomes_a_null_label(self):
        record = fixture()
        record["log"][2]["text"] = "please repeat"
        _, cells, _ = audit.enumerate_cells([record])
        _, rows, counts = steps.target_table([record], cells, lambda: None)
        self.assertEqual(counts["unresolved"], 3)
        self.assertEqual(sum(row[1] == 0 for row in rows), 3)
        record = fixture(fill=False)
        _, cells, _ = audit.enumerate_cells([record])
        _, rows, counts = steps.target_table([record], cells, lambda: None)
        self.assertEqual(counts["null"], 3)
        self.assertEqual(len(rows), 4)

    def test_chunk_seals_stop_reordering_and_partial_payloads(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp).resolve()
            bound = "a" * 64
            chain = steps.Series(folder, bound, lambda: None)
            chain.append({"batch": 1}, b"vectors")
            chain.append({"batch": 2}, b"values")
            replay = steps.Series(folder, bound, lambda: None)
            self.assertEqual(replay.digest, chain.digest)
            self.assertEqual(replay.payload(1), b"values")
            with self.assertRaises(ValueError):
                steps.Series(folder, "b" * 64, lambda: None)
            second = sorted(folder.iterdir())[1]
            second.write_bytes(second.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                steps.Series(folder, bound, lambda: None)

    def test_any_unreadable_completed_question_invalidates_its_entire_memory_only(self):
        class Missing(Fake):
            def vector(self, text):
                return ("alignment", None) if text == "Any cuisine?" else super().vector(text)

        _, packet, _ = audit.enumerate_cells([fixture()])
        layout = steps.Layout(packet)
        with tempfile.TemporaryDirectory() as temp:
            series = steps.Series(Path(temp).resolve(), "a" * 64, lambda: None)
            for i in range(layout.count):
                series.append(*layout.compute(i, Missing({}), lambda: None))
            vectors = steps.Vectors(layout, series)
            for i, cell in enumerate(packet):
                expected = "alignment" if "Any cuisine?" in cell.texts() else "ok"
                self.assertEqual(vectors.status[i], expected)
            self.assertIn("ok", vectors.status)
            self.assertIn("alignment", vectors.status)
            with self.assertRaises(KeyError):
                vectors["Any cuisine?"]

    def test_paths_must_remain_bound_to_single_live_reply(self):
        _, packet, _ = audit.enumerate_cells([fixture()])
        cell = next(c for c in packet if len(c.memory) == 3)
        record = {"status": "alignment", "paths": None, "trace": None}
        self.assertTrue(all(x is None for x in steps.readout(cell, record).values()))
        record["paths"] = dict.fromkeys(steps.POLICIES, [])
        with self.assertRaises(ValueError):
            steps.readout(cell, record)
        record.update(status="ok", trace="a" * 64)
        record["paths"]["linked"] = [4, 5]
        with self.assertRaises(ValueError):
            steps.readout(cell, record)
        record["paths"]["linked"] = [5]
        self.assertEqual(steps.readout(cell, record)["linked"], (5,))

    def test_tiny_cpu_continuation_and_fresh_vector_verification(self):
        train = [fixture(), fixture("West", "Need lunch", False)]
        held = [fixture("South", "A meal")]
        census = {"packets": {}}
        records = {"audit": {"result": census}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            with (
                patch.object(steps, "WORK", root), patch.object(audit, "WORK", root),
                patch.object(steps, "Backend", Fake), patch.object(steps, "environment", return_value=None),
                patch.object(audit, "training_calls", side_effect=lambda _: iter(train)) as training,
                patch.object(audit, "held_stream", side_effect=AssertionError("premature held access")),
            ):
                for split, items in (("train", train), ("held", held)):
                    census[split], packet, _ = audit.enumerate_cells(items)
                    raw = b"".join(row.encoded() for row in packet)
                    p87.publish(audit.packet_path(split), raw)
                    census["packets"][split] = {"rows": len(packet), "bytes": len(raw), "sha256": data.digest(raw)}

                def do(stage, chunks=None):
                    budget = run.Budget(300, sample=lambda: (1, 0, 0))
                    bound = hashlib.sha256(stage.encode()).hexdigest()
                    ctx = run.Context(stage, bound, records, {}, budget, chunks)
                    result = steps.run(ctx)
                    if not result.get("paused"):
                        records[stage] = {"binding": bound, "result": result}
                    return result

                self.assertGreater(do("targets")["rows"], 0)
                self.assertTrue(do("embed-train", 1)["paused"])
                embedding = do("embed-train")
                self.assertGreater(embedding["vectors"], 0)
                self.assertTrue(do("fit", 1)["paused"])
                sealed = do("fit")
                self.assertEqual(sealed["epochs"], 6)
                self.assertEqual(training.call_count, 1)
                held_vectors = do("embed-held")
                forecast = do("predict")
                self.assertEqual(forecast["rows"], len(packet))
                self.assertTrue(do("verify", 1)["paused"])
                proof = do("verify")
                self.assertTrue(proof["verified"])
                self.assertEqual(proof["embeddings"], held_vectors["embeddings"])
                self.assertEqual(proof["decisions"], forecast["decisions"])
                self.assertEqual(training.call_count, 1)

    def test_incomplete_verification_blocks_grade_before_labels(self):
        with patch.object(audit, "held_stream") as held:
            with self.assertRaises((KeyError, ValueError)):
                steps.run(run.Context("score", "x", {}, {}, run.Budget(50, sample=lambda: (1, 0, 0)), None))
            held.assert_not_called()
