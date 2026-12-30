import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scripts import policy_hvb as run
from scripts import policy_hvb_data as data


def row(i, role, speech_id="r", agent="q", issue="call", source="train", start=None, duration=500):
    return data.Segment(
        source, (source + ".parquet", i), issue, agent if role == "agent" else speech_id,
        role, 2 if role == "agent" else 1, i, i * 1000 if start is None else start, duration,
    )


def dialogue(speech_id="r", agent="q", issue="call", source="train", size=14):
    return tuple(
        row(i, ("agent", "caller")[i % 2], speech_id, agent, issue, source)
        for i in range(size)
    )


class Census(unittest.TestCase):
    def test_voice_partition_is_global_and_has_no_rejections_in_dense_fixture(self):
        rows = []
        for i in range(40):
            for j in range(40):
                if i == j:
                    continue
                src = ("train", "validation", "test")[(2 * i + j) % 3]
                for s in dialogue(str(i), str(j), f"synthetic-{i}-{j}", src, 9):
                    rows.append(replace(s, loc=(s.loc[0], len(rows))))
        inventory = data.census(rows)
        self.assertEqual(inventory.report["blocked"], [])
        self.assertEqual(inventory.report["both_roles_people"], 40)
        self.assertEqual(inventory.report["call_funnel"]["crossed"], 800)
        self.assertEqual(inventory.report["retained_overlap_people"], 0)
        self.assertEqual(inventory.report["source_overlap"]["train_test"]["people"], 40)
        used = []
        for name, anchors in inventory.panels.items():
            people = {p for anchor in anchors for p in (anchor.caller, anchor.agent)}
            self.assertEqual(len(people), 20)
            self.assertEqual(len(anchors), 1520)
            self.assertEqual(inventory.report["panels"][name]["next"]["agent"], 1520)
            used.append(people)
        self.assertTrue(used[0].isdisjoint(used[1]))
        self.assertEqual(inventory.report, data.census(list(reversed(rows))).report)
        self.assertNotIn("synthetic-", json.dumps(inventory.report))

    def test_partitions_drop_whole_crossing_issues_without_hiding_eligibility(self):
        people = [str(i) for i in range(40)]
        fit, held = (sorted(x) for x in data.partition(people).values())
        rows = []
        for i in range(20):
            for a, b in ((fit, fit), (held, held), (fit, held)):
                for s in dialogue(a[i], b[(i + 1) % 20], str(len(rows)), size=5):
                    rows.append(replace(s, loc=("one", len(rows))))
        result = data.census(rows).report
        self.assertIn("fit.immediate_calls", result["blocked"])
        self.assertEqual(result["call_funnel"], {"fit": 20, "held": 20, "crossed": 20})
        self.assertEqual(result["panels"]["held"]["candidates"], 40)
        self.assertEqual(result["panels"]["held"]["selected"], 40)

    def test_long_history_and_noncausal_changes(self):
        prefix = (row(0, "agent"),) + tuple(row(i, "caller") for i in range(1, 10))
        query = data.anchor(prefix, 9)
        self.assertEqual(len(query.history), 6)
        self.assertEqual(query.previous, prefix[0])
        self.assertEqual(query.current, prefix[-1])
        self.assertFalse(hasattr(query, "target"))
        for follow in (row(10, "caller"), row(10, "agent"), row(10, "agent", start=9200)):
            self.assertEqual(query, data.anchor(prefix + (follow,), 9))
        self.assertEqual(data.next_segment(prefix, 9), ("terminal", None))
        for follow, why in (
            ((row(10, "caller"),), "caller_continuation"),
            ((row(10, "agent", start=9200),), "overlap"),
            ((row(11, "agent"),), "gap_or_inversion"),
            ((row(10, "agent"), row(11, "caller", start=10000)), "simultaneous"),
        ):
            self.assertEqual(data.next_segment(prefix + follow, 9), (why, None))
        valid = row(10, "agent", start=9500)
        self.assertEqual(data.next_segment(prefix + (valid,), 9), ("agent", valid))

    def test_bad_calls_and_chronology_counted(self):
        self.assertIsNone(data.anchor((row(0, "caller"),), 0))
        self.assertIsNone(data.anchor((row(0, "agent", duration=1001), row(1, "caller")), 1))
        self.assertIsNone(data.anchor((row(0, "agent"), row(1, "caller"), row(2, "agent", start=1000)), 1))
        self.assertEqual(data.person(" ００２１.00 "), data.person("21"))
        with self.assertRaises(ValueError):
            data.person("nan")
        calls = list(dialogue("1", "1", "A", size=4))
        calls.extend(replace(s, loc=("b", s.index)) for s in dialogue("2", "3", "B", size=3))
        calls[-1] = replace(calls[-1], index=1)
        report = data.census(calls).report
        self.assertEqual(report["invalid"], {"same_person": 1, "duplicate_index": 1})
        self.assertIn("invalid_calls", report["blocked"])

    def test_cap_precedes_future_join(self):
        rows = dialogue(size=13)
        chosen = data.choose(data.anchor(rows, i) for i in (1, 3, 5, 7, 9, 11))
        with patch.dict(data.PLAN["census"], cap_each=2):
            self.assertEqual(data.choose(reversed(chosen)), chosen[:2])

    def test_only_locked_metadata_columns_are_materialized(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            source = root / "source"
            source.mkdir()
            cols = {
                "issue_id": ["a"] * 3, "speaker_id": ["a", "b", "a"],
                "role": ["agent", "caller", "agent"], "text": ["ignored"] * 3,
                "dialog_acts": [["NOT_A_VALID_LABEL"]] * 3,
                "intent": ["not-an-input"] * 3, "audio": [{"bytes": b"not wav", "path": "p"}] * 3,
                "channel": [2, 1, 2], "utt_index": [0, 1, 2], "start_ms": [0, 1000, 2000],
                "duration_ms": [800, 800, 800],
            }
            for k in ("channel", "utt_index", "start_ms", "duration_ms"):
                cols[k] = pa.array(cols[k], pa.int32())
            file = source / "train-0.parquet"
            pq.write_table(pa.table(cols), file, row_group_size=2)
            spec = dict(rows={"train": 3}, sha256={file.name: data.digest(file.read_bytes())}, bytes=file.stat().st_size)
            seen = []
            original = pq.ParquetFile.iter_batches

            def observe(self, *args, **kwargs):
                seen.append(set(kwargs["columns"]))
                return original(self, *args, **kwargs)

            with patch.dict(data.PLAN["source"], spec), patch.object(pq.ParquetFile, "iter_batches", observe):
                result = data.inspect(root, lambda: None)
                self.assertTrue(result.report["blocked"])
                self.assertEqual(seen, [set(data.PLAN["census"]["columns"])])
                file.write_bytes(file.read_bytes()[:-1] + b"X")
                with self.assertRaises(ValueError):
                    data.inspect(root, lambda: None)


class Protection(unittest.TestCase):
    def test_failed_attempt_counts_full_window_on_resume_and_charges_external(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d).resolve()
            with patch.object(run.io, "peak", return_value=4096):
                budget = run.Budget(60, sample=lambda: (1, 100, 0))
                budget.prior = 10
                run.begin(work, "a", budget, 5)
                self.assertEqual(budget.prior, 15)
                retry = run.Budget(30, sample=lambda: (1, 100, 0))
                retry.prior = 10
                marker = run.begin(work, "a", retry, 1)
                self.assertEqual(retry.prior, 76)
                run.finish(marker, retry.check(True))
                cost = run.ledger(work, "a", 10)
                self.assertGreaterEqual(cost["cumulative"], 76)
                self.assertEqual(cost["abandoned"], 1)
                self.assertEqual(cost["external_seconds"], 6)
                with self.assertRaises(ValueError):
                    run.ledger(work, "b", 10)

    def test_pressure_swap_and_rss_fail_closed(self):
        for second in ((2, 10, 0), (1, 11, 0), (1, 10, 1)):
            states = iter([(1, 10, 0), second])
            b = run.Budget(20, sample=lambda: next(states))
            with patch.object(run.io, "peak", return_value=1):
                b.check(True)
                with self.assertRaises(RuntimeError):
                    b.check(True)
        with patch.object(run.io, "peak", return_value=4 << 30):
            with self.assertRaises(MemoryError):
                run.Budget(20, sample=lambda: (1, 0, 0)).check(True)

    def test_no_overwrites_and_no_scoring_without_forecast_proof(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d).resolve() / "sealed"
            run.io.publish(path, b"first")
            with self.assertRaises(FileExistsError):
                run.io.publish(path, b"second")
            self.assertEqual(path.read_bytes(), b"first")
        for invalid in ({}, {"verified": True, "prediction_sha256": "bad"}):
            with self.assertRaises(ValueError):
                run.proof({"prediction_sha256": "a" * 64, "rows": 3}, invalid)


if __name__ == "__main__":
    unittest.main()
