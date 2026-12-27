import unittest
from unittest.mock import Mock

from scripts import policy_confidence_audit as audit


def proposal(key, first, *, status="ok", answer="an atlas"):
    return {
        "key": key, "arm": "factual", "status": status, "answer": answer,
        "first": first, "minimum": -1.0 + first,
    }


def paired(rows):
    return rows + [dict(row, arm="literal", answer="literal") for row in rows]


class Audit(unittest.TestCase):
    def test_dev_lookup_materializes_only_permitted_rows(self):
        blocks = [Mock(num_rows=1) for _ in range(4)]
        table = Mock()
        table.iter_batches.return_value = blocks
        for i in [1, 3]:
            blocks[i].column.return_value = [Mock()]
            blocks[i].column.return_value[0].as_py.return_value = "ref"
        self.assertEqual(audit.dev_references(table, {1: "a", 3: "b"}), {"a": "ref", "b": "ref"})
        for i in [0, 2]:
            blocks[i].column.assert_not_called()
        table.iter_batches.assert_called_once_with(columns=["reference"], batch_size=1, use_threads=False)

    def test_threshold_enumeration_ignores_abstentions_and_other_outputs(self):
        examples = [proposal(i, v / 10) for i, v in enumerate([2, 4, 4, 5, 6, 7, 8])]
        examples.extend([
            proposal(7, 1.0, answer="Wrong"),
            proposal(8, 1.0, answer="I don't know."),
            proposal(9, 0, answer="", status="asr_failure"),
        ])
        refs = {i: "ATLAS." for i in range(10)}
        refs[8] = "I DON'T KNOW!"
        disagreement = {i: None if i == 0 else 0.2 for i in refs}
        result = audit.reproduce(paired(examples), refs, disagreement, "I don't know.")
        self.assertEqual(result, {
            "n": 10, "exact": 7, "keep_at_least": 6,
            "thresholds": {"first": 0.4, "minimum": -0.6, "agreement": -0.2, "length": -2},
        })

    def test_no_hit_and_missing_data(self):
        row = proposal("x", 0.9)
        refs = {"x": "museum"}
        sample = {"x": 0}
        rule = audit.reproduce(paired([row]), refs, sample, "I don't know.")
        self.assertEqual(rule["exact"], 0)
        self.assertEqual(set(rule["thresholds"].values()), {None})
        for rows in ([row], paired([row, row]), paired([proposal("y", 0.9)])):
            with self.assertRaises(ValueError):
                audit.reproduce(rows, refs, sample, "I don't know.")

    def test_attempts_count_failures_and_exclude_skipped_inputs(self):
        rows = [
            {"seconds": i, "status": "ok", "output_tokens": 2} for i in range(1, 20)
        ]
        rows.append({"seconds": 40, "status": "invalid_signal", "output_tokens": 0})
        rows.append({"seconds": 0, "status": "asr_failure", "output_tokens": 0})
        summary = audit.timings(rows)
        self.assertEqual(summary["attempted"], 20)
        self.assertEqual(summary["n"], 21)
        self.assertEqual(summary["median_s"], 10.5)
        self.assertEqual(summary["p95_s"], 19)
        self.assertEqual(summary["output_tokens_ok"], 38)
        self.assertIsNone(audit.timings([])["median_s"])
        rows[1]["seconds"] = float("nan")
        with self.assertRaises(ValueError):
            audit.timings(rows)


if __name__ == "__main__":
    unittest.main()
