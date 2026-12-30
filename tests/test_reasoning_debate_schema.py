import itertools
import json
import unittest

from scripts import reasoning_debate as original
from scripts import reasoning_debate_schema as schema


HEADER = ("Unlisted heading", "Audio ID", "Semantic annotation")
SAMPLE = [("山/前有树", "000", "第一种解释"), ("山前/有树", "001", "第二种解释")]


def synthetic_table(task, pairs, size):
    data = []
    for i in range(pairs):
        term = chr(0x4E00 + i)
        if task == "pause":
            a, b = f"{term}/过小桥", f"{term}过/小桥"
        else:
            a, b = f"<{term}>吃米饭", f"{term}吃<米饭>"
        data.extend([(a, i * 2, "第一种解释"), (b, i * 2 + 1, "第二种解释")])
    data.extend([("", i, "") for i in range(len(data), size)])
    return data


class SchemaContinuation(unittest.TestCase):
    def test_original_protocol_and_stop_bound(self):
        self.assertEqual(schema.registration(), original.protocol())
        with self.assertRaisesRegex(original.Stop, "unresolved_header"):
            original.columns([HEADER, *SAMPLE], 2)

    def test_drop_only_header_preserves_values_and_order(self):
        rows = [HEADER, *SAMPLE]
        body = schema.body(rows, 2)
        self.assertEqual(body, SAMPLE)
        self.assertIs(body[0], rows[1])
        self.assertIs(body[1], rows[2])
        self.assertEqual(rows[0], HEADER)

    def test_exact_dimensions_including_header(self):
        for rows in (SAMPLE, [HEADER, *SAMPLE, SAMPLE[0]], [HEADER[:2], *SAMPLE],
                     [HEADER, SAMPLE[0], (*SAMPLE[1], "extra")]):
            with self.subTest(rows=len(rows)), self.assertRaises(original.Stop):
                schema.body(rows, 2)

    def test_all_other_column_orders_refused(self):
        for header in itertools.permutations(HEADER):
            if header != HEADER:
                with self.subTest(header=header), self.assertRaisesRegex(original.Stop, "unresolved_header"):
                    schema.body([header, *SAMPLE], 2)

    def test_no_other_alias_or_marker_pattern(self):
        for header in [
            ("text", "id", "meaning"),
            ("audio_id", "id", "meaning"),
            ("meaning", "id", "meaning"),
            ("other", "id", "audio"),
            ("other", "other", "meaning"),
            ("other", "audio", "other"),
        ]:
            with self.subTest(header=header), self.assertRaisesRegex(original.Stop, "unresolved_header"):
                schema.body([header, *SAMPLE], 2)

    def test_reject_han_in_any_header_field_even_for_known_aliases(self):
        for index, name in [(0, "未列名"), (1, "音频编号"), (2, "含义"), (0, "\U00030001")]:
            header = list(HEADER)
            header[index] = name
            with self.subTest(index=index), self.assertRaisesRegex(original.Stop, "han_header"):
                schema.body([header, *SAMPLE], 2)

    def test_no_partial_acceptance_of_one_sheet(self):
        for invalid in original.TASKS:
            tables = {t: [HEADER, *SAMPLE] for t in original.TASKS}
            tables[invalid][0] = ("unknown", "missing", "meaning")
            plan = original.protocol()
            for task in original.TASKS:
                plan["release"]["files"][task]["rows"] = 2
            with self.assertRaisesRegex(original.Stop, "unresolved_header"):
                schema.census(tables, plan)

    def test_aggregate_equals_original_at_and_below_both_thresholds(self):
        plan = schema.registration()
        for pause, stress, expected in [(20, 40, "CANDIDATES_ONLY"), (20, 39, "STOP"), (41, 19, "STOP")]:
            rows = {
                "pause": synthetic_table("pause", pause, 401),
                "stress": synthetic_table("stress", stress, 400),
            }
            with_header = {task: [HEADER, *data] for task, data in rows.items()}
            result = schema.census(with_header, plan)
            self.assertEqual(result, original.census(rows, plan))
            self.assertEqual(result["decision"], expected)
            self.assertEqual(result["candidate_families"], {"pause": pause, "stress": stress})
            self.assertNotIn(HEADER[0], json.dumps(result))
            self.assertFalse(result["automatic_release"])
