import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import reasoning_debate as debate


PAUSE = [
    ("山/前有树", "sx_seg_id_000.wav", "树在山前"),
    ("山前/有树", "sx_seg_id_001.wav", "山前存在树木"),
]
STRESS = [
    ("<小林>拿了书", "sx_s_id_000.wav", "拿书的人是小林"),
    ("小林拿了<书>", "sx_s_id_001.wav", "拿到的东西是书"),
]


def plan_for(pause, stress):
    plan = debate.protocol()
    for task, rows in (("pause", pause), ("stress", stress)):
        plan["release"]["files"][task]["rows"] = len(rows)
    return plan


def count(pause=PAUSE, stress=STRESS):
    return debate.census({"pause": pause, "stress": stress}, plan_for(pause, stress))


def families(task, n):
    rows = []
    for i in range(n):
        name = chr(0x4e10 + i)
        variants = (
            (f"{name}/过小桥", f"{name}过/小桥")
            if task == "pause" else (f"<{name}>吃米饭", f"{name}吃<米饭>")
        )
        rows.extend([(variants[0], i * 2, "第一种含义"), (variants[1], i * 2 + 1, "第二种含义")])
    return rows


class PairCriteria(unittest.TestCase):
    def test_numbers_count_families_once_never_infer_recordings(self):
        report = count()
        self.assertEqual(report["decision"], "STOP")
        self.assertEqual(report["total_candidates"], 2)
        self.assertEqual(report["candidate_families"], {"pause": 1, "stress": 1})
        for task in debate.TASKS:
            self.assertEqual(report["tasks"][task]["documented_pair_capacity"], 10)
        self.assertFalse(report["automatic_release"])

    def test_exact_minima_and_independent_shortfalls(self):
        for a, b, expected in [(20, 40, "CANDIDATES_ONLY"), (40, 20, "CANDIDATES_ONLY"),
                               (39, 20, "STOP"), (41, 19, "STOP"), (19, 41, "STOP")]:
            with self.subTest(pause=a, stress=b):
                report = count(families("pause", a), families("stress", b))
                self.assertEqual(report["decision"], expected)
                self.assertFalse(report["automatic_release"])

    def test_reader_cannot_be_swapped_to_create_an_alternative(self):
        first = (PAUSE[0][0], "s7_seg_id_000.wav", PAUSE[0][2])
        for reader, capacity in [("8", 0), ("7", 1), ("x", 1)]:
            second = (PAUSE[1][0], f"s{reader}_seg_id_001.wav", PAUSE[1][2])
            task = count([first, second])["tasks"]["pause"]
            self.assertEqual(task["documented_pair_capacity"], capacity)
            self.assertEqual(task["families"]["candidates"], capacity)

    def test_aliases_of_the_same_id_collide(self):
        for value in [0, 0.0, "id_0", "00", "s1_seg_id_000.wav", "seg_id_0"]:
            other = (PAUSE[1][0], value, PAUSE[1][2])
            task = count([PAUSE[0], other])["tasks"]["pause"]
            self.assertEqual(task["families"]["reused_audio_id"], 1)
            self.assertGreater(task["reused_reader_take_slots"], 0)

    def test_conflicting_take_outside_a_family_quarantines_it(self):
        other = ("村里/有牛", "s3_seg_id_001.wav", "村中有牛")
        task = count(PAUSE + [other])["tasks"]["pause"]
        self.assertEqual(task["families"]["reused_audio_id"], 1)
        self.assertEqual(task["families"]["singleton"], 1)

    def test_no_path_arbitrary_reader_wrong_task_or_fractional_id(self):
        for bad in ["", True, 1.5, "../sx_seg_id_002.wav", "s10_seg_id_001", "sx_s_id_001"]:
            row = (PAUSE[1][0], bad, PAUSE[1][2])
            self.assertEqual(count([PAUSE[0], row])["candidate_families"]["pause"], 0)

    def test_unmarked_repeated_and_invalid_breaks(self):
        for text in ["山前有树", "山/前有树", "/山前有树", "山前有树/", "山//前有树"]:
            row = (text, 1, PAUSE[1][2])
            task = count([PAUSE[0], row])["tasks"]["pause"]
            self.assertEqual(task["families"]["candidates"], 0)
            self.assertEqual(task["sensitivity"]["without_task_marks"][
                "distinct_meanings_without_distinct_marks"], 1)

    def test_stress_requires_a_different_set_of_characters(self):
        for text in ["<小><林>拿了书", "<小<林>>拿了书", "小林拿了书<>", "小林拿了<书", "小林拿了书>"]:
            row = (text, 1, STRESS[1][2])
            self.assertEqual(count(stress=[STRESS[0], row])["candidate_families"]["stress"], 0)

    def test_fullwidth_mark_is_diagnostic_only(self):
        task = count([PAUSE[0], ("山前／有树", 1, PAUSE[1][2])])["tasks"]["pause"]
        self.assertEqual(task["families"]["candidates"], 0)
        self.assertEqual(task["sensitivity"]["without_task_marks"]["binary_groups"], 0)
        self.assertEqual(task["sensitivity"]["fullwidth_mark_aliases"]["binary_groups"], 1)
        self.assertEqual(task["sensitivity"]["fullwidth_mark_aliases"][
            "distinct_meanings_without_distinct_marks"], 0)

    def test_punctuation_and_space_changes_do_not_create_pairs(self):
        for variant in ["山前/有树。", "山前/有 树"]:
            task = count([PAUSE[0], (variant, 1, PAUSE[1][2])])["tasks"]["pause"]
            self.assertEqual(task["families"]["variant_alias"], 1)
            self.assertEqual(task["sensitivity"]["punctuation_space_and_numeric_aliases"][
                "binary_groups"], 1)

    def test_extra_rows_and_cross_task_aliases_are_never_selected(self):
        extra = ("山前有/树", 2, "另一种解释")
        task = count(PAUSE + [extra])["tasks"]["pause"]
        self.assertEqual(task["families"]["more_than_two"], 1)
        overlap = [("<山前>有树。", 0, "第一句"), ("山前有<树>。", 1, "第二句")]
        report = count(stress=overlap)
        self.assertEqual(report["total_candidates"], 0)
        self.assertEqual(report["cross_task_families"], 1)
        self.assertEqual(report["unique_alias_families"], 1)

    def test_pronunciation_clues_must_not_be_stripped(self):
        for suffix in ["(shān)", "A", "05", "ㄩ", "[重音]", "\u200b"]:
            rows = [(text + suffix, take, meaning) for text, take, meaning in PAUSE]
            task = count(rows)["tasks"]["pause"]
            self.assertEqual(task["families"]["unsupported_lexical_or_phone_content"], 1)
        for clue in ["重读作另一种音", "说明（chóng）", "拼音为例", "字音ㄩ"]:
            other = (PAUSE[1][0], 1, clue)
            self.assertEqual(count([PAUSE[0], other])["candidate_families"]["pause"], 0)

    def test_distinct_documented_meanings_required(self):
        for meaning in ["", None, "，树 在 山前！", "山前有树", "山前/有树", "A", "重<音>"]:
            second = (PAUSE[1][0], 1, meaning)
            self.assertEqual(count([PAUSE[0], second])["candidate_families"]["pause"], 0)

    def test_order_invariance_and_no_source_material_in_report(self):
        report = count()
        self.assertEqual(report, count(PAUSE[::-1], STRESS[::-1]))
        result = json.dumps(report, ensure_ascii=False)
        for row in PAUSE + STRESS:
            for field in row:
                self.assertNotIn(field, result)


class WorkbookBoundary(unittest.TestCase):
    def test_named_reordered_or_headerless(self):
        for header in [("audio_id", "meaning", "text"), ("音频编号", "含义", "文本")]:
            table = [header] + [(take, meaning, text) for text, take, meaning in PAUSE]
            self.assertEqual(debate.columns(table, 2), (PAUSE, "named_columns"))
        self.assertEqual(debate.columns(PAUSE, 2), (PAUSE, "published_order"))

    def test_missing_unknown_and_ambiguous_headers_stop(self):
        for rows in [PAUSE[:1], [("a", "b", "c")] + PAUSE, [("ID", "ID", "Text")] + PAUSE,
                     [("text", "id", "meaning"), PAUSE[0]], [("text", 1), PAUSE[1]]]:
            with self.assertRaises(debate.Stop):
                debate.columns(rows, 2)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name)
        self.plan = plan_for(PAUSE, STRESS)
        self.files = self.plan["release"]["files"]
        for task, item in self.files.items():
            raw = task.encode()
            item["md5"] = hashlib.md5(raw, usedforsecurity=False).hexdigest()
            (self.source / item["name"]).write_bytes(raw)

    def test_both_digests_precede_any_parse(self):
        (self.source / self.files["stress"]["name"]).write_bytes(b"corrupt")
        with patch.object(debate, "protocol", return_value=self.plan), patch.object(debate, "workbook") as read:
            with self.assertRaisesRegex(debate.Stop, "release_mismatch"):
                debate.evaluate(self.source)
            read.assert_not_called()

    def test_cli_suppresses_parser_failure_content(self):
        report = self.source / "failure.json"
        args = ["census", "--source", str(self.source), "--report", str(report)]
        output = io.StringIO()
        with patch.object(debate, "protocol", return_value=self.plan):
            with patch.object(debate, "workbook", side_effect=ValueError("private cell")):
                with patch.object(sys, "argv", args), redirect_stdout(output):
                    self.assertEqual(debate.main(), 2)
        self.assertEqual(json.loads(report.read_bytes())["reason"], "source_or_format_error")
        self.assertNotIn("private cell", report.read_text() + output.getvalue())

    def test_cli_only_releases_aggregates_and_refuses_overwrite(self):
        def book(file_contents, logfile):
            print("hidden warning", file=logfile)
            print("suppressed diagnostic")
            table = PAUSE if file_contents == b"pause" else STRESS
            sheet = SimpleNamespace(ncols=3, nrows=len(table))
            sheet.row = lambda i: [SimpleNamespace(value=value, ctype=1) for value in table[i]]
            return nullcontext(SimpleNamespace(sheets=lambda: [sheet]))

        reader = SimpleNamespace(__version__="2.0.2", XL_CELL_EMPTY=0, XL_CELL_NUMBER=2,
                                 XL_CELL_TEXT=1, open_workbook=book)
        report = self.source / "aggregate.json"
        args = ["census", "--source", str(self.source), "--report", str(report)]
        output = io.StringIO()
        with patch.object(debate, "protocol", return_value=self.plan), patch.dict(sys.modules, xlrd=reader):
            with patch.object(sys, "argv", args), redirect_stdout(output):
                self.assertEqual(debate.main(), 2)
                with self.assertRaisesRegex(SystemExit, "report_exists"):
                    debate.main()
        raw = report.read_bytes()
        result = json.loads(raw)
        self.assertEqual(result["total_candidates"], 2)
        self.assertIsNone(result["verified_audio_pairs"])
        self.assertFalse(result["promotion"])
        self.assertEqual(output.getvalue().strip(), "STOP " + hashlib.sha256(raw).hexdigest())
        self.assertNotIn(str(self.source), raw.decode())
        self.assertNotIn(b"hidden warning", raw)
