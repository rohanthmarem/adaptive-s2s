from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import BertWordPieceTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import reasoning_coverage as study
import reasoning_coverage_ranges as ranges
import reasoning_coverage_search as search
from reasoning_coverage_guard import END, START, enforce


class ProjectionTests(unittest.TestCase):
    def test_transport(self):
        good = SimpleNamespace(status=206, headers={"Content-Range": "bytes 7-10/13", "Content-Length": "4"})
        ranges.validate_response(good, (7, 4, 13))
        for code, header in [(200, "bytes 7-10/13"), (206, "bytes 7-10/12"), (206, "bytes 6-10/13")]:
            with self.assertRaises(ValueError):
                ranges.validate_response(SimpleNamespace(status=code, headers={"Content-Range": header}), (7, 4, 13))
        for url in ("http://huggingface.co", "https://hf.co.example.com", "https://user@huggingface.co"):
            with self.assertRaises(ValueError):
                ranges.checked_url(url)
        with tempfile.TemporaryDirectory() as folder:
            log = ranges.Ranges({}, Path(folder))
            item = {"path": "sqa5/validation-00000-of-00001.parquet", "size": 5000}
            log.used = ranges.BUDGET - 1
            with self.assertRaises(ValueError):
                log.fetch(item, 0, 2, "header")
            with self.assertRaises(ValueError):
                log.fetch(item | {"path": item["path"].replace("validation", "test")}, 0, 1, "header")

    def test_split_filter(self):
        def item(split):
            return {"rfilename": f"sqa5/{split}-00000-of-00001.parquet", "size": 25,
                    "lfs": {"sha256": "a" * 64, "size": 25}}

        rows = [item(x) for x in ("test", "train", "verified_test", "validation")]
        self.assertEqual([x["path"] for x in ranges.validation_files(rows)], [rows[-1]["rfilename"]])
        with self.assertRaises(ValueError):
            ranges.validation_files(rows[:-1])
        with self.assertRaises(ValueError):
            ranges.validation_files(rows + [rows[-1]])

    def test_mixed_groups(self):
        for columnar in (True, False):
            fixture = []
            for i in range(7):
                spans = {"answer": [f"target-{i}"], "start_second": [31.0], "end_second": [77.0]}
                fixture.append({
                    "question_id": str(i), "raw_question_text": f"what {i}", "question_speaker_id": str(i),
                    "document_audio": b"excluded", "word2time": "hidden",
                    "question_audio": {"bytes": bytes([i]), "path": "excluded"},
                    "answer_spans": spans if columnar else [{k: v[0] for k, v in spans.items()}],
                })
            out = io.BytesIO()
            pq.write_table(pa.Table.from_pylist(fixture), out, row_group_size=3)
            data = out.getvalue()
            full = pq.ParquetFile(io.BytesIO(data)).metadata
            allowed = {}
            for i in range(full.num_row_groups):
                group = full.row_group(i)
                for name, (_, start, size) in ranges.layout(group, len(data)).items():
                    allowed[start, size] = (i, name)
            calls = []

            def fetch(item, start, length, purpose):
                if purpose not in {"header", "footer"}:
                    group, name = allowed[start, length]
                    self.assertIn(name, ranges.COLUMNS[purpose])
                    calls.append((group, name))
                return data[start:start + length]

            item, rows = ranges.projection({"size": len(data)}, fetch, "metadata")
            self.assertEqual(len(rows), 7)
            self.assertEqual(set(rows[0]), set(ranges.COLUMNS["metadata"]))
            calls.clear()
            _, audios = ranges.projection(item, fetch, "audio", [2, 6])
            self.assertEqual(calls, [(0, "question_audio.bytes"), (2, "question_audio.bytes")])
            self.assertEqual(audios, {i: {"question_audio": {"bytes": bytes([i])}} for i in (2, 6)})
            calls.clear()
            _, labels = ranges.projection(item, fetch, "answers", [1, 2])
            self.assertEqual(calls, [(0, "answer_spans.answer")])
            self.assertEqual([study.answers(row) for row in labels.values()], [["target-1"], ["target-2"]])
            for pick in (None, [], [1, 1], [-1], [7], list(range(19))):
                with self.assertRaises(ValueError):
                    ranges.projection(item, fetch, "answers", pick)
            with self.assertRaises(ValueError):
                ranges.projection(item | {"footer_sha256": "bad"}, fetch, "audio", [1])

    def test_guards(self):
        args = [8.5, 800, 1, 0, 0, 1649, START]
        enforce(*args)
        for i, bad in enumerate((8.499, 799, 2, 0.0001, 1, 1650, END)):
            with self.assertRaises(ValueError):
                enforce(*args[:i], bad, *args[i + 1:])


class SelectionTests(unittest.TestCase):
    def test_transitive_reader_quarantine(self):
        readers = sorted((str(i) for i in range(41)), key=lambda r: study.rank("reader", r))
        rows = [{"shard": 0, "row": i, "raw_question_text": f"fact{i} only{i} data{i}",
                 "question_id": f"trec-{i}", "question_speaker_id": r} for i, r in enumerate(readers)]
        rows[0]["raw_question_text"] = "Who read TWO manuscripts?"
        rows[1]["raw_question_text"] = "who read 9 manuscripts"
        rows[6]["question_id"] = rows[1]["question_id"]
        rows[4]["question_id"] = "nq-7"
        metadata = {"reported_counts": {"readers": 41, "validation": 41}, "eligible": ["trec-"]}
        candidates, flow = study.candidates(rows, metadata)
        self.assertEqual(flow["quarantined"], 2)
        self.assertEqual({r["row"] for r in candidates}, {2, 3, 5})
        self.assertEqual(sorted(n for n, _ in study.packet(candidates)), [1, 2, 3])

    def test_manual_family_and_round_robin(self):
        rows = [{"family": i, "key": str(i), "reader": str(i // 5), "order": i, "source": "wq"} for i in range(30)]
        labels = "h" * 19 + "p" + "e" * 10
        selected, summary = study.select(rows, labels, [[1, 2], [2, 20]])
        self.assertEqual(summary["scheduled"], {"hard": 12, "easy": 6})
        self.assertTrue({"0", "1", "19"}.isdisjoint(r["key"] for r in selected))
        self.assertEqual(summary["readers"], 6)
        self.assertEqual(sum(r["reader"] == "5" for r in selected), 3)
        self.assertTrue(study.select(rows, "e" * 30, [])[1]["shortfall"])
        with self.assertRaises(ValueError):
            study.select(rows, labels[:-1], [])

    def test_no_reference_before_committed_predictions(self):
        with patch.object(study, "committed", side_effect=ValueError("uncommitted")), patch.object(
                study, "selected_rows") as projected:
            with self.assertRaisesRegex(ValueError, "uncommitted"):
                study.evaluate({})
            projected.assert_not_called()

    def test_one_pass_transcript(self):
        segment = SimpleNamespace(text="3 4", words=[SimpleNamespace(word=" 34", probability=0.7)])
        model = SimpleNamespace(transcribe=lambda pcm, **kwargs: ([segment], None))
        result = study.recognize(model, bytes(40))
        self.assertEqual((result["text"], result["words"]), ("34", [["34", 0.7]]))
        segment.words.clear()
        self.assertEqual(study.recognize(model, bytes(40))["text"], "3 4")


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        location = Path(self.folder.name) / "tokens.txt"
        location.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\nc\nd\nauthor\nbook\n")
        self.tokens = BertWordPieceTokenizer(str(location))

    def test_sparse_search_and_ties(self):
        db = study.sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        rows = [{"id": str(i), "url": f"local/{i}", "title": "author",
                 "text": "book index " if i in (9, 3) else "common"} for i in range(60)]
        metrics = search.build(db, reversed(rows))
        terms = search.rarest(db, "index index BOOK else author", metrics["windows"])
        self.assertEqual(terms, ["index", "book"])
        self.assertEqual([row["article"] for row in search.lookup(db, terms)], [3, 9])
        self.assertFalse(search.lookup(db, ["index"]))
        self.assertEqual(search.rarest(db, "index book", 40), [])
        self.assertEqual(len(list(search.windows("word " * 97))), 2)
        self.assertEqual(list(search.windows("word " * 97))[1][0], 64 * 5)

    def test_whole_visible_body(self):
        passage = {"title": "author", "body": "b c d " * 80}
        visible = search.visible(self.tokens, "a " * 185, passage)
        self.assertEqual(visible["wordpieces"], 192)
        self.assertEqual(visible["body"], "b c d")
        self.assertIsNone(search.visible(self.tokens, "a " * 190, passage))
        self.assertEqual(list(search.matches(self.tokens, visible, ["c d", "d b", "author"])), ["c d"])
        self.assertFalse(list(search.matches(self.tokens, {"body": "sea-going vessels"}, ["going"])))

    def test_gate_separation(self):
        asr = {"text": "Isn't there a book on author 77?", "words": [["book", 0.7]]}
        result = {"terms": ["book", "author"], "visible": [{"body": "book by Ada.", "title": "Author"}],
                  "probability_ok": False, "wall_ms": 301}
        flags = search.score(self.tokens, asr, result, ["ADA"])
        self.assertEqual((flags["match"], flags["strict_match"], flags["late_lookup"]), (True, False, True))
        self.assertFalse(search.score(self.tokens, asr, result, ["Author"])["match"])
        result["visible"][0]["title"] = "unknown"
        self.assertFalse(search.score(self.tokens, asr, result, ["Ada"])["match"])
        self.assertFalse(search.probabilities_ok("a b a", [["a", 1], ["b", 1], ["a", 0.49]], ["a", "b"]))
        self.assertTrue(search.probabilities_ok("a b", [["a", 1], ["b", 0.5]], ["a", "b"]))

    def test_threshold(self):
        entries = [{"difficulty": "hard" if i < 12 else "easy", "flags": {"match": i < 3 or i >= 12},
                    "source": "wq", "reader": "r1"} for i in range(18)]
        self.assertEqual(study.aggregate(entries)["status"], "stop")
        entries[3]["flags"]["match"] = True
        self.assertEqual(study.aggregate(entries)["status"], "coverage_pass_only")
        with self.assertRaises(ValueError):
            study.aggregate(entries[:-1])
