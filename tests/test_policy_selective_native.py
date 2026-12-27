import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import policy_confidence_ledger as ledger
from scripts import policy_selective_native_data as data
from scripts import policy_selective_native_decode as decode
from scripts import policy_selective_native_review as review
from scripts import policy_selective_native_score as score


def source(i, text):
    values = {
        "key": str(i), "file": str(i) + ".wav", "asr": text,
        "question": "hidden q", "reference": 'hidden " } { \n value',
    }
    return json.dumps({data.FIELDS[key]: value for key, value in values.items()})


def trial(codes, targets=None):
    return score.Item(dict(zip("ABCD", codes, strict=True)), targets or {}, 10, 2, 1, False)


class ProjectionTest(unittest.TestCase):
    def test_opaque_columns_skipped_in_array_or_json_lines(self):
        rows = [source(1, 'what "day"'), source(2, "two")]
        for body in ("[" + ",".join(rows) + "]", "\n".join(rows)):
            decoded = []
            original = json.loads

            def observed(blob):
                self.assertNotIn(b"hidden", blob)
                decoded.append(blob)
                return original(blob)

            with patch.object(data.json, "loads", observed):
                index = data.query_index(body.encode())
            self.assertEqual(index["1"][1], 'what "day"')
            self.assertEqual(len(decoded), 6)

    def test_duplicate_key_invalid_and_damaged_record(self):
        for body in ('[{"a":1,"a":2}]', '[{"a":1},]', '[{"a":"unfinished}]', '{}junk'):
            with self.assertRaises(ValueError):
                list(data.spans(body.encode()))
        with self.assertRaises(ValueError):
            data.query_index((source(1, "one") + "\n" + source(1, "two")).encode())

    def test_label_access_requires_immutable_lock(self):
        with patch.object(data, "locked", side_effect=ValueError), patch.object(data, "metadata") as read:
            with self.assertRaises(ValueError):
                data.references({"dummy"})
            read.assert_not_called()

    def test_sample_stable_and_complete(self):
        spec = data.spec()
        spec["source"]["expected_questions"] = 6
        spec["selection"]["n"] = 2
        left = {str(i): (str(i), x) for i, x in enumerate(["x", "Y", "X!", "too", "", "x<y"])}
        right = {k: (a, text + ".") for k, (a, text) in left.items()}
        result = data.select(left, right, spec)
        self.assertEqual(result, data.select(dict(reversed(list(left.items()))), right, spec))
        self.assertEqual(set(result[0].values()), {("Y", "Y."), ("too", "too.")})
        self.assertEqual(result[1]["excluded"], {"empty": 1, "duplicate_pair": 2, "delimiters": 1})
        right["1"] = "different", "Y"
        with self.assertRaises(ValueError):
            data.select(left, right, spec)

    def test_insufficient_panel_cannot_shrink(self):
        spec = data.spec()
        spec["source"]["expected_questions"] = 1
        rows = {"k": ("file", "q")}
        with self.assertRaises(ValueError):
            data.select(rows, rows, spec)


class DecodeTest(unittest.TestCase):
    def test_duplicate_prompt_reuse_only_within_item(self):
        chosen = {"x": ("alpha", "alpha"), "y": ("alpha", "alpha"), "z": ("alpha", "beta")}
        jobs, roles = decode.schedule(chosen, data.spec())
        self.assertEqual((len(jobs), len(roles)), (8, 12))
        self.assertEqual(roles["x", "A"], roles["x", "D"])
        self.assertEqual(roles["x", "B"], roles["x", "C"])
        self.assertNotEqual(roles["x", "A"], roles["y", "A"])
        b = jobs[roles["z", "B"]].body
        c = jobs[roles["z", "C"]].body
        self.assertNotEqual(b, c)
        self.assertEqual(b, c.replace("beta", "alpha"))
        self.assertNotIn("whisper", b.lower())
        self.assertNotIn("google", c.lower())

    def test_balanced_logical_order_and_token_cap(self):
        panel = {str(i): ("alpha", "beta") for i in range(4)}
        jobs, roles = decode.schedule(panel, data.spec())
        for i in range(4):
            self.assertEqual(set(job.arm for job in jobs[i::4]), set("ABCD"))
        self.assertEqual(decode.plan()["decoder"]["n_predict"], 32)
        with self.assertRaises(ValueError):
            decode.audit(jobs, roles, [ledger.empty_result(jobs[0], "decoder_failure")])

    def test_failures_not_rerolled_or_invented_latencies(self):
        result = decode.timing([
            {"status": "ok", "seconds": 0.3, "prompt_tokens": 5, "output_tokens": 2},
            {"status": "decoder_failure", "seconds": None, "prompt_tokens": 0, "output_tokens": 0},
        ])
        self.assertEqual((result["n"], result["timed"], result["p95_s"]), (2, 1, 0.3))


class MaskTest(unittest.TestCase):
    def test_deduplicates_hides_labels_and_quarantines(self):
        sample = [
            {"status": "ok", "answer": "one"},
            {"status": "ok", "answer": "one"},
            {"status": "ok", "answer": "password"},
            {"status": "decoder_failure", "answer": ""},
        ]
        predictions = {("k", arm): r for arm, r in zip("ABCD", sample, strict=True)}
        mask, lookup = review.blinded(predictions, {"k": ["official", "reference"]})
        self.assertEqual(list(mask.values()), [["official", "reference", "one"]])
        self.assertEqual(lookup["k", "A"], lookup["k", "B"])
        self.assertEqual(lookup["k", "C"], "X")
        self.assertEqual(lookup["k", "D"], "F")

    def test_invalid_or_incomplete_manual_codes_rejected(self):
        view = {"a": ["q", "r", "reply"]}
        self.assertEqual(review.seal_codes("primary", view, " w "), {"a": "w"})
        for bad in ("F", "X", "CC", ""):
            with self.assertRaises(ValueError):
                review.seal_codes("primary", view, bad)

    def test_clarification_hides_source_order_and_duplicates(self):
        responses = {("k", arm): {"answer": "which?"} for arm in "ABC"}
        mask, mapping = review.clarification({"k": ("a", "b")}, responses,
                                             {"k": ["question", "reference"]},
                                             {("k", "A"): "Q", ("k", "B"): "Q", ("k", "C"): "I"})
        self.assertEqual(len(mask), 1)
        self.assertEqual(set(next(iter(mask.values()))), {"a", "b", "question", "which?"})
        self.assertEqual(len(mapping), 2)


class ScoringTest(unittest.TestCase):
    def test_wer_edits_preserve_articles(self):
        self.assertEqual(data.normalize("  THE new-road!"), "the new road")
        self.assertEqual(score.edits("abc", "ba"), 2)
        self.assertEqual(score.edits("abc", ""), 3)
        self.assertEqual(score.edits("abb", "acb"), 1)

    def test_retention_uses_intersection_and_one_sided_losses(self):
        rows = [trial("CCCC")] * 8 + [trial("CCNC")] * 2 + [trial("AWCA")] * 3
        comparison = score.compare(rows, "C", "B")
        self.assertEqual(comparison["correct_retained"], 0.8)
        self.assertEqual(comparison["C"]["delta"], 1)
        self.assertEqual(comparison["W"]["delta"], -3)
        self.assertEqual(score.criteria(rows), "missed")
        self.assertEqual(score.criteria(rows + [trial("CCCC")] * 4), "met")
        self.assertEqual(score.criteria(rows + [trial("CFFC")]), "inconclusive")
        self.assertEqual(score.criteria([trial("AXCA")]), "inconclusive")
        self.assertEqual(score.criteria([trial("AWCA")]), "inconclusive")

    def test_masked_or_failed_arm_is_not_a_double_rescue(self):
        rows = [trial("XWCF"), trial("WWCW"), trial("WFCC"), trial("WWXW")]
        result = score.summarize(rows, data.spec()["analysis"])
        self.assertEqual(result["correct_single_inputs"]["neither"]["C_correct"], 1)
        self.assertEqual(result["unreviewed_A_C_D"], 2)
        self.assertEqual(result["paired"]["C_vs_B"]["both_reviewed"]["n"], 2)
        self.assertEqual(result["paired"]["C_vs_B"]["n"], 4)
        self.assertEqual(score.criteria(rows), "inconclusive")

    def test_question_does_not_count_as_answer(self):
        item = trial("AWQw", {"C": "T"})
        result = score.counts([item], "C")
        self.assertEqual(result["coverage"], 0)
        self.assertIsNone(result["wrong_answered"])
        self.assertEqual(result["targeted_all"], 1)
        with self.assertRaises(ValueError):
            trial("AWQW")

    def test_rescue_counts_and_intervals_reproducible(self):
        plan = data.spec()["analysis"] | {"draws": 32}
        rows = [trial("WWCW"), trial("CCWC"), trial("ACCC")]
        result = score.summarize(rows, plan, draw=True)
        self.assertEqual(result, score.summarize(rows, plan, draw=True))
        self.assertEqual(result["correct_single_inputs"]["neither"]["C_correct"], 1)
        self.assertEqual(result["correct_single_inputs"]["AD"]["C_not_correct"], 1)
        self.assertEqual(score.sign_test(0, 4), .125)
        self.assertEqual(score.sign_test(0, 0), 1)
        self.assertIsNone(score.interval([None])["bounds"])
        self.assertEqual(score.summarize([], plan)["n"], 0)


class JournalTest(unittest.TestCase):
    def test_synthetic_resume_mask_and_grade_without_network(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        design = data.spec()
        design["selection"]["n"] = 2
        design["analysis"]["draws"] = 20
        predictions = root / "predictions.json"
        methods = root / "methods.json"
        runtime = root / "runtime.json"
        database = root / "attempts.sqlite3"
        stream = root / "predictions.jsonl"
        cohort = {"x": ("alpha", "beta"), "y": ("gamma", "gamma")}
        jobs, roles = decode.schedule(cohort, design)
        binding = {"logical": 8, "physical": 6}
        data.panel.freeze(methods, binding)
        token_map = {"k": 4}
        identity = {"port": 20000, "markers": data.panel.digest(data.panel.packed(token_map))}
        server = root / "server.json"
        data.panel.freeze(server, {"identity": identity})
        self.enterContext(patch.multiple(
            data, ROOT=root / "receipts", LOCAL=root, PREDICTIONS=predictions, locked=data.panel.read,
            references=lambda _: {k: ["question", "reply"] for k in cohort},
        ))
        self.enterContext(patch.object(data, "spec", return_value=design))
        self.enterContext(patch.multiple(
            decode, METHODS=methods, STREAM=stream, RUNTIME=runtime, DATABASE=database,
            prepared=lambda: (cohort, jobs, roles), bindings=lambda *_: binding,
        ))
        self.enterContext(patch.object(ledger, "SERVER", server))
        self.enterContext(patch.object(ledger, "stream_path", return_value=stream))
        self.enterContext(patch.object(decode.backend, "handshake", return_value=identity))
        hosted = self.enterContext(patch.object(decode.backend, "LocalServer"))
        hosted.return_value.markers.return_value = token_map
        hosted.return_value.query.return_value = {"status": "ok"}
        self.enterContext(patch("builtins.print"))
        calls = []

        def fake(client, message, config, markers, lora, probabilities):
            calls.append(message)
            if len(calls) == 5:
                raise OSError("offline")
            if len(calls) == 6:
                raise decode.signal.InvalidSignal("truncated_answer")
            if len(calls) == 7:
                raise decode.signal.InvalidSignal("untrusted event")
            return {
                "first": .7, "minimum": -.3, "content_tokens": 1, "output_tokens": 2,
                "prompt_tokens": 35, "answer": "which?" if len(calls) == 9 else "reply",
            }

        self.enterContext(patch.object(decode.backend, "complete", side_effect=fake))
        args = SimpleNamespace(port=20000, slot_end=time.time()+180, resume=False)
        with self.assertRaises(decode.recovery.Paused):
            decode.run(args)
        self.assertFalse(predictions.exists())
        self.assertFalse(stream.exists())
        self.assertTrue(runtime.exists())
        args.resume = True
        decode.run(args)
        self.assertEqual(len(calls), 4 + len(jobs))
        self.assertEqual(calls[4:], [j.body for j in jobs])
        report = data.panel.read(predictions)
        self.assertNotIn("untrusted event", predictions.read_text())
        self.assertNotIn("reply", predictions.read_text())
        self.assertEqual(report["physical"]["status"], {"decoder_failure": 1, "invalid_signal": 2, "ok": 3})
        self.assertEqual(report["session"]["invalid_signals"], {"truncated_answer": 1, "other_invalid_signal": 1})
        self.assertEqual(report["reused"], 2)
        with self.assertRaises(ValueError):
            decode.run(args)
        self.assertEqual(len(decode.verified()[1]), 8)
        review.freeze_view(review.PRIMARY)
        view = review.read_view(review.PRIMARY)
        self.assertEqual(len(view), 3)
        (root / "primary_codes.txt").write_text("".join(
            "C" if triple[-1] == "reply" else "Q" for triple in view.values()
        ))
        review.seal(review.PRIMARY)
        review.freeze_view(review.FOLLOWUP)
        (root / "clarification_codes.txt").write_text("U")
        review.seal(review.FOLLOWUP)
        summary = score.evaluate()
        self.assertEqual(summary["primary"], "inconclusive")
        self.assertEqual(summary["all"]["arms"]["C"]["clarifications"], {"U": 1})
        stream.write_bytes(stream.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            decode.verified()

    def test_mismatched_host_stops_before_any_probe(self):
        with patch.object(decode.backend, "LocalServer"), patch.object(
            decode.backend, "handshake", return_value={"model": "different"}
        ), patch.object(decode.backend, "complete") as request:
            with self.assertRaises(ValueError):
                decode.connect(None, 20000, time.time()+60)
            request.assert_not_called()
