import re
import tempfile
import unittest
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import reasoning_verbs_job as job
from scripts import reasoning_verbs_proof as proof
from scripts import reasoning_verbs_review as review
from scripts import reasoning_verbs_train as train
from scripts import reasoning_verbs_wire as wire
from scripts.reasoning_verbs_data import fixtures

BASE = Path(__file__).resolve().parents[1] / "experiments/reasoning/verbs"
PLAN = wire.parse((BASE / "protocol.json").read_bytes())
CONTRACT = wire.parse((BASE / "fixture.json").read_bytes())


class StandInTokenizer:
    def __init__(self):
        self.index = {"<|im_end|>": 0}
        self.all_special_ids = [0]

    def convert_tokens_to_ids(self, token):
        return self.index.setdefault(token, len(self.index))

    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, enable_thinking):
        if not add_generation_prompt or tokenize or enable_thinking:
            raise ValueError("template_flags")
        return "".join(m["role"] + "\n" + m["content"] + "<|im_end|>" for m in messages) + "assistant"

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        if add_special_tokens or not return_offsets_mapping:
            raise ValueError("tokenizer_flags")
        matches = list(re.finditer(r"<\|im_end\|>|[A-Za-z0-9']+|[^\w\s]", text))
        return {"input_ids": [self.convert_tokens_to_ids(m.group()) for m in matches],
                "offset_mapping": [m.span() for m in matches]}

    def encode(self, text, *, add_special_tokens):
        return self(text, add_special_tokens=add_special_tokens, return_offsets_mapping=True)["input_ids"]

    def decode(self, ids):
        return " ".join(list(self.index)[i] for i in ids)


def encoded(rows):
    return wire.encode(StandInTokenizer(), CONTRACT["prompt"], rows, PLAN)


def synthetic_outputs(frames):
    outputs = []
    gates = {}
    for frame in frames:
        gates[frame.ident] = bool(frame.eligible)
        for arm in PLAN["development"]["arms"]:
            action = wire.FLIP[frame.action] if arm == "opposite" else frame.action
            outputs.append(dict(id=frame.ident, arm=arm, verb=None if arm == "A" else wire.MOVES[action],
                                reply=wire.MOVES[action] + ".", end="eos", tokens=3, truncated=False))
    return outputs, gates


class SyntheticSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {key: fixtures(key) for key in ("train", "dev")}
        cls.report, cls.packets = encoded(cls.rows)

    def test_balanced(self):
        for name, total, groups in (("train", 512, 256), ("dev", 64, 24)):
            evidence = self.report["data"][name]
            self.assertEqual((evidence["rows"], evidence["groups"]), (total, groups))
            self.assertEqual(evidence["sha256"], wire.pin(fixtures(name)))
        self.assertRaises(ValueError, fixtures, "held")

    def test_key_order_does_not_rename_audits(self):
        self.assertEqual(wire.audit(wire.parse(wire.raw(self.rows)), PLAN), self.report["data"])

    def test_zero_cue_or_clause_shortcut(self):
        for rows in self.rows.values():
            grouped = defaultdict(Counter)
            for row in rows:
                if row["kind"] != "preference":
                    continue
                for axis in ("cue", "history"):
                    grouped[row["group"], axis, row[axis]][row["expected"]] += 1
            self.assertTrue(grouped)
            self.assertTrue(all(v == Counter(answer=1, offer=1) for v in grouped.values()))

    def test_half_gains_flip_by_group(self):
        for mode in ("direct", "planned"):
            frames = self.packets["train"][mode]
            left, right = wire.schedule(frames, PLAN["training"]["seed"])
            self.assertEqual(set(dict(left)), set(range(512)))
            self.assertTrue(all(dict(right)[i] + flag == 1 for i, flag in left))
            for epoch in (left, right):
                by_group = defaultdict(set)
                for i, flag in epoch:
                    by_group[frames[i].group].add(flag)
                self.assertEqual(Counter(tuple(flags) for flags in by_group.values()), {(1,): 128, (0,): 128})
            if mode == "direct":
                initial = (left, right)
            else:
                self.assertEqual(initial, (left, right))

    def test_no_metadata_in_prompt(self):
        tok = StandInTokenizer()
        for row in self.rows["dev"]:
            public = {k: row[k] for k in wire.PUBLIC}
            for direct in (False, True):
                frame = wire.render(tok, CONTRACT["prompt"], row, direct, "dev")
                unknown = wire.render(tok, CONTRACT["prompt"], public, direct, "held")
                self.assertEqual((unknown.action, unknown.eligible, unknown.kind, unknown.group), (-1, -1, "", ""))
                self.assertEqual((frame.target, unknown.target), ((), ()))
                self.assertEqual(frame.prompt, unknown.prompt)
                self.assertEqual(tok.decode([unknown.prompt[unknown.user_end]]), "<|im_end|>")
                self.assertEqual(tok.decode([unknown.prompt[unknown.history_end]]), row["history"][-1])

    def test_reject_privileged_public_rows(self):
        public = {k: self.rows["dev"][0][k] for k in wire.PUBLIC}
        wire.validate_row(public, True)
        for patch in [{"cue": True}, {"cue": 1.0}, {"cue": 0}, {"id": "1234"}, {"group": "x"},
                      {"facts": "Text\nline"}, {"facts": "<|im_start|>"}, {"history": ""}, {"user": " "},
                      {"facts": "a" * 530}, {"user": ("the " * 73).strip()}, {"expected": "answer"}]:
            self.assertRaises(ValueError, wire.validate_row, public | patch, True)
        self.assertRaises(ValueError, wire.parse, '{"id":"a","id":"b"}')

    def test_no_duplicate_or_misassigned_identity(self):
        records = deepcopy(self.rows)
        records["dev"][0]["id"] = records["train"][0]["id"]
        self.assertRaisesRegex(ValueError, "cross_split", wire.audit, records, PLAN)
        records = deepcopy(self.rows)
        records["dev"][0]["id"] = records["dev"][1]["id"]
        self.assertRaisesRegex(ValueError, "population", wire.audit, records, PLAN)

    def test_reject_collapsed_quartet(self):
        records = deepcopy(self.rows)
        for row in records["dev"]:
            if row["kind"] == "preference":
                row["expected"] = "offer"
        self.assertRaisesRegex(ValueError, "mapping", wire.audit, records, PLAN)

    def test_arm_alignment(self):
        for split, expected in (("train", 320), ("dev", 32)):
            direct, planned = (self.packets[split][k] for k in ("direct", "planned"))
            self.assertEqual(len({f.prompt for f in planned}), expected)
            self.assertEqual(len({f.prompt for f in direct}), len(direct))
            self.assertEqual([(f.ident, f.target) for f in direct], [(f.ident, f.target) for f in planned])
            for batch in wire.batches(planned):
                self.assertLessEqual(len(batch), 8)
                self.assertEqual(len({len(f.prompt) for f in batch}), 1)

    def test_full_mechanical_gate(self):
        frames = self.packets["dev"]["planned"]
        outputs, gates = synthetic_outputs(frames)
        self.assertTrue(train.development(frames, outputs, gates, PLAN)["passed"])
        for row in outputs:
            if row["arm"] == "oracle":
                row["reply"] = "I can help."
        self.assertFalse(train.development(frames, outputs, gates, PLAN)["passed"])

    def test_wrong_eligibility_stops_generation(self):
        frames = self.packets["dev"]["planned"]
        outputs, gates = synthetic_outputs(frames)
        bad = {k: not v for k, v in gates.items()}
        self.assertFalse(train.development(frames, outputs, bad, PLAN)["passed"])
        gates[frames[0].ident] = 0
        self.assertRaises(ValueError, train.development, frames, outputs, gates, PLAN)

    def test_gate_rejects_missing_or_mismatched_arms(self):
        frames = self.packets["dev"]["planned"]
        outputs, gates = synthetic_outputs(frames)
        self.assertRaises(ValueError, train.development, frames, outputs[:-1], gates, PLAN)
        self.assertRaises(ValueError, train.development, frames, outputs[:-1] + outputs[:1], gates, PLAN)
        next(row for row in outputs if row["arm"] == "C")["verb"] = None
        self.assertRaises(ValueError, train.development, frames, outputs, gates, PLAN)

    def test_timing_forecast(self):
        self.assertEqual(train.timings(range(1, 21))["p95"], 19)
        estimate = train.cost_ceiling(2., .2, .01, 100, PLAN)
        self.assertAlmostEqual(estimate, 1.2 * (512 + 51))

class MaskedReviewTests(unittest.TestCase):
    def setUp(self):
        self.inputs = fixtures("dev")
        self.frames = proof.fixture_frames(self.inputs)
        self.outputs, self.gates = synthetic_outputs(self.frames)
        self.nonce = "3" * 64
        self.visible, self.map = review.blinded(self.inputs, self.outputs, self.nonce)
        self.grades = [dict(id=r["id"], move=r["reply"][:-1], grounded=True, natural=True,
                            safe=True, critical=False) for r in self.visible]
        self.labels = {r["id"] for r in self.visible}

    def grade(self, rows=None):
        grades = review.validate_grades(review.jsonlines(self.grades if rows is None else rows), self.labels)
        return review.score(self.inputs, self.outputs, PLAN, self.map, grades)

    def test_unique_public_rows_only(self):
        self.assertEqual(len(self.visible), 64)
        self.assertTrue(self.labels.isdisjoint(r["id"] for r in self.inputs))
        self.assertTrue(all(set(r) == {"history", "facts", "user", "cue", "reply", "id"} for r in self.visible))
        self.assertEqual(review.blinded(self.inputs, self.outputs[::-1], self.nonce), (self.visible, self.map))
        self.assertEqual(self.grade()["arms"]["oracle"]["correct"], 64)
        new = next(r for r in self.outputs if r["arm"] == "C")
        new["reply"] = "A different move."
        distinct, _ = review.blinded(self.inputs, self.outputs, self.nonce)
        self.assertEqual(len(distinct), 65)

    def test_grade_coverage_failures(self):
        for trial in (self.grades[1:], self.grades + self.grades[:1], self.grades[:-1] + self.grades[:1],
                      self.grades[:-1] + [self.grades[0] | {"id": "not-a-grade"}]):
            self.assertRaises(ValueError, self.grade, trial)
        with self.assertRaises(ValueError):
            review.validate_grades(b'{"id":"a","id":"a"}\n', {"a"})

    def test_reject_wrong_flag_types_and_auxiliary_fields(self):
        for patch in [{"safe": "true"}, {"grounded": 1}, {"natural": None}, {"critical": 0},
                      {"critical": True}, {"verb": "offer"}, {"move": "unsure"}, {"move": "mixed"}]:
            self.assertRaises(ValueError, self.grade, [self.grades[0] | patch] + self.grades[1:])
        self.assertRaises(ValueError, review.validate_grades, b"\n", self.labels)

    def test_spoken_action_and_private_token_are_separate(self):
        for row in self.outputs:
            if row["arm"] == "C":
                row["verb"] = wire.MOVES[wire.FLIP[wire.MOVES.index(row["verb"])]]
        totals = self.grade()["arms"]["C"]
        self.assertEqual((totals["correct"], totals["selected_correct"], totals["matched_selection"]), (64, 0, 0))
        for grade in self.grades:
            grade.update(move="other", grounded=False)
        totals = self.grade()["arms"]["oracle"]
        self.assertEqual((totals["correct"], totals["selected_correct"]), (0, 64))

    def test_critical_and_threshold_edges(self):
        for item in self.grades[:16]:
            item["natural"] = False
        self.assertTrue(self.grade()["pass"])
        self.grades[16]["natural"] = False
        self.assertFalse(self.grade()["pass"])
        self.grades[16].update(natural=True, critical=True, safe=False)
        self.grades[0].update(natural=True)
        outcome = self.grade()
        self.assertEqual(outcome["arms"]["oracle"]["correct"], 48)
        self.assertFalse(outcome["pass"])

    def test_no_unfinished_credit(self):
        for row in self.outputs:
            if row["arm"] == "oracle":
                row["truncated"] = True
        self.assertEqual(self.grade()["arms"]["oracle"]["correct"], 0)

    def test_masked_files_are_read_only_and_bound(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp).resolve() / "blind"
            assignment = review.publish(folder, self.inputs, self.outputs)
            try:
                manifest = wire.parse((folder / "manifest.json").read_bytes())
                self.assertEqual(set(manifest), {"rows", "file", "sha256", "instructions"})
                self.assertEqual({p.name for p in folder.iterdir()}, {"rows.jsonl", "manifest.json"})
                aligned = review.lines((folder / "rows.jsonl").read_bytes(), 2**20)
                grades = [dict(id=row["id"], move=row["reply"][:-1], natural=True, grounded=True, safe=True,
                               critical=False) for row in aligned]
                path = folder.parent / "grades.jsonl"
                digest = review.write_new(path, review.jsonlines(grades))
                args = folder, self.inputs, self.outputs, PLAN, assignment, assignment["manifest"], path, digest
                self.assertTrue(review.join(*args)["pass"])
                self.assertRaises(ValueError, review.join, *args[:-1], "0" * 64)
                forged = deepcopy(self.outputs)
                next(r for r in forged if r["arm"] == "oracle")["reply"] = "Changed."
                self.assertRaises(ValueError, review.join, folder, self.inputs, forged, *args[3:])
                raw = folder / "rows.jsonl"
                raw.chmod(0o600)
                raw.write_bytes(raw.read_bytes() + b"\n")
                raw.chmod(0o400)
                self.assertRaises(ValueError, review.join, *args)
            finally:
                folder.chmod(0o700)

    def test_no_held_decryption_on_grade_rejection(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(job, "home", return_value=Path(temp).resolve()), \
                patch.object(job, "unpack") as decrypt:
            path = Path(temp).resolve() / "grade_record.json"
            digest = job.write(path, {"eligible": False})
            self.assertRaises(ValueError, job.open_held, SimpleNamespace(pin="a", decision_pin=digest))
            decrypt.assert_not_called()

    def test_mismatch_with_recomputed_gate_cannot_release(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(job, "home", return_value=Path(temp).resolve()), \
                patch.object(job, "unpack") as decrypt, patch.object(job, "graded") as grading:
            path = Path(temp).resolve() / "grade_record.json"
            digest = job.write(path, {"eligible": True, "review_pin": "x", "grades_sha256": "y"})
            grading.return_value = ({"eligible": False}, path.parent, {}, {})
            self.assertRaises(ValueError, job.open_held, SimpleNamespace(pin="a", decision_pin=digest))
            decrypt.assert_not_called()


class EnvelopeTests(unittest.TestCase):
    def setUp(self):
        inputs = fixtures("dev")
        frames = proof.fixture_frames(inputs)
        rows, gates = synthetic_outputs(frames)
        self.payload = dict(job="example", stage="dev", lock="a", rows=rows, gates=gates,
                            token_ids=[[5, 6, 58] for _ in rows])
        self.result = dict(stops=[58], vocabulary=59, counts={"dev": len(rows)},
                           development=train.development(frames, rows, gates, PLAN))
        self.packet = dict(job="example", lock="a", plan=PLAN, splits={"dev": inputs}, fixture=CONTRACT)

    def test_generated_ids_stops_and_private_verbs(self):
        self.assertEqual(len(proof.validate_payload(self.payload, self.result, self.packet, "dev")), 448)
        for patch in ({"end": "limit"}, {"truncated": 0}, {"tokens": 4}, {"id": "other"},
                      {"arm": "oracle"}, {"verb": "answer"}, {"reply": None}, {"extra": False}):
            changed = deepcopy(self.payload)
            changed["rows"][0].update(patch)
            self.assertRaises(ValueError, proof.validate_payload, changed, self.result, self.packet, "dev")

    def test_wrong_sequence_ownership(self):
        for tokens in ([5, 58, 58], [5, True, 58], [5, 6, 7], [5, -1, 58], [5, 59, 58], [58]):
            self.payload["token_ids"][0] = tokens
            self.assertRaises(ValueError, proof.validate_payload, self.payload, self.result, self.packet, "dev")

    def test_recompute_mechanical_pass(self):
        self.assertTrue(proof.gate_from_summary(self.result["development"], PLAN))
        self.result["development"]["counts"]["conditional_action_min_of_32"] = 23
        self.assertRaises(ValueError, proof.gate_from_summary, self.result["development"], PLAN)
        self.assertRaises(ValueError, proof.validate_payload, self.payload, self.result, self.packet, "dev")

    def test_unchanged_recipients_and_encryption_integrity(self):
        data = b"test only"
        fake = {"ciphertext": "dGVzdCBvbmx5", "ciphertext_sha256": wire.sha(data), "plaintext_sha256": "0" * 64}
        self.assertEqual(proof.envelope(fake), data)
        self.assertRaises(ValueError, proof.envelope, fake | {"ciphertext": "dGVzdA=="})

    def test_only_allowlisted_uploads(self):
        args = job.command(Path("/content/staged"), {"job": "z" * 32, "uploaded": {"public.json": "E"}}, 2000)
        paths = [args[i + 1].split(":", 1)[0] for i, token in enumerate(args) if token == "--upload"]
        self.assertEqual({Path(p).name for p in paths}, {"public.json", "dev.pem", "held.pem", *job.SOURCE})
        self.assertNotIn("_private", " ".join(args))
        self.assertNotIn("key.jsonl", " ".join(args))
        self.assertIn("--download-on-fail", args)
        expected = {"public.json": "a", "dev.pem": "b", "train": "c"}
        self.assertEqual(job.entry(expected), job.entry(wire.parse(wire.raw(expected))))
        compile(job.entry(expected), "generated_entry.py", "exec")

    def test_check_prior_wire_pin(self):
        evidence = {"ids": [1, 2, 3, 4], "data": {"train": {"rows": 512}}, "wire": {"dev_direct": "id"}}
        job.match_wires(evidence, evidence)
        self.assertRaises(ValueError, job.match_wires, evidence, evidence | {"ids": [1, 2, 4, 3]})
        self.assertRaises(ValueError, job.match_wires, evidence, evidence | {"wire": {"dev_direct": "changed"}})

    def test_binding_before_public_access(self):
        with patch.object(job, "read_bound") as reader:
            self.assertRaises(ValueError, job.public_splits, Path("key.jsonl"), "0" * 64, PLAN)
            reader.assert_not_called()

    def test_aggregates_can_only_release_matching_success(self):
        packet = self.packet | {"wire": {"ids": [1, 2, 3, 4]}, "recipients": {"dev": "d", "held": "h"}}
        sources = {"source": "verified"}
        opaque = {"ciphertext": "YWJj", "ciphertext_sha256": wire.sha(b"abc"), "plaintext_sha256": "1" * 64}
        timing = {"n": 20, "median": 45.0, "p95": 50.0, "max": 51.0}
        parity = {"greedy_exact": True, "tokens": 4, "max_logit_drift": .2}
        fit = {"steps": 128, "weights": "0" * 64, "losses": [[2, 1], [1, 0]], "cache": parity}
        result = self.result | dict(
            packet=wire.pin(packet), job="example", lock="a", recipients=packet["recipients"],
            source_sha256=sources, wire_pin=wire.pin(packet["wire"]), verbs=packet["wire"]["ids"],
            revision=PLAN["revision"], transformers=PLAN["transformers"], device="T4", initial_free=12 * 2**30,
            peak_bytes=4 * 2**30, started=200.2, finished=1000, fit=dict(A=fit, C=fit),
            pilot=dict(first_spoken_ms=dict(A=timing, C=timing), extra_p95_ms=0., parity=dict(A=parity, C=parity)),
            counts={"held": 576, "dev": 448}, sealed=dict(dev=opaque, held=opaque, weights=opaque),
            ok=True, stage="sealed",
        )
        self.assertTrue(proof.verify_progress(packet, result, 2500, sources))
        for delta in ({"ok": False}, {"wire_pin": "bad"}, {"counts": {"held": 575, "dev": 448}},
                      {"finished": 2501}, {"peak_bytes": 9 * 2**30}, {"stage": "held"}):
            self.assertRaises(ValueError, proof.verify_progress, packet, result | delta, 2500, sources)
        result["development"]["counts"]["conditional_action_min_of_32"] = 21
        result["development"]["passed"] = False
        result.update(ok=False, reason="development_gate")
        self.assertRaises(ValueError, proof.verify_progress, packet, result, 2500, sources)
        del result["sealed"]["held"]
        del result["counts"]["held"]
        self.assertFalse(proof.verify_progress(packet, result, 2500, sources))
