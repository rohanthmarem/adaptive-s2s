import re
import unittest
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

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
