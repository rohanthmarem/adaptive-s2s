import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from inkling_duplex.rule_reader import RuleReader
from scripts import v6_fast_rule as fast
from scripts import v6_fast_rule_timing as timing
from scripts import v6_grounded_inputs as parser


class Tokenizer:
    codes = {"<|im_start|>": 256, "<|im_end|>": 257}

    def __init__(self):
        self.calls = 0

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected special tokens")
        self.calls += 1
        parts = list(re.finditer(r"<\|im_start\|>|<\|im_end\|>|.", text, re.DOTALL))
        return SimpleNamespace(
            ids=[self.codes[m[0]] if m[0] in self.codes else ord(m[0]) for m in parts],
            offsets=[m.span() for m in parts],
        )

    def decode(self, ids, *, skip_special_tokens):
        if skip_special_tokens:
            raise AssertionError("Missing special tokens")
        markers = {v: k for k, v in self.codes.items()}
        return "".join(markers[t] if t in markers else chr(t) for t in ids)


class Clock:
    def __init__(self):
        self.ns = 0

    def perf_counter_ns(self):
        self.ns += 100_000
        return self.ns

    def process_time_ns(self):
        return self.ns // 2


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.prompts = tuple(
            (
                ("system", "Keep this rule."),
                ("user", f"synthetic-private {i}"),
                ("assistant", "Okay."),
                ("user", cue + "Is it time?"),
            )
            for i, cue in enumerate(("", "[Private delivery: neutral]\n", "[Private delivery: sad]\n", ""))
        )
        probe = Tokenizer()
        self.table = parser.pack(
            self.prompts, lambda text: probe.encode(text, add_special_tokens=False), 192
        )
        self.tokenizer = Tokenizer()
        ids = fast.vocabulary(self.table)
        state = RuleReader(seed=296311).export()
        rows = torch.randn(len(ids), 1024, generator=torch.Generator().manual_seed(579)).half()
        digest = fast.compact_digest(ids, rows, state)
        self.policy = fast.FastRule(ids, rows, state, expected_sha256=digest)
        clock = Clock()
        for module, attr, value in (
            (timing, "ROWS", 4), (timing, "WARMUP", (0, 1)),
            (timing, "time", clock), (fast, "time", clock), (torch, "get_num_threads", lambda: 1),
        ):
            self.enterContext(patch.object(module, attr, value))

    def measure(self, retrieval_ns=222):
        result = timing.measure(
            self.policy, self.table, self.prompts, self.tokenizer,
            retrieval_ns=retrieval_ns, tokenizer_load_ns=333,
        )
        encoded = json.dumps(result, allow_nan=False)
        self.assertNotIn("synthetic-private", encoded)
        self.assertEqual(result, json.loads(encoded))
        return result

    def test_real_parser_boundaries_all_cues_and_stage_accounting(self):
        self.assertEqual(self.table["cue"].tolist(), [2, 0, 1, 2])
        result = self.measure()
        self.assertEqual(result["status"], "passed")
        self.assertTrue(result["parity_pass"])
        self.assertFalse(result["speedup"])
        self.assertEqual(result["identity"]["before"], result["identity"]["after"])
        self.assertEqual(self.tokenizer.calls, 1 + 4 + 4 + 8)
        self.assertEqual(result["parser_rows"], 4)
        self.assertEqual([row["order"] for row in result["rows"]], ["AB", "BA", "AB", "BA"])
        self.assertEqual(result["startup"]["retrieval_ns"], 222)
        self.assertEqual(result["startup"]["tokenizer_load_ns"], 333)
        self.assertEqual(result["startup"]["first_call_ns"], {"A": 400000, "B": 400000})
        self.assertEqual(result["environment"]["embedding"], "float16")
        self.assertEqual(result["environment"]["activation"], "float32")
        self.assertEqual(result["environment"]["sequence_width"], 192)
        self.assertEqual(set(result["guards"]), {"unknown", "padding", "cue", "span", "extra"})
        for check in result["guards"].values():
            self.assertEqual(check, {"A": True, "B": True})
        for row in result["rows"]:
            self.assertEqual(row["B_ns"], 400000)
            self.assertEqual(row["B_tokenize_ns"], 100000)
            self.assertEqual(row["B_validate_remap_ns"], 100000)
            self.assertEqual(row["B_gather_ns"], 100000)
            self.assertEqual(row["B_reader_ns"], 100000)
            self.assertEqual(row["B_post_tokenize_ns"], 300000)
            self.assertEqual(row["A_logit"], row["B_logit"])
        self.assertEqual(result["summary"]["exact_logits"], 4)
        self.assertEqual(result["summary"]["timed_calls"], 8)
        self.assertEqual(result["summary"]["B_ms"]["p95"], 0.4)

    def test_paired_median_uses_all_rows_and_preserves_both_orders_and_tail(self):
        records = []
        for i, (a, b) in enumerate(((1, 2), (2, 1), (8, 1), (40, 1))):
            records.append({
                "order": "AB" if i % 2 == 0 else "BA",
                "A_ns": a * 1_000_000, "B_ns": b * 1_000_000,
                "A_post_tokenize_ns": a * 500_000, "B_post_tokenize_ns": b * 500_000,
                "abs_logit_delta": 0, "action_match": True,
            })
        summary = timing._summary(records)
        self.assertEqual(summary["wall"]["median_A_over_B"], 5.0)
        self.assertEqual(summary["wall"]["by_order"]["AB"]["median_A_over_B"], 4.25)
        self.assertEqual(summary["wall"]["by_order"]["BA"]["median_A_over_B"], 21.0)
        self.assertEqual(summary["wall"]["slower"], 1)
        self.assertEqual(summary["wall"]["worst_regression_ms"], 1)
        self.assertAlmostEqual(summary["B_ms"]["p95"], 1.85)

    def test_round_trip_failure_keeps_receipt_without_scoring(self):
        with patch.object(self.tokenizer, "decode", return_value="synthetic-private"):
            result = self.measure()
        self.assertEqual(result["first_failure"]["code"], "tokenizer_round_trip")
        self.assertEqual(result["rows"], [])
        self.assertFalse(result["parity_pass"])

    def test_raw_missing_cue_is_never_replaced_with_neutral(self):
        self.table["cue"][3] = 0
        result = self.measure()
        self.assertEqual(result["first_failure"]["code"], "parser_mismatch")
        self.assertEqual(result["warmup"], [])
        self.assertEqual(result["summary"]["timed_calls"], 0)

    def test_first_drift_keeps_failed_pair_and_does_not_reroll(self):
        calls = 0
        original = self.policy._read

        def changed(*args):
            nonlocal calls
            calls += 1
            normal = original(*args)
            return normal + 0.0001 if calls == 4 else normal

        with patch.object(self.policy, "_read", changed):
            result = self.measure()
        self.assertEqual(result["status"], "parity_failed")
        self.assertEqual(result["first_failure"]["index"], 1)
        self.assertEqual(result["summary"]["completed_pairs"], 2)
        self.assertGreater(result["rows"][-1]["abs_logit_delta"], 0)
        self.assertEqual(calls, 4)
        self.assertFalse(result["speedup"])

    def test_invalid_runtime_and_missing_retrieval_accounting_are_rejected(self):
        for value in (-1, 0, True, None):
            self.assertEqual(self.measure(value)["first_failure"]["stage"], "preflight")
        with patch.object(torch, "get_num_threads", return_value=2):
            self.assertEqual(self.measure()["first_failure"]["stage"], "preflight")
        self.assertEqual(self.tokenizer.calls, 0)
