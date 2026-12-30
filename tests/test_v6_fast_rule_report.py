import copy
import hashlib
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import v6_fast_rule as fast
from scripts import v6_fast_rule_report as report
from scripts import v6_fast_rule_timing as timing

if __package__:
    from .test_v6_fast_rule_timing import Clock, Tokenizer
else:
    from test_v6_fast_rule_timing import Clock, Tokenizer


class ShardTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(fast, "VOCAB", 8))
        self.embedding = (torch.arange(8192).view(8, 1024).float() / 8192).bfloat16()
        self.body = bytes(12) + self.embedding.view(torch.uint8).numpy().tobytes() + bytes(4)
        self.header = {
            "__metadata__": {"format": "pt"},
            "tail": {"dtype": "F32", "shape": [1], "data_offsets": [16396, 16400]},
            report.EMBEDDING: {"dtype": "BF16", "shape": [8, 1024], "data_offsets": [12, 16396]},
            "bias": {"dtype": "F32", "shape": [3], "data_offsets": [0, 12]},
        }
        self.index = {
            "metadata": {"total_size": len(self.body)},
            "weight_map": {k: report.SHARD for k in self.header if k != "__metadata__"},
        }
        self.ids = torch.tensor([0, 2, 7])

    def extract(self, sha=None):
        header = json.dumps(self.header).encode()
        header += b" " * (-len(header) % 8)
        binary = struct.pack("<Q", len(header)) + header + self.body
        with tempfile.TemporaryFile(buffering=0) as f:
            f.write(binary)
            f.seek(0)
            return report.selected_rows(
                f, self.index, self.ids, sha or hashlib.sha256(binary).hexdigest(), len(binary),
            )

    def test_pread_only_selected_bf16_rows_after_streaming_hash(self):
        with patch.object(os, "pread", wraps=os.pread) as pread:
            rows, info = self.extract()
        self.assertEqual(rows.dtype, torch.float16)
        self.assertTrue(torch.equal(rows, self.embedding[self.ids].half()))
        self.assertEqual(info["selected_bytes"], 6144)
        self.assertEqual(info["offset_in_file"], 20 + info["header_bytes"])
        self.assertEqual(
            [call.args[1:] for call in pread.call_args_list[2:]],
            [(2048, info["offset_in_file"] + 2048 * i) for i in self.ids.tolist()],
        )

    def test_digest_precedes_header_or_row_reads(self):
        with patch.object(os, "pread") as fetch:
            with self.assertRaisesRegex(ValueError, "digest"):
                self.extract("0" * 64)
            fetch.assert_not_called()

    def test_reject_bad_index_even_with_valid_shard(self):
        self.index["weight_map"]["bias"] = "different"
        with self.assertRaisesRegex(ValueError, "index"):
            self.extract()
        del self.index["weight_map"]["bias"]
        with self.assertRaisesRegex(ValueError, "index"):
            self.extract()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            json.loads('{"weight_map": {}, "weight_map": {}}', object_pairs_hook=report.unique)

    def test_reject_rehashed_wrong_dtype_shape_and_offsets(self):
        target = self.header[report.EMBEDDING]
        for change in (
            {"dtype": "F16"}, {"shape": [16, 512]}, {"data_offsets": [11, 16395]},
            {"data_offsets": [13, 16397]}, {"data_offsets": [12, 16397]},
        ):
            with self.subTest(change=change), patch.dict(target, change), self.assertRaises(ValueError):
                self.extract()

    def test_reject_truncated_tail_and_out_of_order_ids(self):
        for ids in ([1, 1], [2, 1], [-1, 2], [1, 8], []):
            self.ids = torch.tensor(ids, dtype=torch.int64)
            with self.assertRaisesRegex(ValueError, "selection"):
                self.extract()
        self.ids = torch.tensor([0, 1])
        self.body = self.body[:-1]
        with self.assertRaises(ValueError):
            self.extract()


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        clock = Clock()
        for module, key, value in (
            (timing, "ROWS", 4), (timing, "WARMUP", (0, 1)),
            (torch, "get_num_threads", lambda: 1), (torch, "get_num_interop_threads", lambda: 1),
            (timing, "time", clock), (fast, "time", clock), (report, "time", clock),
            (report, "committed", report.digest), (report, "sources", lambda: {"toy": True}),
            (report.chat, "tokenizer", Tokenizer), (report, "WORK", self.home),
            (report.job, "folder", lambda _: self.home),
        ):
            self.enterContext(patch.object(module, key, value))
        for key in ("COMPACT", "ATTEMPT", "RAW", "PACK", "PAIRED"):
            self.enterContext(patch.object(report, key, self.home / getattr(report, key).name))
        self.prompts = tuple(
            (("system", "Keep this rule."), ("user", f"synthetic-private {i}"),
             ("assistant", "Okay."), ("user", cue + "Is it time?"))
            for i, cue in enumerate(("", "[Private delivery: neutral]\n", "[Private delivery: sad]\n", ""))
        )
        self.enterContext(patch.object(report.data, "blind", return_value=self.prompts))
        self.table = timing._pack(self.prompts, Tokenizer())
        self.ids = fast.vocabulary(self.table)
        state = fast.rule.RuleReader(seed=fast.SEED).export()
        shuffled = fast.rule.RuleReader(seed=12).export()
        torch.save({"reader": [state, shuffled, shuffled], "shuffled": [shuffled] * 3}, self.home / "reader.pt")
        rows = torch.randn(len(self.ids), 1024, generator=torch.Generator().manual_seed(579)).half()
        metadata = {
            "revision": fast.REVISION, "shard_sha256": report.SHARD_SHA, "index_sha256": report.INDEX_SHA,
            "tensor": report.EMBEDDING, "selected_rows": len(self.ids), "packed_dtype": "float16",
            "layout": {"shape": [fast.VOCAB, fast.rule.EMBED], "dtype": "BF16"},
        }
        self.enterContext(patch.object(report, "extract", return_value=(rows, metadata)))
        self.binding = fast.compact_digest(self.ids, rows, state)
        self.policy = fast.FastRule(self.ids, rows, state, expected_sha256=self.binding)
        self.reference = np.array([
            self.policy.eager({k: v[i:i + 1] for k, v in self.table.items()}).item()
            for i in range(timing.ROWS)
        ], np.float32)
        self.enterContext(patch.object(
            report, "p44", return_value=({"job": "toy"}, self.table, self.ids, self.reference),
        ))

    def test_sealed_round_trip_and_untimed_verification(self):
        seal = report.pack()
        self.assertEqual(seal["binding"], self.binding)
        with self.assertRaisesRegex(ValueError, "Existing"):
            report.pack()
        with patch.object(report, "extract", side_effect=AssertionError("No backbone during timing")):
            result = report.run(False)
        self.assertTrue(result["same_host_exact"] and result["P44_action_parity"])
        self.assertFalse(result["promotion"] or result["relative_speed_pass"])
        self.assertNotIn("synthetic-private", report.RAW.read_text() + report.PAIRED.read_text())
        startup = result["measurement"]["startup"]
        self.assertEqual(startup["retrieval_ns"], 100000)
        self.assertEqual(startup["tokenizer_load_ns"], 100000)
        with patch.object(timing, "measure", side_effect=AssertionError("Unexpected second measurement")):
            self.assertEqual(report.run(True), result)
            with self.assertRaisesRegex(ValueError, "reserved"):
                report.run(False)

    def test_compact_integrity_and_exact_vocabulary(self):
        seal = report.pack()
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            report.retrieve(seal, self.ids[:-1])
        with report.COMPACT.open("ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "Changed"):
            report.run(False)
        with self.assertRaisesRegex(ValueError, "reserved"):
            report.run(False)

    def test_first_failed_pair_is_retained_without_retry_or_full_panel_claim(self):
        report.pack()
        original_read = fast.FastRule._read
        count = 0

        def altered(policy, *args):
            nonlocal count
            count += 1
            score = original_read(policy, *args)
            return score + 0.001 if count == 4 else score

        with patch.object(fast.FastRule, "_read", altered):
            result = report.run(False)
        self.assertFalse(result["same_host_exact"] or result["relative_speed_pass"] or result["P44_action_parity"])
        self.assertEqual(result["measurement"]["first_failure"]["index"], 1)
        self.assertEqual(len(report.read(report.RAW)["rows"]), 2)
        with self.assertRaisesRegex(ValueError, "reserved"):
            report.run(False)

    def test_cross_host_drift_and_action_flip_are_distinct_from_cpu_equality(self):
        report.pack()
        self.reference[0] = -1 if self.reference[0] > 0 else 1
        result = report.run(False)
        self.assertTrue(result["same_host_exact"])
        self.assertFalse(result["P44_action_parity"] or result["all_checks_and_speed"])
        for arm in "AB":
            drift = result["P44_T4_batch64_vs_CPU_batch1"][arm]
            self.assertEqual(drift["compared"], 4)
            self.assertEqual(drift["exact_logits"], 3)
            self.assertEqual(drift["action_mismatches"], 1)
            self.assertEqual(drift["first_mismatch_index"], 0)
            self.assertGreater(drift["abs_logit_delta"]["max"], 0)
        self.assertEqual(report.run(True), result)

    def test_strict_positive_boundary_and_finite_reference(self):
        rows = [{"A_logit": x, "B_logit": x, "action_match": True} for x in (0., -1., 0., 1.)]
        ref = np.array([-0.01, 0, 1e-20, 0.1], np.float32)
        drift = report.drift(rows, ref)["A"]
        self.assertEqual(drift["action_mismatches"], 1)
        self.assertEqual(drift["first_mismatch_index"], 2)
        for bad in (ref[:3], ref.astype(np.float64), ref * np.nan):
            with self.assertRaises(ValueError):
                report.drift(rows, bad)

    def test_forged_stage_order_summary_or_verdict_rejected(self):
        report.pack()
        report.run(False)
        raw = report.read(report.RAW)
        for change in (
            lambda r: r["rows"][0].update(B_gather_ns=1),
            lambda r: r["rows"][0].update(order="BA"),
            lambda r: r["warmup"][0].update(index=3),
            lambda r: r["summary"].update(completed_pairs=3),
            lambda r: r["startup"].update(bind_ns=0),
            lambda r: r["guards"]["cue"].update(A=False),
            lambda r: r.update(speedup=True),
        ):
            bad = copy.deepcopy(raw)
            change(bad)
            with self.assertRaises(ValueError):
                report.audit(bad, self.policy, self.table)

    def test_full_gate_needs_sum_and_tail_in_addition_to_median(self):
        report.pack()
        report.run(False)
        raw = report.read(report.RAW)
        for ns, accepted in (
            ((300000, 300000, 300000, 300000), True),
            ((300000, 300000, 300000, 500000), False),
            ((300000, 300000, 300000, 700000), False),
        ):
            for row, value in zip(raw["rows"], ns, strict=True):
                row.update(B_ns=value, B_post_tokenize_ns=value - 100000, B_gather_ns=value - 300000)
            raw["summary"] = timing._summary(raw["rows"])
            raw["speedup"] = accepted
            self.assertEqual(report.audit(raw, self.policy, self.table), accepted)

    def test_replay_checks_actual_margins_even_if_actions_match(self):
        report.pack()
        report.run(False)
        raw = report.read(report.RAW)
        raw["rows"][0]["A_logit"] += 0.01
        with self.assertRaisesRegex(ValueError, "untimed score"):
            report.replay(raw, self.policy, self.table, self.prompts, Tokenizer())
