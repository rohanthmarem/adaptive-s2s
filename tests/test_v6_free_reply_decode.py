import json
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from inkling_duplex.reversal import Reversal
from scripts import v6_free_reply_decode as worker


STOPS = (7, 11)
VOCAB = 17


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Module() for _ in range(24))
        for block in self.layers[-2:]:
            block.mlp = nn.Module()
            down = nn.Linear(VOCAB, VOCAB, bias=False, dtype=torch.float16)
            down.weight.detach().copy_(torch.eye(VOCAB))
            block.mlp.down_proj = down
        self.prefills = []
        self.fault = None

    def forward(self, *, inputs_embeds, use_cache, cache):
        if not use_cache or torch.is_grad_enabled():
            raise AssertionError("Only cached inference is allowed")
        ids = inputs_embeds.argmax(-1)
        if cache is None:
            self.prefills.append(ids.tolist())
        elif ids.shape[1] != 1 or (self.fault != "nonfinite" and not torch.equal(ids[:, 0], cache)):
            raise AssertionError("A cache must receive exactly its next greedy tokens")
        x = inputs_embeds.roll(1, -1)
        if self.fault == "tie":
            x.zero_()
        if self.fault == "batch" and len(ids) > 1:
            x = x.roll(1, -1)
        if self.fault == "large" and len(ids) > 16:
            x = x.roll(1, -1)
        if self.fault == "replay" and len(self.prefills) == 2 and cache is not None:
            x[-1] = x[-1].roll(1, -1)
        for i in (22, 23):
            x = self.layers[i].mlp.down_proj(x)
        if self.fault == "truncated":
            x = x[:, -1:]
        return SimpleNamespace(
            last_hidden_state=x,
            cache=None if self.fault == "cache" else x[:, -1].argmax(-1),
        )


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Decoder()
        self.embed = nn.Embedding.from_pretrained(torch.eye(VOCAB, dtype=torch.float16))
        self.head = nn.Linear(VOCAB, VOCAB, bias=False, dtype=torch.float16)
        self.head.weight = self.embed.weight
        self.eval().requires_grad_(False)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head


def expected(rows, cap, stops):
    result = np.full((len(rows), cap), -1, np.int64)
    for i, row in enumerate(rows):
        x = int(row[row >= 0][-1])
        for j in range(cap):
            x = (x + 1) % VOCAB
            result[i, j] = x
            if x in stops:
                break
    return result


class DecodeTests(unittest.TestCase):
    def setUp(self):
        self.lm = Toy()
        self.rows = np.array([
            [5, 2, 6], [10, -1, -1], [2, 6, -1], [3, 4, 2], [1, 0, -1], [12, -1, -1],
        ], np.int64)

    def test_native_trajectory_and_input_order_even_with_reversed_strides(self):
        rows = self.rows[::-1]
        rows.setflags(write=False)
        original = rows.copy()
        generated, report = worker.decode(self.lm, rows, stops=STOPS, cap=6)
        self.assertEqual(generated.dtype, np.int64)
        np.testing.assert_array_equal(generated, expected(original, 6, STOPS))
        np.testing.assert_array_equal(rows, original)
        self.assertEqual(self.lm.model.prefills[:4], [
            [[12], [10]], [[12], [10]], [[1, 0], [2, 6]], [[3, 4, 2], [5, 2, 6]],
        ])
        self.assertEqual(report["groups"], 3)
        self.assertEqual(report["replay"]["rows"], 2)
        self.assertTrue(report["replay"]["exact"])
        self.assertEqual(report["comparison"]["native"]["groups"], len(rows))

    def test_both_stops_first_or_last_and_no_tokens_after_stop(self):
        rows = np.array([[10], [6], [5], [3], [14]], np.int64)
        generated, report = worker.decode(self.lm, rows, stops=list(STOPS), cap=4)
        np.testing.assert_array_equal(generated, [
            [11, -1, -1, -1], [7, -1, -1, -1], [6, 7, -1, -1], [4, 5, 6, 7], [15, 16, 0, 1],
        ])
        self.assertEqual(report["tokens"], 12)
        self.assertEqual(report["stops"], {"7": 3, "11": 1})
        self.assertEqual(report["capped"], 1)
        self.assertEqual(report["computed_slots"], 20)
        self.assertEqual(report["inactive_slots"], 8)
        self.assertEqual(report["comparison"]["panel_vs_native"]["exact_tokens"], 12)

    def test_full_head_last_position_and_unsuppressed_first_argmax_on_tie(self):
        self.lm.model.fault = "tie"
        shapes = []
        self.lm.head.register_forward_pre_hook(lambda _, args: shapes.append(tuple(args[0].shape)))
        generated, report = worker.decode(self.lm, self.rows, stops=(0, 5))
        self.assertTrue(all(len(x) == 2 and x[1] == VOCAB for x in shapes))
        self.assertEqual(generated.shape, (len(self.rows), 48))
        self.assertTrue((generated[:, 0] == 0).all() and (generated[:, 1:] == -1).all())
        self.assertEqual(report["tokens"], len(self.rows))
        self.assertEqual(report["forward_steps"], report["groups"])
        self.assertIsNone(report["later_token_s"])

    def test_batch_limit_sparse_stop_polling_and_accounted_tail(self):
        rows = np.zeros((25, 1), np.int64)
        generated, report = worker.decode(self.lm, rows, stops=(10, 11), cap=12)
        np.testing.assert_array_equal(generated, expected(rows, 12, (10, 11)))
        self.assertEqual((report["groups"], report["max_group"]), (2, 24))
        self.assertEqual(report["replay"]["rows"], 24)
        self.assertLess(report["polls"], report["forward_steps"])
        self.assertEqual(report["tokens"] + report["inactive_slots"], report["computed_slots"])
        self.assertLessEqual(report["inactive_slots"], 3 * len(rows))
        self.assertEqual(report["comparison"]["native"]["tokens"], 160)

    def test_replay_checks_later_tokens_and_every_row(self):
        self.lm.model.fault = "replay"
        with self.assertRaisesRegex(ValueError, "replay"):
            worker.decode(self.lm, np.array([[1], [2]], np.int64), stops=STOPS, cap=5)
        self.assertEqual(len(self.lm.model.prefills), 2)

    def test_first_sixteen_are_original_rows_and_not_the_length_sorted_prefix(self):
        rows = np.full((20, 3), -1, np.int64)
        rows[:16, :2] = np.stack([np.arange(16), np.full(16, 3)], axis=1)
        rows[16:, 0] = 10
        _, stats = worker.decode(self.lm, rows, stops=STOPS, cap=5, batch=3)
        comparison = stats["comparison"]
        self.assertEqual(comparison["rows"], 16)
        self.assertEqual(comparison["native"]["tokens"], 64)
        self.assertEqual(comparison["grouped"]["groups"], 6)
        self.assertEqual(self.lm.model.prefills[-16:], [[r[:2].tolist()] for r in rows[:16]])
        self.assertEqual(comparison["grouped_vs_native"]["exact_sequences"], 16)

    def test_drift_reports_union_of_generated_positions_without_rewriting(self):
        self.lm.model.fault = "batch"
        generated, stats = worker.decode(self.lm, np.array([[5], [5]], np.int64), stops=STOPS, cap=4)
        np.testing.assert_array_equal(generated, [[7, -1, -1, -1], [7, -1, -1, -1]])
        comparison = stats["comparison"]
        for label in ("panel_vs_native", "grouped_vs_native"):
            evidence = comparison[label]
            self.assertEqual(evidence["exact_sequences"], 0)
            self.assertEqual(evidence["sequences"], 2)
            self.assertEqual(evidence["exact_tokens"], 0)
            self.assertEqual(evidence["tokens"], 4)
        self.assertEqual(comparison["panel_vs_grouped"]["exact_sequences"], 2)

    def test_subset_grouping_can_differ_from_actual_panel_grouping(self):
        self.lm.model.fault = "large"
        rows = np.zeros((17, 1), np.int64)
        generated, stats = worker.decode(self.lm, rows, stops=STOPS, cap=1)
        self.assertTrue((generated == 2).all())
        sample = stats["comparison"]
        self.assertEqual(sample["grouped_vs_native"]["exact_sequences"], 16)
        self.assertEqual(sample["panel_vs_native"]["exact_sequences"], 0)
        self.assertEqual(sample["panel_vs_grouped"]["exact_sequences"], 0)

    def test_json_only_aggregate_and_clock_identities(self):
        _, report = worker.decode(self.lm, self.rows, stops=STOPS, cap=3)
        encoded = json.dumps(report, allow_nan=False)
        self.assertEqual(report, json.loads(encoded))
        comparison = report["comparison"]
        grouped, native = comparison["grouped"], comparison["native"]
        for trial in (report, grouped, native):
            self.assertGreater(trial["first_token_s"], 0)
            self.assertGreater(trial["later_token_s"], 0)
            self.assertGreater(trial["ttft_s"]["p50"], 0)
            self.assertLessEqual(trial["ttft_s"]["p95"], trial["ttft_s"]["max"])
            self.assertAlmostEqual(trial["tokens_per_s"], trial["tokens"] / trial["elapsed_s"])
            self.assertAlmostEqual(trial["rows_per_s"], trial["rows"] / trial["elapsed_s"])
            self.assertFalse(any(isinstance(x, list) for x in trial.values()))
        self.assertAlmostEqual(comparison["native_over_grouped_wall"], native["elapsed_s"] / grouped["elapsed_s"])
        self.assertAlmostEqual(comparison["grouped_over_native_tokens_per_s"], grouped["tokens_per_s"] / native["tokens_per_s"])

    def test_supplied_reversal_branch_changes_only_the_bound_model(self):
        adapter = Reversal(self.lm, seed=3).eval().requires_grad_(False)
        branch = adapter.branches["23"]
        branch.a.zero_()
        branch.a[0, 3] = 1
        branch.b[11, 0] = 2
        rows = np.array([[2], [2]], np.int64)
        bound, report = worker.decode(adapter.bind(self.lm), rows, stops=STOPS, cap=3)
        base, _ = worker.decode(self.lm, rows, stops=STOPS, cap=3)
        np.testing.assert_array_equal(bound, [[11, -1, -1], [11, -1, -1]])
        np.testing.assert_array_equal(base, [[3, 4, 5], [3, 4, 5]])
        self.assertEqual(report["comparison"]["panel_vs_native"]["exact_sequences"], 2)

    def test_bad_inputs_rejected_before_prefill(self):
        for rows in (
            {"ids": self.rows, "tag": 1}, self.rows.astype(np.int32), np.ma.array(self.rows),
            self.rows[:0], self.rows[0], np.zeros((1, 257), np.int64),
            np.array([[0, -2]]), np.array([[-1]]), np.array([[1, -1, 1]]), np.array([[VOCAB]]),
        ):
            with self.assertRaises(ValueError):
                worker.decode(self.lm, rows, stops=STOPS)
        for kwargs in (
            {"stops": (1, 1)}, {"stops": (-1, 11)}, {"stops": (7, VOCAB)}, {"stops": (7,)},
            {"stops": (True, 2)}, {"cap": True}, {"cap": 0}, {"cap": 49}, {"batch": 0}, {"batch": 25},
        ):
            with self.assertRaises(ValueError):
                worker.decode(self.lm, self.rows, **({"stops": STOPS} | kwargs))
        self.assertEqual(self.lm.model.prefills, [])

    def test_missing_cache_invalid_state_or_changed_projection_fails(self):
        for fault in ("cache", "truncated"):
            self.lm.model.fault = fault
            with self.assertRaises(ValueError):
                worker.decode(self.lm, self.rows[:1], stops=STOPS)
        self.lm.model.fault = None
        self.lm.head.register_forward_hook(lambda _, args, out: out[:, :-1])
        with self.assertRaises(ValueError):
            worker.decode(self.lm, self.rows, stops=STOPS)

    def test_reject_unselected_nonfinite_logits_even_between_polls(self):
        for value in (-float("inf"), float("nan"), float("inf")):
            lm = Toy()
            lm.model.fault = "nonfinite"
            seen = 0

            def inject(_, args, out):
                nonlocal seen
                seen += 1
                if seen == 2:
                    out[0, -1] = value

            lm.head.register_forward_hook(inject)
            with self.assertRaisesRegex(ValueError, "finite"):
                worker.decode(lm, np.array([[1], [2]], np.int64), stops=STOPS, cap=4)

    def test_unfrozen_model_or_detached_head_fails(self):
        for lm in (Toy().train(), Toy().requires_grad_(True), Toy().float()):
            with self.assertRaises(ValueError):
                worker.decode(lm, self.rows, stops=STOPS)
        self.lm.head.weight = nn.Parameter(self.lm.embed.weight.clone(), requires_grad=False)
        with self.assertRaises(ValueError):
            worker.decode(self.lm, self.rows, stops=STOPS)
