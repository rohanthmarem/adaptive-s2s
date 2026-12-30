import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn

from scripts import v6_prefix_reuse as study


START = 15
STOPS = (16, 14)


def prompts():
    rows = []
    for i in (3, 1, 2, 0):
        history = [START, 1, 16, START, 2, *([4] * i), 16, START, 3, 16]
        for turn in (5, 6):
            rows.append(history + [START, turn, 16, START, 8])
    result = np.full((len(rows), 20), -1, np.int64)
    for i, row in enumerate(rows):
        result[i, :len(row)] = row
    return result


def cache_at(n):
    layers = []
    for i in range(24):
        if i % 4 == 3:
            data = torch.ones((1, 1, n, 2), dtype=torch.float16)
            layers.append(SimpleNamespace(is_initialized=True, keys=data, values=data.clone()))
        else:
            layers.append(SimpleNamespace(
                has_previous_state={0: True}, record_past=False, conv_kernel_size={0: 4},
                is_conv_states_initialized={0: True}, is_recurrent_states_initialized={0: True},
                conv_states={0: torch.ones((1, 2, 4), dtype=torch.float16)},
                recurrent_states={0: torch.zeros((1, 1, 2, 2))}, cumulative_length_linear=torch.tensor(n),
            ))
    return SimpleNamespace(layers=layers, offloading=False, steps=0, split=False)


class Decoder(nn.Module):
    def __init__(self, fault):
        super().__init__()
        self.fault = fault
        self.continuations = 0
        self.fresh_lengths = []

    def forward(self, *, inputs_embeds, use_cache, position_ids, cache):
        if not use_cache or torch.is_grad_enabled() or inputs_embeds.shape[0] != 1:
            raise AssertionError("Expected cached greedy singleton inference")
        n = inputs_embeds.shape[1]
        if cache is None:
            self.fresh_lengths.append(n)
            cache = cache_at(0)
        elif n > 1:
            self.continuations += 1
            cache.split = True
        else:
            cache.steps += 1
        offset = cache.layers[3].keys.shape[2]
        if position_ids.tolist() != [list(range(offset, offset + n))]:
            raise AssertionError("Incorrect absolute positions")
        tokens = int(inputs_embeds.argmax(-1).sum())
        state = tokens + int(cache.layers[0].recurrent_states[0].flatten()[0])
        for i, layer in enumerate(cache.layers):
            if i % 4 == 3:
                extra = torch.full((1, 1, n, 2), float(state), dtype=torch.float16)
                layer.keys = torch.cat((layer.keys, extra), 2)
                layer.values = torch.cat((layer.values, extra), 2)
            else:
                layer.conv_states[0].add_(1)
                layer.recurrent_states[0].fill_(state)
                layer.cumulative_length_linear.add_(n)
        if self.fault == "truncated":
            cache.layers[4].cumulative_length_linear.sub_(1)
        if self.fault == "bad_state" and cache.split:
            cache.layers[8].conv_states[0].fill_(float("nan"))
        hidden = torch.zeros_like(inputs_embeds)
        choice = 2 + state % 3
        if self.fault == "immediate" or (cache.steps == 3 and self.fault != "cap"):
            choice = STOPS[state % 2]
        hidden[:, -1, choice] = 1
        if self.fault == "nonfinite":
            hidden[:, -1, 0] = -float("inf")
        if cache.split:
            if self.fault == "short_b" and cache.steps == 1:
                hidden[:, -1, STOPS[0]] = 2
            if self.fault == "within":
                hidden[:, -1, 0] = 0.0625
            if self.fault == "outside":
                hidden[:, -1, 0] = 0.25
            if self.fault == "replay" and self.continuations == 3:
                hidden[:, -1, 0] = 0.01
        if self.fault == "close_flip" and cache.steps == 0:
            hidden[:, -1, 1] = 1.01 if cache.split else 0.99
        return SimpleNamespace(last_hidden_state=hidden, cache=None if self.fault == "missing" else cache)


class Toy(nn.Module):
    def __init__(self, fault=None):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.eye(17, dtype=torch.float16))
        self.head = nn.Linear(17, 17, bias=False, dtype=torch.float16)
        self.head.weight = self.embedding.weight
        self.model = Decoder(fault)
        self.eval().requires_grad_(False)

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.head


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.plain = prompts()
        lengths = (self.plain >= 0).sum(1)
        self.enterContext(patch.multiple(
            study, VOCAB=17, WIDTH=17, START=START, STOPS=STOPS, HISTORIES=2, CAP=5,
            POPULATION=(*self.plain.shape, int(lengths.sum()), int(lengths.max())),
            KV=(1, 2), CONV=(1, 2, 4), RECURRENT=(1, 1, 2, 2),
        ))

    def trial(self, fault=None):
        model = Toy(fault)
        with patch.object(study, "_model", return_value=None):
            record = study.run(model, self.plain, stops=STOPS)
        record = json.loads(json.dumps(record, allow_nan=False))
        self.assertEqual(study.check(record, self.plain, stops=STOPS), record["summary"])
        return record

    def test_stratified_original_order_and_whole_history_boundary(self):
        lengths, sample, selection = study._select(self.plain, STOPS)
        self.assertEqual(sample, [(10, 2, 3), (12, 0, 1)])
        self.assertEqual(selection["eligible"], 4)
        for cut, i, j in sample:
            self.assertEqual(cut, lengths[i] - 5)
            np.testing.assert_array_equal(self.plain[i, :cut], self.plain[j, :cut])
            self.assertEqual(self.plain[i, cut], START)
            self.assertNotEqual(self.plain[i, cut + 1], self.plain[j, cut + 1])

    def test_reject_labels_holes_wrong_roles_stops_and_nonshared_turns(self):
        hole = self.plain.copy()
        hole[0, 1] = -1
        role = self.plain.copy()
        role[2, 0] = 3
        no_alternates = self.plain.copy()
        no_alternates[1::2] = no_alternates[::2]
        for bad in ({"plain": self.plain}, self.plain.astype(np.int32), self.plain[:-1], role, hole, no_alternates):
            with self.assertRaises(ValueError):
                study._select(bad, STOPS)
        with self.assertRaises(ValueError):
            study._select(self.plain, STOPS[::-1])

    def test_fork_does_not_share_any_mutable_native_state(self):
        lm, cache = Toy(), cache_at(9)
        key = tuple(self.plain[6, :9].tolist())
        source = study._Prefix(lm, key, cache, torch.device("cpu"))
        a, b = tuple(self.plain[6]), tuple(self.plain[7])
        source.controls(lm, a, tuple(self.plain[0]))
        one, two = source.fork(lm, a), source.fork(lm, b)
        for x, y in zip(study._parts(one), study._parts(two), strict=True):
            self.assertNotEqual(x.untyped_storage().data_ptr(), y.untyped_storage().data_ptr())
            x.zero_()
        one.layers[0].has_previous_state[0] = False
        self.assertTrue(two.layers[0].has_previous_state[0])
        self.assertEqual(study._seal(tuple(study._parts(two))), source.digest)
        source.verify()

    def test_changed_weights_prefix_storage_or_owner_fails(self):
        lm, cache = Toy(), cache_at(9)
        source = study._Prefix(lm, (1,) * 9, cache, torch.device("cpu"))
        for owner, tokens in ((Toy(), (1,) * 10), (lm, (1,) * 9), (lm, (2,) * 10)):
            with self.assertRaises(ValueError):
                source.fork(owner, tokens)
        lm.embedding.weight.add_(1)
        with self.assertRaises(ValueError):
            source.fork(lm, (1,) * 10)
        cache.layers[3].keys.zero_()
        with self.assertRaisesRegex(ValueError, "Resident"):
            source.verify()

    def test_shallow_alias_is_a_hard_error(self):
        cache = cache_at(9)
        with patch.object(study, "copy", SimpleNamespace(deepcopy=lambda x, memo: copy.copy(x))):
            with self.assertRaisesRegex(ValueError, "shares"):
                study._clone(cache, tuple(study._parts(cache)))

    def test_metadata_alias_fails_even_with_fully_disjoint_tensors(self):
        cache = cache_at(9)
        def share_flags(x, memo):
            branch = copy.deepcopy(x, memo)
            branch.layers[1].has_previous_state = x.layers[1].has_previous_state
            return branch

        with patch.object(study, "copy", SimpleNamespace(deepcopy=share_flags)):
            with self.assertRaisesRegex(ValueError, "shares"):
                study._clone(cache, tuple(study._parts(cache)))

    def test_replay_alternate_turn_and_full_accounting(self):
        result = self.trial()
        self.assertEqual(result["forward_calls"], 5 + 2 * (1 + 2 * (8 + 4) + 3 + 4))
        self.assertEqual(result["summary"]["interrupted"], 2)
        self.assertEqual(result["summary"]["exact_sequences"], 4)
        self.assertEqual(result["summary"]["compared_logits"], 4 * 4 * 17)
        self.assertTrue(result["summary"]["numerical_parity"])
        self.assertFalse(result["summary"]["promotion"])
        for history in result["histories"]:
            self.assertTrue(all(history["controls"].values()))
            self.assertEqual(history["partial_tokens"], 3)
            self.assertEqual(history["replay_tokens"], 4)
            self.assertNotIn("choices", history)
            self.assertNotIn("logits", history)

    def test_first_stop_is_not_claimed_as_interruption_and_cap_is_retained(self):
        instant = self.trial("immediate")
        self.assertEqual(instant["summary"]["interrupted"], 0)
        self.assertEqual(instant["summary"]["B_tokens"], 4)
        self.assertEqual(instant["warmup_forwards"], 3)
        censored = self.trial("cap")
        self.assertEqual(censored["summary"]["A_capped"], 4)
        self.assertEqual(censored["summary"]["B_capped"], 4)
        self.assertEqual(censored["forward_calls"], 5 + 2 * (1 + 2 * (10 + 4) + 3 + 5))

    def test_comparable_context_and_tolerance_are_independent_of_id_gate(self):
        within = self.trial("within")["summary"]
        self.assertEqual(within["max_abs"], 0.0625)
        self.assertTrue(within["numerical_parity"])
        flip = self.trial("close_flip")
        self.assertEqual(flip["summary"]["status"], "numerical_mismatch")
        self.assertEqual(flip["summary"]["exact_sequences"], 0)
        self.assertEqual(flip["summary"]["outside_tolerance"], 0)
        self.assertEqual(flip["summary"]["compared_logits"], 4 * 17)
        self.assertGreater(flip["wall_ns"], 0)
        self.assertFalse(flip["summary"]["speedup"])

    def test_off_target_logit_failure_preserves_all_paired_times(self):
        result = self.trial("outside")
        self.assertEqual(result["summary"]["status"], "numerical_mismatch")
        self.assertEqual(result["summary"]["exact_sequences"], 4)
        self.assertEqual(result["summary"]["outside_tolerance"], 16)
        for history in result["histories"]:
            for pair in history["pairs"]:
                self.assertTrue(all(t > 0 for t in pair["B_ns"]))

    def test_different_stop_lengths_are_valid_measured_negatives(self):
        result = self.trial("short_b")
        self.assertEqual(result["summary"]["status"], "numerical_mismatch")
        self.assertEqual(result["summary"]["interrupted"], 0)
        self.assertEqual(result["summary"]["union_tokens"], 16)
        self.assertEqual(result["summary"]["matching_tokens"], 4)
        self.assertEqual(result["summary"]["compared_logits"], 8 * 17)
        self.assertEqual(result["summary"]["A_tokens"], 16)
        self.assertEqual(result["summary"]["B_tokens"], 8)

    def test_malformed_cache_or_same_path_replay_fails(self):
        for fault in ("missing", "truncated", "nonfinite", "bad_state", "replay"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.trial(fault)

    def test_wall_budget_validated_before_any_forward(self):
        for budget in (0, -1, True, 301):
            with self.assertRaises(ValueError):
                study.run(Toy(), self.plain, stops=STOPS, budget_s=budget)
        clock = SimpleNamespace(perf_counter_ns=Mock(side_effect=[0, 0, 0, 0, 0, 10**10]))
        with patch.object(study, "_model"), patch.object(study, "time", clock):
            with self.assertRaises(TimeoutError):
                study.run(Toy(), self.plain, stops=STOPS, budget_s=1)

    def test_break_even_requires_strict_savings_including_prefix_seal(self):
        result = self.trial()
        for h in result["histories"]:
            h["ready_ns"] = 100
            for p in h["pairs"]:
                p["A_ns"] = [10, 40, 12]
                p["B_ns"] = [2, 2, 2]
        summary = study._summary(result["histories"])
        self.assertEqual(summary["break_even_uses_by_history"], [11, 11])
        self.assertTrue(summary["warm_speed_gate"])
        self.assertEqual(summary["two_uses_B_charged_ns"], 208)
        result["histories"][0]["pairs"][0]["B_ns"] = [23, 23, 23]
        self.assertIsNone(study._summary(result["histories"])["break_even_uses_by_history"][0])

    def test_checker_rejects_unreplayable_evidence_and_wrong_source(self):
        result = self.trial()
        for mutate in (
            lambda r: r.update(forward_calls=1),
            lambda r: r.update(wall_ns=1),
            lambda r: r["histories"].pop(),
            lambda r: r["histories"][0].update(prefix_tokens=1),
            lambda r: r["histories"][0].update(resident_bytes=1),
            lambda r: r["histories"][0]["controls"].update(clone_identity=False),
            lambda r: r["histories"][0]["pairs"][0].update(fork_ns=[1, 2]),
            lambda r: r["histories"][0]["pairs"][0].update(orders=["AB"] * 3),
            lambda r: r["histories"][0]["pairs"][0].update(A_stop=None),
            lambda r: r["histories"][0]["pairs"][0].update(outside_tolerance=1),
            lambda r: r["summary"].update(promotion=True),
        ):
            bad = copy.deepcopy(result)
            mutate(bad)
            with self.assertRaises(ValueError):
                study.check(bad, self.plain, stops=STOPS)
        with self.assertRaises(ValueError):
            study.check(result, self.plain[::-1], stops=STOPS)
