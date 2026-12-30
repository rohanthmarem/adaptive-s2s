import json
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

try:
    from scripts import v6_action_prefix_timing as timing
except ModuleNotFoundError as missing:
    if missing.name != "scripts":
        raise
    import v6_action_prefix_timing as timing


def prompts(count=512, length=129, end=127):
    ids = np.full((count, 192), -1, dtype=np.int64)
    ids[:, :length] = np.arange(length) % 63 + 1
    if count > 1:
        ids[:, 0] = np.arange(count)
    prior = np.zeros_like(ids, dtype=bool)
    current = np.zeros_like(prior)
    prior[:, 1:3] = True
    current[:, end - 2:end] = True
    return {"ids": ids, "prior": prior, "current": current, "cue": np.arange(count, dtype=np.int64) % 3}


def features(row):
    hidden = torch.zeros((1, 192, 2), dtype=torch.float16)
    hidden[:, :129] = 0.5
    return {
        "hidden": hidden,
        "lengths": torch.tensor([129]),
        **{k: torch.tensor(row[k]) for k in ("cue", "prior", "current")},
    }


class Clock:
    def __init__(self):
        self.ns = 0

    def synchronize(self):
        self.ns += 100_000

    def perf_counter_ns(self):
        return self.ns

    def process_time_ns(self):
        return self.ns // 2


class Scalar:
    shape = (1,)
    dtype = torch.float32

    def __init__(self, clock, value):
        self.clock = clock
        self.value = value

    def item(self):
        self.clock.ns += 400_000
        return float(np.float32(self.value))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.zeros((27084, 1), dtype=torch.float16))

    def get_input_embeddings(self):
        return self.embedding


class Reader(nn.Module):
    pooling = "attention"

    def __init__(self):
        super().__init__()
        self.values = nn.Parameter(torch.zeros(20495), requires_grad=False)

    def export(self):
        return {"weights": self.values.detach().clone()}

    def forward(self, cue, **kwargs):
        return (cue.float() - 1) / 8


class Arm:
    def __init__(self, run, name):
        self.run = run
        self.name = name

    def __call__(self, row):
        run = self.run
        i = int(row["ids"][0, 0])
        run.calls.append((self.name, i))
        run.assertFalse(torch.is_grad_enabled())
        run.assertEqual(row["ids"].shape, (1, 192))
        run.assertEqual(row["ids"][0, 128], 3)
        run.clock.ns += run.cost.get((self.name, i), 1_500_000 if self.name == "A" else 500_000)
        if (self.name, i) in run.effects:
            run.effects[self.name, i]()
        value = (int(row["cue"][0]) - 1) / 8 + run.offset.get((self.name, i), 0)
        return Scalar(run.clock, value)

    def features(self, row):
        values = features(row)
        if self.name == "B":
            self.run.edit(values)
        return values


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.lm = Model().eval()
        self.reader = Reader().eval()
        self.table = prompts()
        self.calls = []
        self.trims = []
        self.offset = {}
        self.cost = {}
        self.effects = {}
        self.edit = lambda values: None
        for target, attr, replacement in (
            (timing, "time", self.clock),
            (torch.cuda, "synchronize", self.clock.synchronize),
            (timing, "_environment", lambda lm: {"device": "CPU synthetic"}),
            (timing, "_memory", lambda: {"process_peak_allocated_bytes": 42}),
            (timing, "_model_hash", lambda lm: timing.BASE),
            (timing, "ActionReference", self.reference),
            (timing, "ActionPrefix", self.prefix),
            (timing.extract, "collect", lambda lm, row, action: (features(row), None)),
        ):
            self.enterContext(patch.object(target, attr, replacement))

    def reference(self, lm, reader, action):
        self.assertIs(lm, self.lm)
        self.assertIs(reader, self.reader)
        self.assertEqual(tuple(action), (10533, 27083))
        return Arm(self, "A")

    def prefix(self, lm, reader, *, trim_suffix):
        self.assertIs(lm, self.lm)
        self.assertIs(reader, self.reader)
        self.trims.append(trim_suffix)
        return Arm(self, "B")

    def measure(self, table=None, action=(10533, 27083)):
        result = timing.measure(self.lm, self.reader, self.table if table is None else table, action)
        encoded = json.dumps(result, allow_nan=False)
        self.assertNotIn("synthetic-private", encoded)
        self.assertEqual(json.loads(encoded), result)
        return result

    def test_full_order_controls_denominators_and_synchronized_host_readout(self):
        receipt = self.measure(action=[10533, 27083])
        self.assertEqual(receipt["status"], "passed")
        self.assertTrue(receipt["parity_pass"] and receipt["speedup"])
        self.assertEqual(self.trims, [False])
        audited = [0, 1, 127, 128, 255, 256, 510, 511]
        self.assertEqual([a["index"] for a in receipt["audits"]], audited)
        expected = [(name, i) for i in audited for name in "AB"]
        expected += [(name, i) for i in range(512) for name in ("AB" if i % 2 == 0 else "BA")]
        self.assertEqual(self.calls, expected)
        self.assertEqual(receipt["setup"]["first_call_ms"], {"A": 2.0, "B": 1.0})
        self.assertEqual(receipt["setup"]["memory"]["after_measurement"]["process_peak_allocated_bytes"], 42)
        self.assertTrue(all(receipt["identity"].values()))
        self.assertEqual(len(receipt["rows"]), 512)
        self.assertFalse(receipt["rows"][1]["A_ask"])
        self.assertTrue(receipt["rows"][2]["B_ask"])
        self.assertEqual(receipt["rows"][3]["A_ns"], 2_000_000)
        self.assertEqual(receipt["rows"][4]["B_ns"], 1_000_000)
        self.assertEqual(receipt["timing"]["loop_wall_seconds"], 1.6384)
        self.assertEqual(receipt["timing"]["process_cpu_seconds"], 0.8192)
        summary = receipt["summary"]
        self.assertEqual(summary["timed_calls"], 1024)
        self.assertEqual(summary["full_tokens_per_arm"], 512 * 129)
        self.assertEqual(summary["skipped_suffix_tokens"], 0)
        self.assertEqual(summary["paired_ratio_by_order_p50"], {"AB": 2.0, "BA": 2.0})
        self.assertEqual(summary["exact_logits"], 512)
        self.assertEqual(summary["completed_pairs"], 512)
        self.assertEqual(summary["paired_delta_ms_p50"], -1.0)
        self.assertEqual(summary["paired_delta_ms_p95"], -1.0)
        self.assertEqual(summary["paired_slower_count"], 0)
        self.assertEqual(summary["A_ms"]["sum"], 1024.0)
        self.assertEqual(summary["B_ms"]["sum"], 512.0)

    def test_tail_spikes_veto_a_faster_median_and_total(self):
        self.cost = {("B", i): 5_500_000 for i in range(0, 512, 8)}
        receipt = self.measure()
        summary = receipt["summary"]
        self.assertTrue(receipt["parity_pass"])
        self.assertFalse(receipt["speedup"])
        self.assertEqual(summary["paired_ratio_A_over_B_p50"], 2.0)
        self.assertEqual(summary["B_ms"]["p95"], 6.0)
        self.assertEqual(summary["paired_slower_count"], 64)
        self.assertEqual(summary["worst_regression_ms"], 4.0)
        self.assertLess(summary["B_ms"]["sum"], summary["A_ms"]["sum"])

    def test_one_costly_row_cannot_be_dropped_to_recover_a_win(self):
        self.cost["B", 18] = 1_000_000_000
        receipt = self.measure()
        self.assertTrue(receipt["parity_pass"])
        self.assertFalse(receipt["speedup"])
        self.assertEqual(receipt["summary"]["B_ms"]["p95"], 1.0)
        self.assertEqual(receipt["summary"]["B_ms"]["max"], 1000.5)

    def test_zero_tie_flips_even_within_logit_tolerance(self):
        self.offset["B", 10] = 0.000001
        result = self.measure()
        self.assertEqual(result["status"], "parity_failed")
        self.assertEqual(result["first_failure"]["code"], "action_changed")
        self.assertEqual(result["first_failure"]["index"], 10)
        self.assertEqual(result["summary"]["action_mismatches"], 1)
        self.assertEqual(len(result["rows"]), 11)
        self.assertEqual(self.calls[-1], ("B", 10))
        self.assertFalse(result["parity_pass"] or result["speedup"])

    def test_same_action_drift_retains_exact_failing_pair_and_stops(self):
        self.offset["B", 3] = 0.00099
        self.offset["B", 5] = 0.0014772415161132812
        result = self.measure()
        self.assertEqual(result["first_failure"]["code"], "logit_drift")
        self.assertEqual(result["summary"]["completed_pairs"], 6)
        self.assertEqual(result["summary"]["action_mismatches"], 0)
        self.assertGreater(result["rows"][-1]["abs_logit_delta"], 0.001)
        self.assertEqual(self.calls[-1], ("A", 5))
        self.assertTrue(all(result["identity"].values()))

    def test_oracle_catches_a_suffix_only_hidden_difference_before_timing(self):
        def mutate(values):
            values["hidden"][0, 128, 0] += 1

        self.edit = mutate
        result = self.measure()
        self.assertEqual(result["first_failure"]["code"], "full_tap_changed")
        self.assertEqual(result["audits"][0]["B_control"]["selected_max_abs"], 0.0)
        self.assertFalse(result["audits"][0]["B_control"]["full_tap_exact"])
        self.assertEqual(result["rows"], [])
        self.assertEqual(self.calls, [("A", 0), ("B", 0)])

    def test_control_logits_require_exact_equality_even_inside_tolerance(self):
        self.offset["B", 127] = -0.00001
        result = self.measure()
        self.assertEqual(result["first_failure"]["code"], "control_logit_changed")
        self.assertEqual(result["first_failure"]["index"], 127)
        self.assertEqual(result["rows"], [])

    def test_mask_and_length_changes_veto_before_timing(self):
        self.edit = lambda values: values["lengths"].sub_(1)
        result = self.measure()
        self.assertEqual(result["first_failure"]["code"], "metadata_changed")
        self.assertEqual(result["summary"]["timed_calls"], 0)

    def test_nonfinite_logit_keeps_partial_row_as_strict_json(self):
        self.offset["B", 9] = float("nan")
        result = self.measure()
        self.assertEqual(result["first_failure"]["code"], "nonfinite_logit")
        self.assertEqual(result["summary"]["completed_pairs"], 9)
        self.assertEqual(result["summary"]["timed_calls"], 19)
        self.assertIsNone(result["rows"][-1]["B_logit"])
        self.assertNotIn("A_ns", result["rows"][-1])

    def test_nonfinite_oracle_does_not_leak_nan_into_diagnostics(self):
        def invalid(lm, row, action):
            reference = features(row)
            reference["hidden"][0, 125, 0] = float("inf")
            return reference, None

        with patch.object(timing.extract, "collect", invalid):
            receipt = self.measure()
        self.assertEqual(receipt["first_failure"]["code"], "nonfinite_oracle_tap")
        self.assertEqual(receipt["first_failure"]["stage"], "oracle")
        self.assertEqual(receipt["rows"], [])

    def test_p43_replay_exception_returns_a_parity_failure(self):
        with patch.object(timing.extract, "collect", side_effect=ValueError("First batch replay diverged")):
            result = self.measure()
        self.assertEqual(result["status"], "parity_failed")
        self.assertEqual(result["first_failure"]["code"], "oracle_replay")
        self.assertEqual(len(result["audits"]), 1)
        self.assertEqual(result["rows"], [])

    def test_failed_inference_keeps_prior_arm_and_later_identity_failure(self):
        def fail():
            self.lm.embedding.weight.add_(1)
            raise RuntimeError("synthetic-private")

        self.effects["A", 3] = fail
        result = self.measure()
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["first_failure"]["exception_type"], "RuntimeError")
        self.assertEqual(result["first_failure"]["arm"], "A")
        self.assertEqual(result["failures"][1]["code"], "identity_changed")
        self.assertFalse(result["identity"]["parameter_versions"])
        self.assertEqual(result["rows"][-1]["B_ns"], 1_000_000)
        self.assertNotIn("A_ns", result["rows"][-1])

    def test_reader_state_change_vetoes_successful_pairs(self):
        self.effects["B", 509] = lambda: self.reader.values.add_(1)
        result = self.measure()
        self.assertEqual(result["summary"]["completed_pairs"], 512)
        self.assertFalse(result["identity"]["reader_export_exact"])
        self.assertFalse(result["speedup"] or result["parity_pass"])
        self.assertEqual(result["first_failure"]["stage"], "identity_after")

    def test_wrong_hash_or_model_mode_rejected_before_binding(self):
        with patch.object(timing, "_model_hash", lambda lm: "synthetic-private"):
            self.assertEqual(self.measure()["first_failure"]["code"], "wrong_frozen_model")
        self.reader.train()
        self.assertEqual(self.measure()["first_failure"]["code"], "wrong_frozen_model")
        self.assertEqual(self.trims, [])

    def test_invalid_inputs_never_reach_a_model(self):
        for table in (
            self.table | {"synthetic-private": np.zeros(512)},
            prompts(511), self.table | {"current": self.table["prior"]},
        ):
            self.assertEqual(self.measure(table)["first_failure"]["stage"], "inputs")
        for tokens in ((27083, 10533), (True, 27083), [10533]):
            self.assertEqual(self.measure(action=tokens)["status"], "error")
        self.reader.pooling = "mean"
        self.assertEqual(self.measure()["status"], "error")
        self.assertEqual(self.trims, [])
        self.assertEqual(self.calls, [])


@unittest.skipUnless(os.environ.get("RUN_ACTION_EXIT_QWEN") == "1", "Opt-in native full-length test")
class NativeExitTests(unittest.TestCase):
    def test_full_prompt_exit_replays_the_failed_case_and_adjacent_kernel_boundaries(self):
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        from inkling_duplex.grounded import Grounded

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(641)
            config = Qwen3_5TextConfig(
                vocab_size=64, hidden_size=1024, intermediate_size=16, num_hidden_layers=24,
                num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                linear_num_key_heads=1, linear_num_value_heads=2,
                linear_key_head_dim=16, linear_value_head_dim=16,
                layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 6,
                max_position_embeddings=256, pad_token_id=0, eos_token_id=2,
                tie_word_embeddings=True, attn_implementation="sdpa",
            )
            model = Qwen3_5ForCausalLM(config).half().eval().requires_grad_(False)
        policy = Grounded(seed=296311, pooling="attention").eval().requires_grad_(False)
        action = (3, 7)
        setup = {"bind_ms": {}, "memory": {}}
        with (
            patch.object(torch.cuda, "synchronize", lambda: None),
            patch.object(timing, "_memory", lambda: {}),
        ):
            arms = timing._bind(model, policy, action, setup, {})
        for length, end in (
            (7, 5), (65, 63), (129, 127), (192, 192),
            (63, 61), (64, 62), (127, 125), (128, 126), (130, 127),
        ):
            with self.subTest(length=length, end=end):
                row = prompts(1, length, end)
                oracle, _ = timing.extract.collect(model, row, action)
                target = policy(**oracle)
                for name in "AB":
                    features = arms[name].features(row)
                    for key in oracle:
                        self.assertTrue(torch.equal(features[key], oracle[key]), (name, key))
                    result = arms[name](row)
                    torch.testing.assert_close(result, target, rtol=0, atol=0.001)
                    self.assertTrue(torch.equal(result > 0, target > 0))
                    self.assertTrue(torch.equal(result, target))
                self.assertFalse(model.model.layers[19]._forward_hooks)
