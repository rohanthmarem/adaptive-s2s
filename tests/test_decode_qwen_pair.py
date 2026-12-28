from __future__ import annotations

import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def synthetic():
    state = torch.zeros(1, 3, 4, dtype=torch.float16)
    recurrent = torch.zeros(1, 2, 3, 3, dtype=torch.float32)
    linear = SimpleNamespace(
        cumulative_length_linear=torch.tensor(5), conv_states={0: state}, recurrent_states={0: recurrent},
        conv_kernel_size={0: 4}, is_conv_states_initialized={0: True},
        is_recurrent_states_initialized={0: True}, has_previous_state={0: True}, record_past=False,
    )
    dense = SimpleNamespace(
        keys=torch.zeros(1, 1, 5, 4, dtype=torch.float16),
        values=torch.zeros(1, 1, 5, 4, dtype=torch.float16),
        is_initialized=True,
    )
    scores = torch.tensor([[2.0, 0.0, -1.0]], dtype=torch.float16)
    return scores, SimpleNamespace(layers=[linear, dense])


def parity(left, right):
    return trial.check_step(left, right, 5, ("linear_attention", "full_attention"))


class Pairing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, trial, stats
        import torch
        import decode_qwen_pair as trial
        import decode_qwen_pair_stats as stats

    def test_bitwise_scores_reject_unchanged_argmax(self):
        a, b = synthetic(), synthetic()
        b[0][0, 1] = -0.0
        self.assertTrue(torch.equal(a[0], b[0]))
        with self.assertRaisesRegex(ValueError, "logits"):
            parity(a, b)

    def test_every_cache_family_and_metadata(self):
        self.assertGreater(parity(synthetic(), synthetic()), 0)
        for key in ("conv_states", "recurrent_states", "keys", "values", "count", "flags"):
            a, b = synthetic(), synthetic()
            linear, dense = b[1].layers
            if key in ("keys", "values"):
                getattr(dense, key).flatten()[-1] = -0.0
            elif key == "count":
                linear.cumulative_length_linear.add_(1)
            elif key == "flags":
                linear.has_previous_state[0] = False
            else:
                getattr(linear, key)[0].flatten()[0] = -0.0
            with self.subTest(key=key), self.assertRaises(ValueError):
                parity(a, b)

    def test_equal_nonfinite_scores_and_shared_state_rejected(self):
        a, b = synthetic(), synthetic()
        a[0][0, 0] = b[0][0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "logits"):
            parity(a, b)
        a, b = synthetic(), synthetic()
        b[1].layers[0].conv_states = a[1].layers[0].conv_states
        with self.assertRaisesRegex(ValueError, "conv_states"):
            parity(a, b)

    def test_stop_includes_terminator_or_limit(self):
        stats.check_ids([5, 3], (2, 3), 4)
        stats.check_ids([5, 5, 5, 5], (2, 3), 4)
        for bad in ([], [5], [5, 2, 5, 3], [5] * 5, [5, 5, 5, -1]):
            with self.assertRaises(ValueError):
                stats.check_ids(bad, (2, 3), 4)

    def test_balanced_mirrors_within_adapter(self):
        first, second = [list(stats.order(k)) for k in (0, 1)]
        self.assertEqual(second, [(i, arms[::-1]) for i, arms in first[::-1]])
        self.assertEqual([i for i, _ in first], list(range(8)))
        for adapted in (False, True):
            starts = [arms[0] for i, arms in first if i % 2 == adapted]
            self.assertCountEqual(starts, ["stock", "dot"] * 2)

    def test_gates_are_inclusive_and_per_pass(self):
        def sweep(cpu=75, wall=80, first=105):
            def row(total, p95, lead):
                return {
                    "full": {"cpu": {"total": total}, "wall": {"p95": p95}},
                    "first": {"wall": {"p50": lead, "p95": lead}},
                }
            return {"stock": row(100, 100, 100), "dot": row(cpu, wall, first)}
        self.assertTrue(stats.passes([sweep(), sweep()]))
        for fail in (sweep(cpu=76), sweep(wall=81), sweep(first=106)):
            self.assertFalse(stats.passes([sweep(), fail]))
        self.assertFalse(stats.passes([sweep()]))

    def test_clock_boundaries(self):
        times = [(10, 20, 30), (100, 120, 140), (140, 150, 170), (195, 210, 230)]
        split = stats.split_times(times, 3)
        self.assertEqual(split["first"], [90, 100, 110])
        self.assertEqual(split["later"], [[40, 30, 30], [55, 60, 60]])
        self.assertEqual(split["full"], [185, 190, 200])
        self.assertEqual(stats.split_times(times[:2], 1)["later"], [])
        with self.assertRaises(ValueError):
            stats.split_times(times, 2)
        with self.assertRaises(ValueError):
            stats.split_times(times[::-1], 3)

    def test_scoped_patch_restores_after_interrupt(self):
        stock = trial.conv.STOCK
        with self.assertRaises(InterruptedError), trial.implementation("dot"):
            self.assertIs(trial.conv.qwen.causal_conv1d_update, trial.conv.dot)
            raise InterruptedError
        with trial.implementation("stock"):
            self.assertIs(trial.conv.qwen.causal_conv1d_update, stock)

    def test_clock_observer_tracks_real_embedding_boundaries(self):
        embed = torch.nn.Identity()
        model = SimpleNamespace(get_input_embeddings=lambda: embed)

        def fake(lm, prompt, pad, stops, limit):
            lm.get_input_embeddings()(prompt)
            lm.get_input_embeddings()(torch.tensor([[4]]))
            lm.get_input_embeddings()(torch.tensor([[5]]))
            return torch.tensor([[4, 5, stops[0], pad]]), torch.tensor([3])

        with patch.object(trial, "greedy_tokens", fake):
            ids, elapsed = trial.measured(model, torch.tensor([[10, 11]]), 0, (2, 3), 4)
        self.assertEqual(ids, [4, 5, 2])
        self.assertEqual(len(elapsed["later"]), 2)
        self.assertFalse(embed._forward_pre_hooks)
        with patch.object(trial, "greedy_tokens", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                trial.measured(model, torch.tensor([[10, 11]]), 0, (2, 3), 4)
        self.assertFalse(embed._forward_pre_hooks)

    def test_leave_out_or_reorder_timing_rejected(self):
        good = [
            {"index": i, "arm": arm, "mirror": mirror, "full": [100, 90, 89],
             "first": [80, 75, 74], "later": [[20, 15, 15]]}
            for mirror in (0, 1) for i, pair in stats.order(mirror) for arm in pair
        ]
        result = stats.analyze(good, [2] * 8)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["sweeps"][0]["stock"]["later"]["wall"]["n"], 8)
        for rows in (good[1:], good[::-1], good + good[:1]):
            with self.assertRaises(ValueError):
                stats.analyze(rows, [2] * 8)
        good[10]["later"][0][0] += 1
        with self.assertRaises(ValueError):
            stats.analyze(good, [2] * 8)

    def test_limit_includes_last_unused_embedding_in_final_step(self):
        embed = torch.nn.Identity()
        model = SimpleNamespace(get_input_embeddings=lambda: embed)

        def capped(lm, prompt, pad, stops, limit):
            embed(prompt)
            embed(torch.tensor([[5]]))
            embed(torch.tensor([[7]]))
            return torch.tensor([[5, 7]]), torch.tensor([2])

        clock = [(10, 20, 30), (100, 120, 140), (140, 150, 170), (195, 210, 230)]
        with patch.object(trial, "greedy_tokens", capped), patch.object(trial, "now", side_effect=clock):
            ids, elapsed = trial.measured(model, torch.tensor([[8, 9]]), 0, (2, 3), 2)
        self.assertEqual(ids, [5, 7])
        self.assertEqual(elapsed["later"], [[95, 90, 90]])
        self.assertEqual(elapsed["full"], [185, 190, 200])

    def test_hf_control_uses_independent_greedy_policy(self):
        def generate(input_ids, attention_mask, generation_config):
            self.assertFalse(generation_config.do_sample)
            self.assertTrue(generation_config.use_cache)
            self.assertEqual(generation_config.num_beams, 1)
            self.assertEqual(generation_config.eos_token_id, [2, 3])
            self.assertEqual(generation_config.pad_token_id, 0)
            self.assertEqual(generation_config.max_new_tokens, 4)
            self.assertTrue(torch.equal(attention_mask, torch.ones_like(input_ids)))
            return torch.tensor([[8, 9, 5, 2]])

        model = SimpleNamespace(generate=generate)
        ids = trial.ordinary(model, torch.tensor([[8, 9]]), 0, (2, 3), 4)
        self.assertEqual(ids, [5, 2])
        with self.assertRaisesRegex(ValueError, "hf_prompt"):
            trial.ordinary(model, torch.tensor([[9, 8]]), 0, (2, 3), 4)

    def test_real_greedy_loop_on_scripted_logits(self):
        class Embed(torch.nn.Module):
            weight = torch.zeros(1)

            def forward(self, ids):
                return ids.unsqueeze(-1).half()

        def body(inputs_embeds, cache, use_cache):
            self.assertTrue(use_cache)
            return SimpleNamespace(cache=object(), last_hidden_state=inputs_embeds)

        embedding = Embed()
        for script in ([2], [4, 4, 3], [4, 4, 4, 4]):
            expected = iter(script)

            def head(output):
                scores = torch.zeros(1, 5, dtype=torch.float16)
                scores[0, next(expected)] = 1
                return scores

            model = SimpleNamespace(model=body, get_input_embeddings=lambda: embedding,
                                    get_output_embeddings=lambda: head)
            ids, row = trial.measured(model, torch.tensor([[1, 2]]), 0, (2, 3), 4)
            self.assertEqual(ids, script)
            self.assertEqual(len(row["later"]), len(script) - 1)
            self.assertFalse(embedding._forward_pre_hooks)

    def test_late_recurrent_mismatch_with_same_tokens(self):
        model = SimpleNamespace(config=SimpleNamespace(layer_types=("linear_attention", "full_attention")))
        prompt = torch.tensor([[9, 8, 7, 6, 5]])

        def two_steps(corrupt):
            def forward(model, tokens, cache, arm):
                scores, state = synthetic()
                if cache is not None:
                    self.assertEqual(tokens.tolist(), [[0]])
                    linear, dense = state.layers
                    linear.cumulative_length_linear.add_(1)
                    dense.keys = torch.zeros(1, 1, 6, 4, dtype=torch.float16)
                    dense.values = dense.keys.clone()
                    scores[0, 2] = 3
                    if corrupt and arm == "dot":
                        linear.recurrent_states[0][0, 1, 2, 1] = -0.0
                return (scores, state), ([10] * 18 if cache is not None else [])

            with patch.object(trial, "diagnostic", forward):
                return trial.audit(model, prompt, (2, 3), 4)

        ids, record = two_steps(False)
        self.assertEqual(ids, [0, 2])
        self.assertEqual(record["calls_per_arm"], 18)
        self.assertFalse(record["limited"])
        with self.assertRaisesRegex(ValueError, "step_1_recurrent_states"):
            two_steps(True)

    def test_scoped_pread_enforces_coverage_and_restoration(self):
        from decode_qwen_pair_model import pread

        seen = []

        def original(path, **kwargs):
            seen.append(kwargs)
            return SimpleNamespace(keys=lambda: ["x", "y"])

        io = SimpleNamespace(safe_open=original)
        file = Path("synthetic.safetensors")
        with pread(io, file, {"x", "y"}) as count:
            io.safe_open(file, framework="pt", device="cpu", backend="mmap")
        self.assertIs(io.safe_open, original)
        self.assertEqual(seen, [dict(framework="pt", device="cpu", backend="pread")])
        self.assertEqual(count, [2])
        with self.assertRaisesRegex(ValueError, "coverage"), pread(io, file, {"x"}):
            io.safe_open(file, framework="pt", device="cpu")
        self.assertIs(io.safe_open, original)
        with self.assertRaises(InterruptedError), pread(io, file, {"x", "y"}):
            raise InterruptedError
        self.assertIs(io.safe_open, original)

    def test_coverage_accounts_for_shared_weights_and_bit_changes(self):
        from decode_qwen_pair_model import signature

        tiny = torch.nn.Module()
        tiny.left = torch.nn.Parameter(torch.zeros(1, 2, dtype=torch.float16), requires_grad=False)
        tiny.right = tiny.left
        first = signature(tiny)
        self.assertEqual((first["names"], first["tensors"], first["bytes"]), (2, 1, 4))
        tiny.left[0, 0] = -0.0
        self.assertNotEqual(first, signature(tiny))

    def test_complete_synthetic_journal_and_damaged_receipt(self):
        import decode_qwen_pair_model as full
        from decode_qwen_pair_guard import verify

        class Adapter:
            @contextmanager
            def connected(self, model):
                model._reply_adapters_connected = True
                try:
                    yield
                finally:
                    del model._reply_adapters_connected

        runtime = dict(threads=1, interop=1, packages={})
        events = [("startup", runtime)]
        prompts = [torch.tensor([[i + 6, 9]]) for i in range(8)]
        model = SimpleNamespace()
        loaded = dict(missing=0, mismatches=0, reads=[1], adapter_layers=96,
                      layer_types=["linear_attention"] * 18 + ["full_attention"] * 6)
        params = {name: {"bytes": 2} for name in ("base", "ordered")}
        spec = dict(pad=0, limit=40, phase="pilot", packages={})
        details = dict(steps=2, calls_per_arm=18, compared_bytes=192, limited=False)
        bare = trial.conv.STOCK

        def simulate(model, prompt, *args):
            self.assertEqual(bool(getattr(model, "_reply_adapters_connected", False)), bool(prompt[0, 0] % 2))
            t = 10 if trial.conv.qwen.causal_conv1d_update is bare else 5
            return [5, 2], {"full": [t + 2] * 3, "first": [2] * 3, "later": [[t] * 3]}

        with (
            patch.object(full, "inputs", return_value=(prompts, [2, 3])),
            patch.object(full, "load", return_value=(model, Adapter(), loaded)),
            patch.object(full, "coverage", return_value=params),
            patch.object(trial, "greedy_tokens", return_value=(torch.tensor([[5, 2]]), torch.tensor([2]))),
            patch.object(trial, "audit", return_value=([5, 2], details)),
            patch.object(trial, "ordinary", return_value=[5, 2]),
            patch.object(trial, "measured", simulate),
            patch.object(trial.conv, "threads", return_value=1),
        ):
            full.run(spec, lambda name, row: events.append((name, row)))
        events.append(("finished", runtime))
        self.assertTrue(verify(events, spec)["eligible"])
        self.assertIs(trial.conv.qwen.causal_conv1d_update, bare)
        self.assertFalse(hasattr(model, "_reply_adapters_connected"))
        next(row for name, row in events if name == "row")["ids_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "greedy_replay"):
            verify(events, spec)
