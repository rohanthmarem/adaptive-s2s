from __future__ import annotations

import asyncio
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class StandIn:
    training = False

    def __init__(self, weight):
        self.weight = weight
        self.fail = False
        self.calls = 0

    def model(self, inputs_embeds, cache, use_cache):
        self.calls += 1
        if cache is None:
            layer = SimpleNamespace(conv_states={0: torch.zeros(1, 6144, 4, dtype=torch.float16)},
                                    record_past=False)
            return SimpleNamespace(cache=SimpleNamespace(layers=[layer]))
        x = torch.cat([cache.layers[0].conv_states[0], torch.ones(1, 6144, 1, dtype=torch.float16)], dim=-1)
        output = torch.nn.functional.conv1d(x, self.weight, None, padding=0, groups=6144)
        if self.fail:
            raise InterruptedError
        return SimpleNamespace(cache=cache, output=output)


class Speech(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, route, study, trial
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
            cls.addClassCleanup(sys.path.remove, scripts)
        import torch
        import decode_qwen_conv as trial
        import decode_qwen_speech as study
        from inkling_duplex import qwen_cpu_decode as route

        if torch.get_num_threads() != 1:
            cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)

    def setUp(self):
        self.weights = torch.ones(6144, 1, 4, dtype=torch.float16)
        self.base = StandIn(self.weights)

    def proxy(self):
        return patch.object(route, "_weights", return_value={0: self.weights})

    @staticmethod
    def call(api, cache=None, n=None, dtype=None, batch=1):
        with torch.inference_mode():
            x = torch.zeros(batch, n or (1 if cache is not None else 5), 1024, dtype=dtype or torch.float16)
            return api.model(inputs_embeds=x, cache=cache, use_cache=True)

    def test_scoped_and_expired(self):
        stock = self.call(self.base, self.call(self.base).cache).output
        original = trial.qwen.causal_conv1d_update
        with self.proxy(), route.cached_cpu(self.base) as fast:
            state = self.call(fast).cache
            self.assertEqual(fast.updates, 0)
            output = self.call(fast, state).output
            self.assertEqual(fast.updates, 1)
            self.assertTrue(trial.identical(stock, output))
            self.assertIs(trial.qwen.causal_conv1d_update, original)
        self.assertTrue(trial.identical(stock, self.call(fast, state).output))
        self.assertEqual(fast.updates, 1)
        self.assertIs(trial.qwen.causal_conv1d_update, original)

    def test_unsupported_module_and_signature_delegate(self):
        with route.cached_cpu(self.base) as fast:
            state = self.call(fast).cache
            self.call(fast, state)
            self.assertEqual(fast.updates, 0)
        with self.proxy(), route.cached_cpu(self.base) as fast:
            state = self.call(fast).cache
            self.call(fast, state, n=3)
            self.call(fast, state, batch=2)
            self.call(fast, state, dtype=torch.float32)
            with torch.inference_mode():
                fast.model(inputs_embeds=torch.empty(1, 1, 1024, device="meta", dtype=torch.float16),
                           cache=state, use_cache=True)
            self.base.training = True
            self.call(fast, state)
            self.base.training = False
            state.layers[0].record_past = True
            self.call(fast, state)
            state.layers[0].record_past = False
            fast.model(torch.zeros(1, 1, 1024), state, False)
            self.assertEqual(fast.updates, 0)

    def test_other_session_and_weight_identity(self):
        with self.proxy(), route.cached_cpu(self.base) as fast:
            state = self.call(fast).cache
            self.call(fast, self.call(self.base).cache)
            self.call(self.base, state)
            self.base.weight = self.weights.clone()
            self.call(fast, state)
            self.assertEqual(fast.updates, 0)
            self.base.weight = self.weights
            self.call(fast, state)
            self.assertEqual(fast.updates, 1)
            self.call(fast)
            self.call(fast, state)
            self.assertEqual(fast.updates, 1)

    def test_cross_thread_and_task_delegate(self):
        with self.proxy(), route.cached_cpu(self.base) as fast:
            state = self.call(fast).cache
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(self.call, fast, state).result(timeout=5)

            async def other():
                self.call(fast, state)

            asyncio.run(other())
            self.assertEqual(fast.updates, 0)
            self.call(fast, state)
            self.assertEqual(fast.updates, 1)

    def test_interruption_restores_mode_and_proxy(self):
        original = torch.overrides._get_current_function_mode()
        with self.assertRaises(InterruptedError), self.proxy(), route.cached_cpu(self.base) as fast:
            state = self.call(fast).cache
            self.base.fail = True
            self.call(fast, state)
        self.assertIs(torch.overrides._get_current_function_mode(), original)
        self.base.fail = False
        count = fast.updates
        self.call(fast, state)
        self.assertEqual(fast.updates, count)

    def test_concurrent_stock_call_inside_active_mode(self):
        state = self.call(self.base).cache
        owned = state.layers[0].conv_states[0]
        with ThreadPoolExecutor(max_workers=1) as pool:
            with torch.inference_mode(), route._Columns({id(owned): self.weights}) as mode:
                reference = pool.submit(self.call, self.base, state).result(timeout=5)
                self.assertEqual(mode.updates, 0)
                observed = self.call(self.base, state)
                self.assertEqual(mode.updates, 1)
        self.assertTrue(trial.identical(reference.output, observed.output))

    def test_nested_unrelated_operation_delegates(self):
        with self.proxy(), route.cached_cpu(self.base) as fast:
            state = self.call(fast).cache
            with route._Columns({}) as other:
                self.call(fast, state)
                self.assertEqual(fast.updates, 0)
                self.assertEqual(other.updates, 0)
            self.call(fast, state)
            self.assertEqual(fast.updates, 1)

    def test_only_owned_cat_and_exact_signature(self):
        state = torch.zeros(1, 6144, 4, dtype=torch.float16)
        token = torch.ones(1, 6144, 1, dtype=torch.float16)
        with torch.inference_mode(), route._Columns({id(state): self.weights}) as mode:
            x = torch.cat([state.clone(), token], dim=-1)
            torch.conv1d(x, self.weights, None, padding=0, groups=6144)
            y = torch.cat([state, token], dim=-1)
            torch.conv1d(y, self.weights, None, padding=1, groups=6144)
            self.assertEqual(mode.updates, 0)
            z = torch.cat([state, token], dim=-1)
            torch.conv1d(z, self.weights, None, padding=0, groups=6144)
            self.assertEqual(mode.updates, 1)
            self.assertIsInstance(torch.add(token, token), torch.Tensor)

    def test_all_columns_match_adversarial_reference(self):
        with torch.inference_mode():
            for case in ("random", "small", "edge", "cancel"):
                w, state, steps = trial.fixture(931, 6144, 2, case)
                for token in steps:
                    joined = torch.cat((state, token), dim=-1)
                    weight = w.unsqueeze(1)
                    ref = torch.conv1d(joined, weight, None, padding=0, groups=6144)
                    self.assertTrue(trial.identical(ref, route._columns(joined, weight)))
                    state = joined[:, :, 1:].contiguous()

    def test_real_hf_cached_update(self):
        with torch.inference_mode():
            w, original, tokens = trial.fixture(177, 6144, 5)
            stock, fast = [trial.context(w, original.clone()) for _ in (0, 1)]
            state = fast[1].get_conv_state(0)
            for x in tokens:
                ref = trial.step(*stock, x, "silu")
                with route._Columns({id(state): fast[0].weight}) as mode:
                    got = trial.step(*fast, x, "silu")
                self.assertEqual(mode.updates, 1)
                self.assertTrue(trial.identical(got, ref))
                self.assertTrue(trial.identical(state, stock[1].get_conv_state(0)))

    def test_prefix_shape_and_validation_inventory(self):
        ids = torch.tensor([[7, 10, 11, 11, 12, 8, 9, 9]])
        slots = torch.zeros(1, 3, 772)
        slots[0, :2, -4] = torch.tensor([0.32, 0.48])
        slots[0, :2, -3] = torch.tensor([0.32, 0.16])
        prompt, valid = study.trim(ids, slots, 9, [10, 11, 12])
        self.assertEqual((prompt.shape[1], valid.shape[1]), (6, 2))
        for column in (1, 2, 4, 6):
            bad = ids.clone()
            bad[0, column] = 11 if column == 6 else 9
            with self.assertRaises(ValueError):
                study.trim(bad, slots, 9, [10, 11, 12])
        slots[0, 2, 0] = 1
        with self.assertRaises(ValueError):
            study.trim(ids, slots, 9, [10, 11, 12])

    def test_selection_and_missing_diversity(self):
        shapes = [(70 + i, 1 + i % 7) for i in range(50)]
        selected = study.select(shapes)
        self.assertTrue({0, 49} <= set(selected))
        self.assertTrue({1, 7} <= {shapes[i][1] for i in selected})
        self.assertEqual(len(set(selected)), 8)
        self.assertEqual(selected, study.select(shapes))
        with self.assertRaises(ValueError):
            study.select([(70, 2)] * 50)

    def test_rotary_and_text_positions_must_be_contiguous(self):
        expected = torch.arange(6).expand(3, 1, 6).clone()
        study.positions(expected, 0, 6, 3)
        study.positions(torch.tensor([[6]]), 6, 1, 1)
        expected[1, 0, 3] = 1
        with self.assertRaises(ValueError):
            study.positions(expected, 0, 6, 3)

    def test_trace_rejects_tampered_middle_or_last(self):
        self.assertEqual(study.breakpoints(5), {0, 2, 4})
        self.assertEqual(study.breakpoints(4), {0, 2, 3})
        for key in ("logits", "conv", "kv", "recurrent", "prefix"):
            a = torch.zeros(1, 5, dtype=torch.float16)
            b = a.clone()
            study.bits(a, b, key)
            b[0, 4] = -0.0
            with self.assertRaisesRegex(ValueError, key):
                study.bits(a, b, key)

    def test_native_loop_observes_prefix_positions_and_mutating_cache(self):
        class Bridge(torch.nn.Module):
            cfg = SimpleNamespace(pad=11)

            def forward(self, slots, zero=False):
                return slots.float()

            def inject(self, ids, values, slots, zero):
                output = values.clone()
                output[ids == self.cfg.pad] = self(slots, zero=zero)[0].to(output)
                return output

        class Embed(torch.nn.Module):
            weight = torch.zeros(1)

            def forward(self, ids):
                return ids.unsqueeze(-1).expand(-1, -1, 1024).half()

        class Pass(torch.nn.Module):
            def forward(self, x, position_ids):
                return x

        class Body(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Pass()])
                self.rotary_emb = Pass()

            def forward(self, inputs_embeds, use_cache, cache):
                if cache is None:
                    cache = SimpleNamespace(layers=[SimpleNamespace(is_initialized=True)], used=0)
                length = inputs_embeds.shape[1]
                pos = torch.arange(cache.used, cache.used + length).view(1, -1)
                self.rotary_emb(inputs_embeds, pos.expand(3, 1, -1))
                self.layers[0](inputs_embeds, position_ids=pos)
                cache.used += length
                cache.layers[0].keys = torch.zeros(1, 1, cache.used, 4, dtype=torch.float16)
                cache.layers[0].values = cache.layers[0].keys.clone()
                return SimpleNamespace(cache=cache, last_hidden_state=inputs_embeds)

        class Head(torch.nn.Module):
            def forward(self, values):
                return torch.tensor([[0, 0, 0, 1]], dtype=torch.float16)

        embed, head, bridge = Embed(), Head(), Bridge()
        model = SimpleNamespace(
            model=Body(), config=SimpleNamespace(layer_types=["full_attention"]),
            get_input_embeddings=lambda: embed, get_output_embeddings=lambda: head,
        )
        pair = (torch.tensor([[7, 10, 11, 11, 12, 8]]), torch.ones(1, 2, 1024))
        audits = []
        for _ in range(2):
            with torch.inference_mode(), ExitStack() as stack:
                trace = study.Observation(model, *pair, bridge, 5)
                trace.register(stack, model)
                ids, row = study.call(model, pair, bridge, {"pad": 9}, [1, 2], "stock", 5, timed=True)
                trace.finish(len(ids))
                self.assertEqual((len(ids), len(row["later"])), (5, 4))
                audits.append(trace)
        record = study.compare(*audits)
        self.assertEqual(record["checkpoints"], [0, 2, 4])
        self.assertEqual(record["position_bytes"], 320)
        self.assertEqual(record["prefix_bytes"], 8192)
        self.assertFalse(model.model._forward_hooks or embed._forward_pre_hooks or bridge._forward_hooks)
        with torch.inference_mode():
            audits[1].caches[2].layers[0].values[0, 0, 0, 0] = -0.0
        with self.assertRaisesRegex(ValueError, "step_2_values"):
            study.compare(*audits)

    def test_receipt_rejects_missing_positions_and_skipped_dispatch(self):
        from decode_qwen_speech_guard import verify

        spec = {"phase": "pilot", "packages": {}, "limit": 40}
        runtime = dict(threads=1, interop=1, packages={})
        shapes = [(70 + i, 1 + i % 7) for i in range(50)]
        selected = study.select(shapes)
        events = [
            ("startup", runtime),
            ("inputs", dict(shapes=shapes, selected=selected, sha256=["x"] * 8)),
            ("loaded", dict(missing=0, mismatches=0, unexpected=0, reads=[1], adapter_layers=96,
                            parameters={"bridge": {"weight": "pin"}}, layer_types=["linear_attention"] * 18)),
            ("warm", {"tokens": 3}),
        ]
        for i, index in enumerate(selected):
            length, slots = shapes[index]
            events.append(("activity", ["audit", i]))
            events.append(("audit", dict(
                index=i, steps=3, positions_per_axis=3, audited_updates=36, checkpoints=[0, 1, 2],
                position_bytes=(length + 2) * 32, embedding_bytes=(length + 2) * 2048,
                prefix_bytes=slots * 4096, logit_cache_bytes=1, ids_sha256="a" * 64,
                prefix_sha256="b" * 64, limited=False,
            )))
        for mirror in (0, 1):
            for index, arms in study.order(mirror):
                for arm in arms:
                    events.append(("activity", ["measure", mirror, index, arm]))
                    events.append(("row", dict(
                        mirror=mirror, index=index, arm=arm, updates=36 if arm == "dot" else 0,
                        ids_sha256="a" * 64, full=[30] * 3, first=[10] * 3, later=[[10] * 3, [10] * 3],
                    )))
        events.append(("restored", dict(parameters=True, inputs=True, stock=True, pread_removed=True,
                                        hooks=True, mode=True)))
        events.append(("finished", runtime))
        self.assertFalse(verify(events, spec)["eligible"])
        audit = next(x for k, x in events if k == "audit")
        audit["positions_per_axis"] = 2
        with self.assertRaisesRegex(ValueError, "parity_inventory"):
            verify(events, spec)
        audit["positions_per_axis"] = 3
        next(x for k, x in events if k == "row" and x["arm"] == "dot")["updates"] = 0
        with self.assertRaisesRegex(ValueError, "greedy_or_dispatch"):
            verify(events, spec)
