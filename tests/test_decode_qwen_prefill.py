from __future__ import annotations

import asyncio
import struct
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class Direct:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def project(self, x, wt):
        self.calls += 1
        if self.fail:
            raise InterruptedError
        return torch.mm(x, wt)


class Model:
    training = False

    def __init__(self, w):
        self.w = w

    def model(self, inputs_embeds, cache, use_cache):
        return torch.nn.functional.linear(inputs_embeds, self.w)


class Prefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, route, stats, isa
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
            cls.addClassCleanup(sys.path.remove, scripts)
        import torch
        from decode_prefill import isa, stats
        from inkling_duplex import qwen_cpu_prefill as route

        if torch.get_num_threads() != 1:
            cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)

    def setUp(self):
        self.w = torch.ones(512, 1024, dtype=torch.float16)
        self.model = Model(self.w)
        self.kernel = Direct()
        self.x = torch.ones(1, 3, 1024, dtype=torch.float16)

    @contextmanager
    def scoped(self, cached=False):
        with ExitStack() as stack:
            stack.enter_context(patch.object(route, "_approved", return_value=self.kernel))
            stack.enter_context(patch.object(route, "_projections", return_value={self.w.data_ptr(): self.w}))
            yield stack.enter_context(route.prefill_cpu(self.model, None, "", cached=cached))

    def call(self, model, x=None, cache=None, use_cache=True):
        with torch.inference_mode():
            return model.model(inputs_embeds=self.x if x is None else x, cache=cache, use_cache=use_cache)

    def test_fresh_only_and_expired(self):
        expected = self.call(self.model)
        with self.scoped(cached=True) as api:
            self.assertTrue(torch.equal(expected, self.call(api)))
            self.call(api, cache=object())
            self.call(api, use_cache=False)
            self.call(api, self.x[:, :1])
            self.call(api, self.x.expand(2, -1, -1))
            self.call(api, self.x[:, :1].expand(-1, 225, -1))
            self.call(self.model)
            self.assertEqual((api.projections, api.updates), (1, 0))
        self.call(api)
        self.assertEqual(self.kernel.calls, 1)

    def test_unknown_model_never_opens_a_library(self):
        with route.prefill_cpu(self.model, "/missing", "") as api:
            self.assertTrue(torch.equal(self.call(self.model), self.call(api)))
            self.assertEqual(api.projections, 0)

    def test_unowned_or_changed_projection(self):
        with self.scoped() as api:
            self.model.w = self.w.clone()
            self.call(api)
            self.model.w = self.w.float()
            self.call(api, self.x.float())
            self.model.w = self.w
            self.assertEqual(api.projections, 0)
            self.call(api)
        self.assertEqual(api.projections, 1)

    def test_strides_and_foreign_mode(self):
        with self.scoped() as api:
            self.call(api, torch.ones(1, 3, 2048, dtype=torch.float16)[:, :, ::2])
            with route._Prefill(self.kernel, {}, 3):
                self.call(api)
            self.assertEqual(api.projections, 0)
            self.call(api)
            self.assertEqual(api.projections, 1)

    def test_interrupt_restores_dispatch(self):
        original = route._get_current_dispatch_mode()
        self.kernel.fail = True
        with self.assertRaises(InterruptedError), self.scoped() as api:
            self.call(api)
        self.assertIs(route._get_current_dispatch_mode(), original)
        self.assertTrue(torch.equal(self.call(self.model), self.call(api)))
        self.assertEqual(self.kernel.calls, 1)

    def test_foreign_thread_and_task_do_not_dispatch(self):
        with self.scoped() as api:
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(self.call, api).result(timeout=5)

            async def other():
                self.call(api)

            asyncio.run(other())
            self.assertEqual(self.kernel.calls, 0)
            self.call(api)
            self.assertEqual(self.kernel.calls, 1)

    def test_mode_restricted_to_one_weight_call(self):
        with torch.inference_mode(), route._Prefill(self.kernel, {self.w.data_ptr(): self.w}, 3):
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(self.call, self.model).result(timeout=5)
            self.assertEqual(self.kernel.calls, 0)
            self.call(self.model)
            self.call(self.model)
        self.assertEqual(self.kernel.calls, 1)

    def test_no_grad_bypass(self):
        with self.scoped() as api:
            with torch.enable_grad():
                self.model.w.requires_grad_(True)
                out = api.model(inputs_embeds=self.x, cache=None, use_cache=True)
                self.assertTrue(out.requires_grad)
        self.assertEqual(self.kernel.calls, 0)

    def test_failure_to_verify_seal_is_closed(self):
        with self.assertRaises(ValueError):
            route._approved(__file__, "b" * 64)
        with self.assertRaises(ValueError):
            route._Kernel(__file__, "d" * 64)

    def test_cached_decoder_keeps_ownership_through_prefill(self):
        from inkling_duplex import qwen_cpu_decode as cached

        weight = torch.ones(6144, 1, 4, dtype=torch.float16)

        def body(inputs_embeds, cache, use_cache):
            if cache is None:
                layer = SimpleNamespace(record_past=False, conv_states={0: weight.new_zeros((1, 6144, 4))})
                result = torch.nn.functional.linear(inputs_embeds, self.w)
                return result, SimpleNamespace(layers=[layer])
            joined = torch.cat([cache.layers[0].conv_states[0], weight.new_ones((1, 6144, 1))], dim=-1)
            return torch.conv1d(joined, weight, None, padding=0, groups=6144), cache

        def invoke(**kwargs):
            result, cache = body(**kwargs)
            return SimpleNamespace(result=result, cache=cache)

        self.model.model = invoke
        with patch.object(cached, "_weights", return_value={0: weight}), self.scoped(cached=True) as api:
            state = self.call(api).cache
            output = self.call(api, self.x[:, :1], cache=state)
            self.assertEqual((api.projections, api.updates), (1, 1))
            self.assertIs(output.cache, state)
        self.call(api, self.x[:, :1], cache=state)
        self.assertEqual((api.projections, api.updates), (1, 1))

    def test_isa_audit_requires_balanced_streaming_and_image(self):
        program = [
            (0x04BF5820, "rdsvl"), (0xD65F03C0, "ret"), (0xD503477F, "smstart"),
            *((0x80800000 + i, "fmopa") for i in range(4)),
            (0xD503467F, "smstop"), (0xD65F03C0, "ret"),
        ]

        def audit(ops, change=False):
            image = b"".join(struct.pack("<I", word) for word, _ in ops)
            listing = [f"{4 * i:016x} {word:08x} {name}" for i, (word, name) in enumerate(ops)]
            listing.insert(2, "_d16_outer:")
            listing.insert(0, "_d16_vector_bytes:")
            with patch.object(isa, "text_range", return_value=(0, len(image))):
                return isa.audit("\n".join(listing), bytes(len(image)) if change else image)

        self.assertEqual(audit(program)["fmopa"], 4)
        with self.assertRaises(ValueError):
            audit(program, change=True)
        with self.assertRaisesRegex(ValueError, "unbalanced_return"):
            audit(program[:-2] + program[-1:])

    def test_isa_width_and_rounding_contract(self):
        self.assertTrue(isa.outer_word(0x80800000))
        self.assertTrue(isa.outer_word(0x80945660))
        for other in (0x81A00000, 0xA1A00000, 0xD503477F, 0x80800010):
            self.assertFalse(isa.outer_word(other))
        with self.assertRaises(ValueError):
            isa.audit("", bytes(4096))

    def test_primary_gate_enforces_each_tail(self):
        def clocks(first, total, p95, later):
            return {"first": {"wall": {"p50": first, "p95": first}},
                    "full": {"cpu": {"total": total}, "wall": {"p95": p95}},
                    "later": {"wall": {"p50": later}}}
        stock = clocks(100, 100, 100, 100)
        self.assertTrue(stats.qualifies({"d15": stock, "sme": clocks(80, 90, 105, 105)}))
        for position in range(4):
            values = [80, 90, 105, 105]
            values[position] += 1
            self.assertFalse(stats.qualifies({"d15": stock, "sme": clocks(*values)}))

    def test_micro_gate_preserves_reversed_failure(self):
        plan = {"micro": {"shapes": [[1024, 512, 12]], "rows": [111], "repeats": 1}}
        rows = [dict(key=[i, 111, 1024, 512], repeat=0, stock=[100] * 3, sme=[69] * 3,
                     order=["sme", "stock"] if i else ["stock", "sme"]) for i in (0, 1)]
        setup = [[12] * 3, [12] * 3]
        self.assertTrue(stats.synthetic(rows, plan, setup)["eligible"])
        rows[1]["sme"][0] = 70
        self.assertFalse(stats.synthetic(rows, plan, setup)["eligible"])
        with self.assertRaises(ValueError):
            stats.synthetic(rows[:1], plan, setup)
        rows[1]["order"].reverse()
        with self.assertRaisesRegex(ValueError, "micro_order"):
            stats.synthetic(rows, plan, setup)
