import sys
import unittest
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from inkling_duplex.tone_mlx import Layout, ToneMLX
from scripts import v6_tone_generate as generate


LAYOUT = Layout()
PROMPT = [248045, 91, 248046, 248045, 526, 248046, 248045, 727]
STOPS = [248046, 248044]


class Array(np.ndarray):
    def __new__(cls, value, dtype=None):
        return np.asarray(value, dtype=dtype).view(cls)


def scatter(base, ids, values, axis):
    result = base.copy()
    np.put_along_axis(result, ids, values, axis)
    return result


def numpy_backend():
    mlx = ModuleType("mlx")
    core = mlx.core = ModuleType("mlx.core")
    core.array = Array
    core.float16 = np.float16
    core.float32 = np.float32
    core.int32 = np.int32
    core.compile = lambda fn: fn
    core.eval = lambda *arrays: None
    core.rsqrt = lambda x: np.reciprocal(np.sqrt(x))
    core.put_along_axis = scatter
    for name in ("mean", "square", "tanh", "take", "argmax", "all", "isfinite"):
        setattr(core, name, getattr(np, name))
    return {"mlx": mlx, "mlx.core": core}


def checkpoint():
    ids = np.arange(1, LAYOUT.size + 1, dtype=np.int64)
    ids[[0, 1, 41, 6]] = [42, 7, 1, 2]
    state = {
        "A": np.zeros((LAYOUT.rank, LAYOUT.width), np.float32),
        "b": np.zeros(LAYOUT.rank, np.float32),
        "G": np.zeros((4, LAYOUT.rank), np.float32),
        "B": np.zeros((LAYOUT.size, LAYOUT.rank), np.float32),
    }
    state["A"][0, 0] = 1
    state["G"][:2, 0] = [1, -1]
    state["B"][:2, 0] = [2, -2]
    return state, ids


class Embedding:
    def __init__(self):
        self.weight = SimpleNamespace(shape=(LAYOUT.vocab, LAYOUT.width), dtype=np.float16)
        self.stop_id = STOPS[0]
        self.bad = False

    def as_linear(self, hidden):
        if hidden.shape != (1, LAYOUT.width) or hidden.dtype != np.float16:
            raise AssertionError("Expected only the last normalized row")
        logits = Array(np.zeros((1, LAYOUT.vocab), np.float16))
        logits[0, 0] = 1
        if hidden[0, 1]:
            logits[0, self.stop_id] = 10
        if self.bad:
            logits[0, -1] = -np.inf
        return logits


class Slot:
    def __init__(self, serial):
        self.serial = serial
        self.step = 0


class Backbone:
    def __init__(self):
        self.training = False
        self.embed_tokens = Embedding()
        self.calls = []
        self.stop_after = 3

    def __call__(self, ids, *, cache):
        if ids.dtype != np.int32 or ids.ndim != 2 or ids.shape[0] != 1:
            raise AssertionError("Expected a single int32 token row")
        slot, = cache
        self.calls.append((slot.serial, ids[0].tolist()))
        slot.step += 1
        hidden = Array(np.zeros((1, ids.shape[1], LAYOUT.width), np.float16))
        hidden[:, :-1, 0] = -1
        hidden[0, -1, 0] = 1 if slot.step % 2 else -1
        hidden[0, -1, 1] = slot.step == self.stop_after
        return hidden


class Text:
    def __init__(self):
        self.model = Backbone()
        self.args = SimpleNamespace(
            tie_word_embeddings=True, hidden_size=LAYOUT.width, vocab_size=LAYOUT.vocab
        )
        self.training = False
        self.slots = []

    def make_cache(self):
        slot = Slot(len(self.slots))
        self.slots.append(weakref.ref(slot))
        return [slot]


class ToneGenerationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(sys.modules, numpy_backend()))
        self.text = Text()
        self.decoder = SimpleNamespace(text=self.text)
        self.state, self.support = checkpoint()
        self.model = generate.ToneGenerator(self.decoder, self.state, self.support)

    def collect(self, tone, cap=12):
        with self.model.stream(PROMPT, tone, STOPS, cap) as stream:
            events = list(stream)
            self.assertTrue(stream.closed)
        return [event.token_id for event in events]

    def test_full_prompt_then_only_each_selected_token_including_first_correction(self):
        with self.model.stream(PROMPT, np.int64(0), STOPS, 192) as turn:
            self.assertEqual(self.text.model.calls, [])
            first = next(turn)
            self.assertEqual(first.token_id, 42)
            self.assertEqual(self.text.model.calls, [(0, PROMPT)])
            self.assertFalse(turn.closed)
            second, last = turn
            self.assertTrue(turn.closed)
        self.assertEqual([first.index, second.index, last.index], [0, 1, 2])
        self.assertEqual([first.finish_reason, second.finish_reason, last.finish_reason], [None, None, "stop"])
        self.assertEqual([first.is_stop, second.is_stop, last.is_stop], [False, False, True])
        self.assertEqual([second.token_id, last.token_id], [7, STOPS[0]])
        self.assertEqual(self.text.model.calls, [(0, PROMPT), (0, [42]), (0, [7])])
        self.assertIsNone(self.text.slots[0]())

    def test_hard_codes_and_soft_mixtures_are_not_interchangeable(self):
        self.assertEqual(self.collect(1), [7, 42, STOPS[0]])
        self.assertEqual(self.collect([0, 1, 0, 0]), self.collect(1))
        self.assertEqual(self.collect([0.875, 0.125, 0, 0]), self.collect(0))
        self.assertEqual(self.collect(np.array([0.6, 0.4, 0, 0], np.float32)), [0, 0, STOPS[0]])
        self.assertEqual(self.collect(2), self.collect(3))
        self.assertEqual(self.collect(0), [42, 7, STOPS[0]])

    def test_raw_bypass_never_prepares_or_applies_the_readout(self):
        with patch.object(ToneMLX, "prepare", side_effect=AssertionError), patch.object(
            ToneMLX, "__call__", side_effect=AssertionError
        ):
            self.assertEqual(self.collect(None), [0, 0, STOPS[0]])
            self.model = generate.ToneGenerator(self.decoder)
            self.assertEqual(self.collect(None), [0, 0, STOPS[0]])
            with self.assertRaises(ValueError):
                self.collect(0)

    def test_fp32_correction_and_global_not_support_order_tie(self):
        self.state["B"][:2, 0] = 1.0001
        self.model = generate.ToneGenerator(self.decoder, self.state, self.support)
        self.assertEqual(self.collect(0, 1), [7])

    def test_stop_at_cap_and_first_stop_both_terminate_without_extra_steps(self):
        self.text.model.stop_after = 1
        for stop in STOPS:
            self.text.model.embed_tokens.stop_id = stop
            with self.model.stream(PROMPT, 0, STOPS, 1) as turn:
                event = next(turn)
                self.assertEqual((event.token_id, event.is_stop, event.finish_reason), (stop, True, "stop"))
                self.assertIsNone(self.text.slots[-1]())
                self.assertEqual(list(turn), [])
        self.assertEqual(len(self.text.model.calls), 2)
        self.text.model.stop_after = 3
        with self.model.stream(PROMPT, 0, STOPS, 2) as turn:
            self.assertEqual([e.finish_reason for e in turn], [None, "length"])
        self.assertEqual(len(self.text.model.calls), 4)

    def test_interleaved_streams_and_early_close_never_share_state(self):
        with self.model.stream(PROMPT, 0, STOPS, 3) as left, self.model.stream(PROMPT, 1, STOPS, 3) as right:
            self.assertEqual(next(left).token_id, 42)
            self.assertEqual(next(right).token_id, 7)
            left.close()
            left.close()
            self.assertIsNone(self.text.slots[0]())
            self.assertEqual(list(left), [])
            self.assertEqual([e.token_id for e in right], [42, STOPS[0]])
        self.assertEqual(self.text.model.calls, [(0, PROMPT), (1, PROMPT), (1, [7]), (1, [42])])
        self.assertEqual(self.collect(0, 1), [42])
        self.assertTrue(all(slot() is None for slot in self.text.slots))

    def test_consumer_exit_and_nonfinite_failure_dispose_cache(self):
        with self.assertRaisesRegex(RuntimeError, "interrupt"):
            with self.model.stream(PROMPT, 0, STOPS, 3) as turn:
                next(turn)
                raise RuntimeError("interrupt")
        self.assertTrue(turn.closed)
        for tone in (None, 0):
            turn = self.model.stream(PROMPT, tone, STOPS, 3)
            self.text.model.embed_tokens.bad = True
            with self.assertRaises(FloatingPointError):
                next(turn)
            self.assertTrue(turn.closed)
            self.assertIsNone(self.text.slots[-1]())
            self.text.model.embed_tokens.bad = False
        self.assertEqual(self.collect(0), [42, 7, STOPS[0]])

    def test_nonfinite_correction_is_rejected_even_when_the_base_is_finite(self):
        self.state["G"][:2, 0] = [2, -2]
        self.state["B"][0, 0] = np.finfo(np.float32).max
        self.model = generate.ToneGenerator(self.decoder, self.state, self.support)
        self.assertEqual(self.collect(None, 1), [0])
        with np.errstate(over="ignore"), self.assertRaises(FloatingPointError):
            self.collect(0, 1)
        self.assertIsNone(self.text.slots[-1]())

    def test_input_snapshots_survive_mutation(self):
        prompt = np.array(PROMPT, np.int32)
        stops = np.array(STOPS, np.int64)
        weights = np.array([1, 0, 0, 0], np.float32)
        with self.model.stream(prompt, weights, stops, 8) as turn:
            prompt.fill(-1)
            stops.fill(42)
            weights.fill(0)
            self.support.fill(-1)
            self.state["B"].fill(0)
            self.assertEqual([e.token_id for e in turn], [42, 7, STOPS[0]])
        self.assertEqual(self.text.model.calls[0], (0, PROMPT))

    def test_consumer_pauses_count_only_toward_wall_time(self):
        ticks = [int(ms * 1e6) for ms in (0, 1, 6, 9, 1000, 1002)]
        with patch.object(generate, "perf_counter_ns", side_effect=ticks):
            with self.model.stream(PROMPT, 0, STOPS, 2) as turn:
                a, b = turn
        self.assertEqual((a.setup_s, a.step_s, a.active_s, a.elapsed_s), (0.001, 0.003, 0.004, 0.009))
        self.assertEqual((b.setup_s, b.step_s, b.active_s, b.elapsed_s), (0.001, 0.002, 0.006, 1.002))

    def test_bad_requests_are_refused_before_cache_allocation(self):
        for prompt in ([], [-1], [1, -1], [True], [1.5], [LAYOUT.vocab], [[1]], {1}, [1] * 225,
                       np.ma.array([1], mask=True), *([i] for i in generate.PAD_AND_AUDIO)):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                self.model.stream(prompt, 0, STOPS, 2)
        for stops in ([], None, [-1], [LAYOUT.vocab], [False], [[1]], [1.0]):
            with self.subTest(stops=stops), self.assertRaises(ValueError):
                self.model.stream(PROMPT, 0, stops, 2)
        for cap in (True, 0, -1, 193, 4.0):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                self.model.stream(PROMPT, 0, STOPS, cap)
        for code in (True, -1, 4, 2.0, [0], [False, 1, 0, 0], [0.1] * 4, [-0.1, 0.1, 0, 1],
                     [np.nan, 0, 0, 1], [[1.0, 0, 0, 0]], np.ma.array([0.25] * 4, mask=True)):
            with self.subTest(code=code), self.assertRaises(ValueError):
                self.model.stream(PROMPT, code, STOPS, 2)
        self.assertFalse(self.text.slots)
        with self.model.stream([1] * 224, None, set(STOPS), 192) as turn:
            self.assertEqual(next(turn).token_id, 0)
        self.assertIsNone(self.text.slots[0]())

    def test_rejects_partial_checkpoint_and_wrong_decoder(self):
        for state, support in ((self.state, None), (None, self.support)):
            with self.assertRaises(ValueError):
                generate.ToneGenerator(self.decoder, state, support)
        for obj, field, bad in (
            (self.text, "training", True),
            (self.text.model, "training", True),
            (self.text.args, "tie_word_embeddings", False),
            (self.text.args, "hidden_size", 512),
            (self.text.args, "vocab_size", 17),
            (self.text.model.embed_tokens.weight, "dtype", np.float32),
        ):
            with patch.object(obj, field, bad), self.assertRaises(ValueError):
                generate.ToneGenerator(self.decoder)

    def test_loader_delegates_to_the_existing_local_decoder(self):
        module = ModuleType("inkling_duplex.apple_generation")
        module.AppleDecoder = SimpleNamespace(load=Mock(return_value=self.decoder))
        with patch.dict(sys.modules, {module.__name__: module}):
            self.model = generate.ToneGenerator.load("local", ["one.safetensors"], self.state, self.support)
        module.AppleDecoder.load.assert_called_once_with(Path("local"), ["one.safetensors"])
        self.assertEqual(self.collect(0), [42, 7, STOPS[0]])
