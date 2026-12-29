import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from inkling_duplex.tone_mlx import ToneMLX
from scripts.v6_tone_generate import ToneGenerator
from scripts.v6_tone_teacher import score, trace
from tests.test_v6_tone_generate import (
    LAYOUT, PROMPT, STOPS, Array, Embedding, Text, checkpoint, numpy_backend,
)


EOS = STOPS[0]


def logsumexp(logits, axis):
    data = np.asarray(logits)
    if axis != 1 or data.ndim != 2 or data.shape[1] != LAYOUT.vocab or data.dtype != np.float32:
        raise AssertionError("Expected a full FP32 vocabulary normalizer")
    peak = data.max(axis=1)
    mass = np.exp(data - peak[:, None]).sum(axis=1, dtype=np.float64)
    return (peak + np.log(mass)).astype(np.float32)


class Projection(Embedding):
    def __init__(self):
        super().__init__()
        self.counts = []

    def as_linear(self, hidden):
        count = hidden.shape[0]
        if not 1 <= count <= 16 or hidden.shape != (count, LAYOUT.width) or hidden.dtype != np.float16:
            raise AssertionError("Expected a bounded block of final hidden rows")
        self.counts.append(count)
        logits = Array(np.full((count, LAYOUT.vocab), -12, np.float16))
        logits[:, 42] = 1
        logits[:, 7] = -1
        logits[:, 5001] = hidden[:, 1]
        logits[:, EOS] = hidden[:, 2]
        if self.bad:
            logits[:, -1] = -np.inf
        return logits


class CausalModel:
    def __init__(self):
        self.training = False
        self.embed_tokens = Projection()
        self.calls = []
        self.fail_offset = None
        self.drift_offset = None

    def __call__(self, ids, *, cache):
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != np.int32:
            raise AssertionError("Expected one unpadded int32 sequence")
        offset = 0 if cache is None else cache[0].step
        self.calls.append((None if cache is None else cache[0].serial, ids[0].tolist()))
        if cache is not None:
            cache[0].step += ids.shape[1]
            if self.fail_offset == offset:
                raise RuntimeError("simulated cache failure")
        h = Array(np.zeros((*ids.shape, LAYOUT.width), np.float16))
        h[:, :, 0] = 2 * (ids % 2) - 1
        h[:, :, 1] = (ids % 3 - 1) / 2
        h[:, :, 2] = ((offset + np.arange(ids.shape[1])) % 4 - 2) / 4
        if cache is not None and self.drift_offset == offset:
            h[0, 0, 0] *= -1
        return h


def oracle(prompt, answer, coefficient):
    logp, choices = [], []
    for index, target in enumerate(answer):
        last = prompt[-1] if index == 0 else answer[index - 1]
        change = (2 if last % 2 else -2) * coefficient
        logits = {
            42: 1 + change,
            7: -1 - change,
            5001: (last % 3 - 1) / 2,
            EOS: ((len(prompt) - 1 + index) % 4 - 2) / 4,
        }
        mass = (LAYOUT.vocab - len(logits)) * math.exp(-12)
        mass += sum(math.exp(value) for value in logits.values())
        logp.append(logits.get(target, -12) - math.log(mass))
        choices.append(max(logits, key=lambda i: (logits[i], -i)))
    return np.array(logp), choices


class ToneTeacherTests(unittest.TestCase):
    def setUp(self):
        modules = numpy_backend()
        core = modules["mlx.core"]
        core.broadcast_to = np.broadcast_to
        core.take_along_axis = np.take_along_axis
        core.logsumexp = logsumexp
        self.enterContext(patch.dict(sys.modules, modules))
        self.text = Text()
        self.model = self.text.model = CausalModel()
        self.decoder = SimpleNamespace(text=self.text)
        self.generator = ToneGenerator(self.decoder, *checkpoint())

    def test_all_routes_by_reference_match_closed_form_including_stop(self):
        answers = [[5001, 7, EOS], [42, 5000, 7, 42, EOS], [7, EOS]]
        tones = [None, np.int64(0), 1, [0.75, 0.25, 0, 0], 2, 3, 0]
        result = score(self.generator, PROMPT, answers, iter(tones), STOPS)
        expected = [[oracle(PROMPT, y, c)[0].mean() for y in answers] for c in (0, 1, -1, 0.5, 0, 0, 1)]
        self.assertEqual(result.shape, (len(tones), len(answers)))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result, expected, rtol=0, atol=2e-6)
        np.testing.assert_array_equal(result[1], result[-1])
        self.assertEqual(self.model.calls, [(None, PROMPT + y[:-1]) for y in answers])
        self.assertEqual(self.model.embed_tokens.counts, [3, 5, 2])
        self.assertEqual(self.text.slots, [])

    def test_correction_to_other_tokens_changes_out_of_support_gold_probability(self):
        answer = [5001, EOS]
        rows = trace(self.generator, PROMPT, answer, [None, 0], STOPS)
        self.assertTrue(np.all(rows.fresh_logp[1] < rows.fresh_logp[0]))
        for k in (0, 1):
            np.testing.assert_allclose(rows.fresh_logp[k], oracle(PROMPT, answer, k)[0], rtol=0, atol=2e-6)

    def test_gold_prefix_trace_is_causal_and_reports_every_prediction(self):
        answer = [5001, 24, 7, 42, EOS]
        tones = [0, 1, None, np.array([0.75, 0.25, 0, 0], np.float32)]
        rows = trace(self.generator, PROMPT, answer, iter(tones), STOPS)
        expected = [(None, PROMPT + answer[:-1]), (0, PROMPT)] + [(0, [i]) for i in answer[:-1]]
        self.assertEqual(self.model.calls, expected)
        self.assertEqual(rows.fresh_logp.shape, (4, 5))
        self.assertEqual(rows.fresh_logp.dtype, np.float64)
        np.testing.assert_array_equal(rows.fresh_logp, rows.incremental_logp)
        np.testing.assert_array_equal(rows.fresh_ids, rows.incremental_ids)
        np.testing.assert_array_equal(rows.hidden_rel_l2, np.zeros(5))
        for k, coefficient in enumerate((1, -1, 0, 0.5)):
            logp, greedy = oracle(PROMPT, answer, coefficient)
            np.testing.assert_allclose(rows.fresh_logp[k], logp, rtol=0, atol=2e-6)
            np.testing.assert_array_equal(rows.fresh_ids[k], greedy)
        self.assertIsNone(self.text.slots[0]())
        changed = trace(self.generator, PROMPT, [5001, 24, 8, 39, EOS], tones, STOPS)
        np.testing.assert_array_equal(changed.fresh_ids[:, :3], rows.fresh_ids[:, :3])
        np.testing.assert_array_equal(changed.fresh_logp[:, :2], rows.fresh_logp[:, :2])
        scores = score(self.generator, PROMPT, [answer], tones, STOPS)
        np.testing.assert_array_equal(scores[:, 0], rows.fresh_logp.mean(axis=1))

    def test_trace_exposes_incremental_drift_at_exact_position(self):
        self.model.drift_offset = len(PROMPT)
        rows = trace(self.generator, PROMPT, [5001, 24, EOS], [0], STOPS)
        self.assertGreater(rows.hidden_rel_l2[1], 0)
        self.assertEqual(np.flatnonzero(rows.hidden_rel_l2).tolist(), [1])
        self.assertEqual(np.flatnonzero(rows.fresh_ids != rows.incremental_ids).tolist(), [1])
        self.assertNotEqual(rows.fresh_logp[0, 1], rows.incremental_logp[0, 1])

    def test_bounded_projection_is_shared_across_tones_including_partial_block(self):
        answer = [42, 7] * 8 + [EOS]
        result = score(self.generator, np.array(PROMPT), [np.array(answer)], [None, 1], STOPS)
        self.assertEqual(self.model.embed_tokens.counts, [16, 1])
        self.assertEqual(len(self.model.calls), 1)
        for i, c in enumerate((0, -1)):
            self.assertAlmostEqual(result[i, 0], oracle(PROMPT, answer, c)[0].mean(), delta=2e-6)

    def test_inclusive_prompt_and_reference_bounds_keep_the_final_stop(self):
        prompt = [1] * 224
        answer = [5001] * 191 + [EOS]
        result = score(self.generator, prompt, [answer], [None], STOPS)
        self.assertEqual(self.model.embed_tokens.counts, [16] * 12)
        self.assertEqual(self.model.calls, [(None, prompt + answer[:-1])])
        self.assertAlmostEqual(result.item(), oracle(prompt, answer, 0)[0].mean(), delta=2e-6)

    def test_no_readout_for_raw_scoring_or_raw_trace(self):
        generator = ToneGenerator(self.decoder)
        with patch.object(ToneMLX, "prepare", side_effect=AssertionError), patch.object(
            ToneMLX, "__call__", side_effect=AssertionError
        ):
            for candidate in (generator, self.generator):
                value = score(candidate, PROMPT, [[7, EOS]], [None], STOPS)
                rows = trace(candidate, PROMPT, [7, EOS], [None], STOPS)
                self.assertEqual(value.item(), rows.incremental_logp.mean())
            with self.assertRaises(ValueError):
                score(generator, PROMPT, [[7, EOS]], [0], STOPS)

    def test_live_stream_is_untouched_on_success_and_diagnostic_error(self):
        with self.generator.stream(PROMPT, None, STOPS, 2) as live:
            first = next(live)
            score(self.generator, PROMPT, [[7, EOS]], [1], STOPS)
            self.model.fail_offset = len(PROMPT)
            with self.assertRaisesRegex(RuntimeError, "cache failure"):
                trace(self.generator, PROMPT, [5001, EOS], [None, 0], STOPS)
            self.assertIsNone(self.text.slots[1]())
            self.assertEqual(self.text.slots[0]().step, len(PROMPT))
            self.model.fail_offset = None
            trace(self.generator, PROMPT, [5001, EOS], [1], STOPS)
            self.assertIsNone(self.text.slots[2]())
            self.assertEqual(next(live).index, 1)
            self.assertEqual(self.model.calls[-1], (0, [first.token_id]))
        self.assertIsNone(self.text.slots[0]())

    def test_zero_id_stop_and_single_token_prompt_are_scored(self):
        value = score(self.generator, [1], [[42, 0]], [0], [0, 1])
        self.assertAlmostEqual(value.item(), oracle([1], [42, 0], 1)[0].mean(), delta=2e-6)
        self.assertEqual(self.model.calls, [(None, [1, 42])])

    def test_rejects_missing_early_duplicate_and_secondary_stops_before_forward(self):
        for bad in ([], [EOS], [1], [1, 5], [1, EOS, 7, EOS], [EOS, EOS], [1, STOPS[1]],
                    [1, STOPS[1], EOS], [248045, EOS], [True, EOS], [-1, EOS], [LAYOUT.vocab, EOS],
                    [1] * 192 + [EOS], [[1], [EOS]], {1, EOS}):
            with self.subTest(answer=bad), self.assertRaises(ValueError):
                score(self.generator, PROMPT, [[7, EOS], bad], [None], STOPS)
        for stops in ([], [EOS, EOS], set(STOPS), [-1], [True], [LAYOUT.vocab]):
            with self.subTest(stops=stops), self.assertRaises(ValueError):
                trace(self.generator, PROMPT, [7, EOS], [0], stops)
        self.assertEqual(self.model.calls, [])
        self.assertEqual(self.text.slots, [])

    def test_prompt_and_tone_validation_precede_forward(self):
        for prompt in ([], [-1], [248044], [248070], [248071], [248076], [0] * 225, [False], [1.0]):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                score(self.generator, prompt, [[7, EOS]], [0], STOPS)
        for tones in ([], None, [0, True], [4], [-1], [[0.1] * 4], [[1, -1, 1, 0]], [[0, 0, 0, np.nan]]):
            with self.subTest(tones=tones), self.assertRaises(ValueError):
                score(self.generator, PROMPT, [[7, EOS]], tones, STOPS)
        with self.assertRaises(ValueError):
            score(self.generator, PROMPT, [], [0], STOPS)
        self.assertEqual(self.model.calls, [])

    def test_invalid_logits_anywhere_are_rejected_before_cache_creation(self):
        self.model.embed_tokens.bad = True
        for tone in (None, 0):
            with self.assertRaises(FloatingPointError):
                trace(self.generator, PROMPT, [42, EOS], [tone], STOPS)
        self.assertFalse(self.text.slots)
