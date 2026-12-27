from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from scripts.synthesis_fast.study import SPLITS
from scripts.synthesis_margin import cases, metrics, policy, score
from scripts.synthesis_margin.graph import normalization
from scripts.synthesis_margin.__main__ import MarginSlot
from scripts.synthesis_margin.plan import ASR_LIMITS, CAP_MIB, SPEED_LIMITS, WAVE_LIMITS


class SilentMargins(unittest.TestCase):
    def test_only_normalized_time_axes_and_centered_variance_can_be_fused(self):
        def node(name, kind, *pins):
            return SimpleNamespace(name=name, op_type=kind, domain="", input=pins, attribute=[])

        nodes = {n.name: n for n in (
            node("mean", "ReduceMean", "signal", "t"),
            node("centered", "Sub", "signal", "mean"),
            node("square", "Mul", "centered", "centered"),
            node("variance", "ReduceMean", "square", "t"),
            node("safe", "Add", "variance", "eps"),
            node("std", "Sqrt", "safe"),
            node("out", "Div", "centered", "std"),
        )}
        tensors = dict(t=SimpleNamespace(data_type=7, int64_data=(2,)), eps=SimpleNamespace(data_type=1))
        self.assertEqual(normalization("out", nodes, tensors), ("signal", "eps", set(nodes)))
        tensors["t"].int64_data = (1,)
        with self.assertRaises(ValueError):
            normalization("out", nodes, tensors)
        tensors["t"].int64_data = (-1,)
        nodes["square"].input = ("centered", "signal")
        with self.assertRaises(ValueError):
            normalization("out", nodes, tensors)

    def test_both_sides_come_from_durations_only(self):
        self.assertEqual(policy.predict([17, 23, 3, 7, 1], True), policy.Cut(16, 14))
        self.assertEqual(policy.predict([17, 23, 3, 7, 1], False), policy.Cut(16, 0))
        self.assertEqual(policy.predict([50, 1, 40, 1], True), policy.Cut(22, 16))
        self.assertEqual(policy.predict([1, 34, 5, 1], True), policy.Cut(0, 10))

    def test_small_or_invalid_sequences_do_not_lose_context(self):
        for durations in ([], [19, 5, 1], [21, 0, 7, 1], [17, 1, 3, 1]):
            self.assertEqual(policy.predict(durations, True), policy.Cut())
        for start in range(1, 30):
            for gap in range(1, 20):
                signal = [start, 10, gap, 1]
                total = 2 * sum(signal)
                cut = policy.predict(signal, True)
                left, end = cut.span(total)
                self.assertGreaterEqual(end - left, min(total, policy.MIN_RETAINED))
                self.assertEqual(total - end + left, cut.omitted())

    def test_independent_support_check_includes_cosine_fades(self):
        cut = policy.Cut(2, 4)
        self.assertEqual(policy.overlap(cut, 720, 1320), (0, 0))
        self.assertEqual(policy.overlap(cut, 719, 1200), (1, 120))
        self.assertEqual(policy.overlap(policy.Cut(0, 1), 0, 415), (0, 5))
        self.assertEqual(policy.overlap(policy.Cut(), 0, 0), (0, 0))


class PairedSchedule(unittest.TestCase):
    def test_no_shared_phrases_or_missing_strata(self):
        collected = {tuple(metrics.words(phrase)) for split in SPLITS.values() for group in split
                     for turn in group for phrase in turn.phrases}
        for split, count in (("development", 15), ("reserved", 36)):
            turns = [turn for group in cases.GROUPS[split] for turn in group]
            self.assertEqual(len(turns), count)
            self.assertEqual(sum(len(t.phrases) > 1 for t in turns), count // 3)
            for turn in turns:
                for phrase in turn.phrases:
                    normalized = tuple(metrics.words(phrase))
                    self.assertNotIn(normalized, collected)
                    collected.add(normalized)
                self.assertTrue(0.85 <= turn.speed <= 1.15)
        self.assertNotIn(tuple(metrics.words(cases.INTERRUPT)), collected)
        with self.assertRaises(ValueError):
            list(cases.schedule("reserved", None))

    def test_matched_order_and_true_cold_denominators(self):
        for split in ("development", "reserved"):
            blocks = list(cases.schedule(split, "compensated"))
            self.assertEqual(len(blocks), 10 if split == "development" else 72)
            arms = cases.DEV_ARMS if split == "development" else (*cases.CONTROLS, "compensated")
            for arm in arms:
                self.assertEqual(Counter(b.arms.index(arm) for b in blocks),
                                 {k: len(blocks) // len(arms) for k in range(len(arms))})
            indexed = {(b.group, b.repeat): b for b in blocks}
            for block in blocks:
                self.assertCountEqual(block.positions, (0, 1, 2))
                reverse = indexed[block.group, block.repeat ^ 1]
                self.assertEqual(block.arms, reverse.arms[::-1])
                self.assertEqual(block.positions, reverse.positions[::-1])
            if split == "reserved":
                cold = Counter((b.group, b.cold) for b in blocks)
                self.assertEqual(len(cold), 36)
                self.assertEqual(set(cold.values()), {2})
                self.assertEqual(len(list(score.jobs(split, "compensated"))), 219)

    def test_seal_rejects_missing_jobs_and_reordered_requests(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            for name, job in score.jobs("development", None):
                directory = root / name
                directory.mkdir()
                (directory / "job.json").write_text(json.dumps(job | {"identity": "held"}))
                (directory / "record.json").write_text("{}")
            baseline = score.seal(root, "development", None, "held")
            self.assertEqual(baseline["jobs"], 55)
            with self.assertRaises(ValueError):
                score.seal(root, "development", None, "other")
            path = root / "0-0-crop" / "record.json"
            path.write_text('{"test":2}')
            self.assertNotEqual(baseline, score.seal(root, "development", None, "held"))
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                score.seal(root, "development", None, "held")


class DecisionRules(unittest.TestCase):
    def test_word_alignment_counts_phrase_and_sentence_boundaries(self):
        turn = cases.say("test", 1, "It's so cold. Stay warm.", "The cat left.")
        self.assertEqual(metrics.words("12 chairs, 27"), ["twelve", "chairs", "27"])
        self.assertEqual(metrics.word_score(turn, "It’s so cold stay warm the cat left"),
                         dict(words=8, errors=0, edge_words=6, edge_misses=0))
        self.assertEqual(metrics.word_score(turn, "its so stay warm the dog"),
                         dict(words=8, errors=3, edge_words=6, edge_misses=2))
        self.assertEqual(metrics.word_score(turn, "")["edge_misses"], 6)
        self.assertEqual(metrics.word_score(turn, "It's so cold stay very warm the cat left")["errors"], 1)

    def test_selection_prioritizes_valid_cuts_then_drift_then_cpu(self):
        def result(distance, cpu):
            return dict(wave=dict(p95_spectral_distance=distance), quality_failures=[], compared={
                arm: dict(timings=dict(first_ms=dict(ratio=0.89), cpu_ms=dict(ratio=cpu)))
                for arm in cases.CONTROLS
            })
        ready = dict(crop=result(0.13, 0.83), compensated=result(0.11, 0.95))
        self.assertEqual(score.selection(ready), "compensated")
        ready["crop"]["wave"]["p95_spectral_distance"] = 0.11
        self.assertEqual(score.selection(ready), "crop")
        ready["crop"]["quality_failures"].append("lost_reference_samples")
        self.assertEqual(score.selection(ready), "compensated")
        ready["compensated"]["compared"]["fused"]["timings"]["cpu_ms"]["ratio"] = 1
        self.assertIsNone(score.selection(ready))

    def test_cuts_recovery_asr_and_order_are_independent_gates(self):
        maximum = ASR_LIMITS["reserved"]
        self.assertEqual(metrics.passes("reserved", WAVE_LIMITS, maximum), [])
        for key in WAVE_LIMITS:
            self.assertEqual(metrics.passes("reserved", WAVE_LIMITS | {key: WAVE_LIMITS[key] + 1}, maximum), [key])
        self.assertEqual(metrics.passes("reserved", WAVE_LIMITS, maximum | {"extra_edge_misses": 3}),
                         ["extra_edge_misses"])
        compared = {arm: dict(
            timings={key: dict(ratio=limit, ratio_95=[0.6, 0.98]) for key, limit in limits.items()},
            order={"a": dict(first_ms=0.92, cpu_ms=0.92)}, stratum={"short": dict(first_ms=0.94, cpu_ms=0.91)},
        ) for arm, limits in SPEED_LIMITS.items()}
        self.assertEqual(score.timing_passes(compared), [])
        compared["fused"]["order"]["a"]["cpu_ms"] = 1
        compared["accelerate"]["timings"]["first_ms"]["ratio_95"][1] = 1
        self.assertCountEqual(score.timing_passes(compared), ["fused.cpu_ms.order", "accelerate.first_ms.uncertain"])

    def test_guard_rejects_oversized_worker_before_sampling(self):
        slot = MarginSlot.__new__(MarginSlot)
        with self.assertRaisesRegex(SystemExit, "cap"):
            slot.check(CAP_MIB)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires the separate numerical window")
class NumericChecks(unittest.TestCase):
    def test_subgraph_crop_preserves_style_sample_origin_and_cancel_options(self):
        import numpy as np
        from scripts.synthesis_margin.render import ContextSession, EDGE, FEATURES, SOURCE_WAVE

        durations = np.array([16, 30, 4, 6, 1], dtype=np.int64)
        total = int(2 * durations.sum())
        style = np.zeros((1, 256), dtype="f")
        feed = dict(tokens=np.array([[0, 60, 50, 4, 0]]), style=style)
        signal = np.arange(total * policy.FRAME + policy.LOOKAROUND, dtype="f")[None, :]
        features = np.arange(512 * total, dtype="f").reshape(1, 512, total)
        calls = []
        cancel = object()

        def utterance(outputs, inputs, options):
            self.assertIs(inputs, feed)
            self.assertIs(options, cancel)
            return features, signal, durations

        def vocoder(outputs, inputs, options):
            calls.append(inputs)
            self.assertIs(inputs["style"], style)
            self.assertIs(options, cancel)
            size = inputs[FEATURES].shape[-1] * policy.FRAME
            body = np.zeros(size, dtype="f")
            body[policy.FRAME] = 0.1
            return [body]

        speech = ContextSession.__new__(ContextSession)
        speech.arm = "compensated"
        speech.ends = {4}
        speech.utterance = SimpleNamespace(run=utterance)
        speech.vocoder = SimpleNamespace(run=vocoder)
        speech.events = []
        speech.fade = np.linspace(0, 1, policy.FADE)
        speech.force = False
        response, = speech.run(None, feed, cancel)
        self.assertEqual(len(response), total * policy.FRAME)
        self.assertEqual(np.argmax(response), 15 * policy.FRAME)
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(calls[0][EDGE], [14, 12])
        np.testing.assert_array_equal(calls[0][FEATURES], features[..., 14:-12])
        np.testing.assert_array_equal(calls[0][SOURCE_WAVE], signal[..., 14 * policy.FRAME:-12 * policy.FRAME])
        speech.force = True
        recovered, = speech.run(None, feed, cancel)
        self.assertEqual(len(calls), 3)
        self.assertEqual(np.argmax(recovered), policy.FRAME)
        self.assertEqual(speech.events[-1]["fallback"], "forced")
        np.testing.assert_array_equal(calls[2][EDGE], [0, 0])
        np.testing.assert_array_equal(calls[2][FEATURES], features)
        np.testing.assert_array_equal(calls[2][SOURCE_WAVE], signal)

    def test_risk_and_restore_are_side_specific(self):
        import numpy as np

        original = np.zeros(1200, dtype="f")
        original[400:800] = 0.25
        original[0] = 0.1
        self.assertIsNone(policy.risk(original, policy.Cut(0, 2)))
        self.assertEqual(policy.risk(original, policy.Cut(1, 2)), "leading")
        original[0] = 0
        original[-200:] = 0.007
        self.assertEqual(policy.risk(original, policy.Cut(0, 2)), "trailing")
        original[-200:] = 0.0
        fade = np.linspace(0, 1, policy.FADE)
        recovered = policy.restore(original, policy.Cut(1, 2), fade)
        self.assertEqual(len(recovered), len(original) + 3 * policy.FRAME)
        np.testing.assert_array_equal(original, recovered[300:-600])
        original[500] = 1.1
        self.assertEqual(policy.risk(original, policy.Cut(1, 2)), "overrange")
        original[500] = np.nan
        self.assertEqual(policy.risk(original, policy.Cut(1, 2)), "nonfinite")

    def test_counterfactual_support_and_net_work_count_failed_attempts(self):
        import numpy as np

        pcm = np.zeros(24000, dtype="f")
        pcm[4000:-4000] = 0.4 * np.sin(2 * np.pi * np.arange(16000) * 203 / policy.RATE)
        clean = dict(head=3, tail=2, fallback=None, frames=80)
        exact = metrics.drift(pcm, pcm, clean)
        self.assertEqual(exact["lost"], 0)
        self.assertEqual(exact["median_pitch_error_cents"], 0)
        self.assertEqual(exact["spectral_distance"], 0)
        rejected = metrics.drift(pcm, pcm, clean | dict(head=20, fallback="leading"))
        self.assertGreater(rejected["proposal_overlap"], 0)
        self.assertEqual(rejected["lost"], 0)
        result = metrics.summary([exact, rejected])
        self.assertEqual(result["wasted_retry_frames"], 58)
        self.assertEqual(result["net_avoided_fraction"], (5 - 58) / 160)
        self.assertEqual(result["exact_calls"], 2)
        self.assertEqual(metrics.drift(pcm, pcm, clean | dict(head=20))["lost"], rejected["proposal_overlap"])

    def test_paired_totals_and_intervals_use_all_repeats(self):
        rows = [dict(group=g, reference={"cpu_ms": 2 + g}, test={"cpu_ms": 1 + g / 2}) for g in range(4) for _ in range(3)]
        series = score.timing_series(rows, "cpu_ms")
        self.assertEqual(series["pairs"], 12)
        self.assertEqual(series["ratio_95"], [0.5, 0.5])
        self.assertEqual(series["faster"], 12)
