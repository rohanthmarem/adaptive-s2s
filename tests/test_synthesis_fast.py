from __future__ import annotations

import io
import unittest
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace

from scripts.synthesis_fast import bundle, guard, measure, study


def node(name, kind, inputs=(), custom=False, attrs=None):
    attributes = [SimpleNamespace(name=k, type=2, i=v) if isinstance(v, int)
                  else SimpleNamespace(name=k, type=7, ints=v) for k, v in (attrs or {}).items()]
    return SimpleNamespace(name=name, op_type=kind, input=list(inputs), output=[name],
                           domain="adaptive.speech" if custom else "", attribute=attributes)


def synthetic_graph():
    nodes = [node("norm", "Div"), node("scale", "Add")]
    for i in range(48):
        prefix = f"/decoder/generator/block{i}/"
        mul = node(prefix + "adain/Mul", "Mul", ["scale", "norm"])
        add = node(prefix + "adain/Add", "Add", [mul.name, "bias"])
        snake = node(prefix + "Add", "SpeechSnake", [add.name, "alpha", "inverse"], True)
        taps, dilation = (3, 7, 11)[i % 3], (1, 1, 1, 1, 3, 5)[i % 6]
        pad = taps // 2 * dilation
        conv = node(prefix + "Conv", "SpeechConv", [snake.name, "kernel_" + str(i), "offset"], True,
                    dict(kernel_shape=[taps], strides=[1], dilations=[dilation], group=1, pads=[pad, pad]))
        nodes.extend((mul, add, snake, conv))
    return nodes


class TransformTest(unittest.TestCase):
    def test_grouped_correlation_on_all_basis_vectors(self):
        left = ((4, 0, -5, 0, 1, 0), (0, -4, -4, 1, 1, 0), (0, 4, -4, -1, 1, 0),
                (0, -2, -1, 2, 1, 0), (0, 2, -1, -2, 1, 0), (0, 4, 0, -5, 0, 1))
        right = ((1, 1, 1, 1, 1, 0), (0, 1, -1, 2, -2, 0),
                 (0, 1, 1, 4, 4, 0), (0, 1, -1, 8, -8, 1))
        for taps in (3, 7, 11):
            for tap in range(taps):
                for sample in range(taps + 4):
                    column = sample - 3 * (tap // 3)
                    for offset, combine in enumerate(right):
                        product = sum(combine[i] * left[i][column] * bundle.FILTER_24[i][tap % 3]
                                      for i in range(6)) if 0 <= column < 6 else 0
                        self.assertEqual(product, 24 * (sample == offset + tap))

    def test_rewriter_keeps_shared_normalization_and_dilated_convolutions(self):
        for mode in bundle.MODES:
            graph, filters, count = bundle.rewrite(synthetic_graph(), mode)
            activated, packed = mode != "static", mode != "fused"
            kinds = Counter(n.op_type for n in graph)
            self.assertEqual(kinds["SpeechStaticConv"], 32 * packed)
            self.assertEqual(kinds["SpeechConv"], 48 - 32 * packed)
            self.assertEqual(len(filters), 32 * packed)
            self.assertEqual(kinds["SpeechAffineSnake"], 48 * activated)
            self.assertEqual(count, 48 * activated)
            self.assertEqual(kinds["Div"], 1)
            self.assertEqual(kinds["Add"], 1 if activated else 49)
            for op in graph:
                if op.op_type == "SpeechAffineSnake":
                    self.assertEqual(op.input, ["norm", "scale", "bias", "alpha", "inverse"])
                if op.op_type == "SpeechStaticConv":
                    self.assertIn(op.input[1], filters)

    def test_fail_closed_on_sharing_or_unknown_stride(self):
        for observed in ("/decoder/generator/block0/adain/Add", "/decoder/generator/block0/adain/Mul", "kernel_0"):
            with self.assertRaises(ValueError):
                bundle.rewrite([*synthetic_graph(), node("subscriber", "Identity", [observed])], "combined")
        graph = synthetic_graph()
        graph[5].attribute[1].ints = [2]
        with self.assertRaises(ValueError):
            bundle.rewrite(graph, "static")

    def test_protobuf_field_spans_survive_skipping_and_reordering(self):
        encoded = io.BytesIO()
        bundle.emit(encoded, 1, b"x")
        encoded.write(bytes((16, 128, 2, 25)) + bytes(8))
        bundle.emit(encoded, 150, b"y" * 257)
        fields = list(bundle.fields(encoded, 0, encoded.tell()))
        self.assertEqual([x.number for x in fields], [1, 2, 3, 150])
        self.assertEqual(bundle.payload(encoded, fields[-1]), b"y" * 257)
        target = io.BytesIO()
        bundle.transfer(encoded, target, fields[1].start, fields[2].end)
        self.assertEqual(target.getvalue(), bytes((16, 128, 2, 25)) + bytes(8))
        for value in (0, 1, 127, 128, 16384, 2**64 - 1):
            self.assertEqual(bundle.integer(io.BytesIO(bundle.varint(value))), value)
        for raw in (b"\x00", b"\x0a\x03ab", b"\x80", b"\xff" * 10, b"\x0e"):
            with self.assertRaises(ValueError):
                list(bundle.fields(io.BytesIO(raw), 0, len(raw)))


class ExperimentTest(unittest.TestCase):
    def test_disjoint_cases_and_balanced_reversals(self):
        texts = []
        for split, groups in study.SPLITS.items():
            phrases = [piece for group in groups for prompt in group for piece in prompt.phrases]
            texts.extend(phrases)
            self.assertEqual({x.speed for group in groups for x in group}, set(study.protocol()["targets"]))
            blocks = list(study.schedule(split, "combined"))
            half = len(groups)
            self.assertEqual(len(blocks), half * study.ROUNDS[split])
            for start in range(0, len(blocks), 2 * half):
                first, second = blocks[start:start + half], blocks[start + half:start + 2 * half]
                for left, right in zip(first, reversed(second), strict=True):
                    self.assertEqual(left.positions, right.positions[::-1])
                    self.assertEqual(left.arms, right.arms[::-1])
                    self.assertEqual(left.group, right.group)
                    self.assertEqual(sorted(left.positions), [0, 1, 2])
        self.assertEqual(len(set(texts)), len(texts))
        first = list(study.schedule("development"))[:4]
        pairs = Counter((a, b) for block in first for a, b in zip(block.arms, block.arms[1:]))
        self.assertEqual(len(pairs), 12)
        self.assertEqual(set(pairs.values()), {1})
        with self.assertRaises(ValueError):
            list(study.schedule("reserved"))

    def test_unsafe_points_and_branch_selection(self):
        entry = dict(comparisons=1, length_mismatches=0, pause_mismatches=0, max_edge_shift_samples=0,
                     min_finite_snr_db=None, max_abs_error=0, added_clipped_samples=0)
        interrupt = dict(stale_samples=0, changed_recoveries=0, peak_idle_penalty_ms=0)
        self.assertTrue(measure.valid_quality(entry, interrupt))
        for key, value in (("length_mismatches", 1), ("pause_mismatches", 1), ("min_finite_snr_db", 84.9),
                           ("max_edge_shift_samples", 25), ("added_clipped_samples", 1), ("max_abs_error", 0.00009)):
            self.assertFalse(measure.valid_quality(entry | {key: value}, interrupt))
        for key, value in (("stale_samples", 5), ("changed_recoveries", 1), ("peak_idle_penalty_ms", 15.1)):
            self.assertFalse(measure.valid_quality(entry, interrupt | {key: value}))
        results = {k: dict(decision=dict(quality=k != "combined"), warm={c: dict(ratio=q) for c in measure.RANK})
                   for k, q in zip(bundle.MODES, (0.96, 0.91, 0.77), strict=True)}
        self.assertEqual(measure.choose(results), "static")
        for result in results.values():
            result["decision"]["quality"] = False
        self.assertIsNone(measure.choose(results))

    def test_weighted_total_and_order_gate(self):
        rows = [dict(control={"ms": 1}, trial={"ms": 2}), dict(control={"ms": 9}, trial={"ms": 7})]
        self.assertAlmostEqual(measure.ratio(rows, "ms"), 0.9)
        paired = {k: dict(ratio=0.9, ratio_95=[0.88, 0.95]) for k in measure.CLOCKS}
        slices = {key: {"a": dict(ratios=dict.fromkeys(measure.RANK, 0.9))} for key in ("stratum", "repeat", "order")}
        self.assertTrue(measure.verdict(paired, slices, True)["useful"])
        slices["order"]["a"]["ratios"]["first_wall_ms"] = 1.01
        self.assertFalse(measure.verdict(paired, slices, True)["useful"])
        slices["order"]["a"]["ratios"]["first_wall_ms"] = 0.9
        paired["full_wall_ms"]["ratio_95"][1] = 1.01
        self.assertFalse(measure.verdict(paired, slices, True)["useful"])

    def test_guard_thresholds(self):
        start = guard.Sample(10.6, 800, 104, 1234, 1)

        def check(current, launch=False):
            return guard.stop_reason(current, start, 104, 900, launch)

        self.assertIsNone(check(start, True))
        self.assertEqual(check(replace(start, pressure=2)), "pressure")
        self.assertEqual(check(replace(start, available_gib=10.599), True), "available_memory")
        self.assertEqual(check(replace(start, swap_free_mib=799.99), True), "free_swap")
        self.assertEqual(check(replace(start, swap_used_mib=104.1), True), "swap_growth")
        self.assertIsNone(check(guard.Sample(7, 580, 112, 1234, 1)))
        self.assertEqual(check(replace(start, swap_used_mib=112.1)), "swap_growth")
        self.assertEqual(check(replace(start, swapouts=1235)), "swapouts")
        self.assertEqual(check(replace(start, available_gib=6.99)), "available_memory")
        self.assertEqual(check(replace(start, swap_free_mib=579.9)), "free_swap")
        self.assertEqual(guard.stop_reason(start, start, 104, guard.CAP_MIB, False), "memory_cap")


@unittest.skipUnless(find_spec("numpy"), "Numeric checks require the project environment")
class WaveformTest(unittest.TestCase):
    def test_waveform_checks_every_sample_and_scheduled_pause(self):
        import numpy as np

        reference = np.full(1800, 0.2, dtype="f")
        reference[150:1450] = 0
        same = measure.waveform(reference, reference.copy())
        self.assertTrue(same["exact"])
        self.assertEqual(same["reference_pauses"], 1)
        self.assertEqual(same["max_error"], 0)
        candidate = reference.copy()
        candidate[45] = 1.01
        candidate[149] = 0
        candidate[:30] = 0
        changed = measure.waveform(reference, candidate)
        self.assertEqual(changed["added_clipped"], 1)
        self.assertFalse(changed["pauses_equal"])
        self.assertEqual(changed["edge_shift"], 30)
        shortened = measure.waveform(reference, reference[:-1])
        summary = measure.wave_summary([same, shortened, changed])
        self.assertEqual(summary["length_mismatches"], 1)
        self.assertEqual(summary["float32_identical"], 1)
        self.assertLess(summary["min_finite_snr_db"], 85)

    def test_input_signatures_include_tokens_style_speed_and_reported_duration(self):
        import numpy as np

        from scripts.synthesis_fast.worker import input_signature

        values = dict(speed=np.array([0.94], dtype="f"), style=np.array([1.0]), tokens=np.array([2, 4]))
        one = input_signature([(values, None)], 0.94)
        for name in ("style", "tokens"):
            changed = values | {name: values[name] + 1}
            self.assertNotEqual(one, input_signature([(changed, None)], 0.94))
        self.assertNotEqual(one, input_signature([(values, np.array([1]))], 0.94))
        with self.assertRaises(ValueError):
            input_signature([(values, None)], 0.85)

    def test_bootstrap_resamples_whole_matched_groups(self):
        rows = [dict(group=i, control=dict.fromkeys(measure.CLOCKS, 10 * index),
                     trial=dict.fromkeys(measure.CLOCKS, 9 * index)) for i in range(4) for index in (1, 2, 6)]
        for result in measure.paired_times(rows).values():
            self.assertEqual(result["ratio_95"], [0.9, 0.9])
            self.assertEqual(result["faster"], 12)

    def test_transform_tail_uses_exact_zero_padding(self):
        import numpy as np

        for taps in (3, 7, 11):
            signal = np.arange(4 * taps, dtype="f").reshape(2, 2, taps)
            packed = bundle.pack(signal)
            padded = np.pad(signal, ((0, 0), (0, 0), (0, (-taps) % 3)))
            direct = np.einsum("pk,ocgk->pocg", np.asarray(bundle.FILTER_24, dtype="d"),
                               padded.reshape(2, 2, -1, 3)) / 24
            np.testing.assert_array_equal(packed, direct.astype("f"))
