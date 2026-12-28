from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def trace(op, channels):
    torch = trial.torch
    qwen = trial.qwen
    original = torch.nn.functional.conv1d
    dot = torch.bmm
    events = []

    def convolution(x, w, bias, padding, groups):
        backend = torch._C._select_conv_backend(x, w, bias, [1], [padding], [1], False, [0], groups)
        y = original(x, w, bias, padding=padding, groups=groups)
        events.append(dict(op="conv1d", backend=str(backend), groups=groups, x=list(x.shape),
                           w=list(w.shape), columns=y.shape[-1]))
        return y

    def batched(x, w):
        y = dot(x, w)
        events.append(dict(op="bmm", groups=x.shape[0], x=list(x.shape), w=list(w.shape),
                           columns=y.shape[-1]))
        return y

    w, initial, sequence = trial.fixture(293, channels, 1)
    conv, cache = trial.context(w, initial)
    with (
        patch.object(qwen, "causal_conv1d_update", wraps=op) as entry,
        patch.object(torch.nn.functional, "conv1d", convolution),
        patch.object(torch, "bmm", batched),
    ):
        y = trial.step(conv, cache, sequence[0], "silu")
    if entry.call_count != 1 or len(events) != 1:
        raise ValueError("cached update dispatch was not observed exactly once")
    if y.shape != (1, channels, 1) or y.dtype != torch.float16 or y.device.type != "cpu":
        raise ValueError("wrong synthetic geometry")
    if cache.layers[0].cumulative_length_linear.item() != 5 or events[0]["groups"] != channels:
        raise ValueError("wrong group count or cache length")
    return events[0]


def assert_single_column(event):
    if event["columns"] != 1:
        raise AssertionError("cached update computed an unused output column")


def dispatch(channels):
    stock = trace(trial.STOCK, channels)
    if stock["op"] != "conv1d" or stock["x"] != [1, channels, 5] or stock["columns"] != 2:
        raise ValueError("stock dispatch differs from registration")
    try:
        assert_single_column(stock)
    except AssertionError as exc:
        red = str(exc)
    else:
        raise ValueError("stock already computes only the retained column")
    events = {"stock": stock}
    for name in ("dot", "crop"):
        event = trace(trial.ARMS[name], channels)
        assert_single_column(event)
        if (event["op"], event["x"], event["w"]) != {
            "dot": ("bmm", [channels, 1, 4], [channels, 4, 1]),
            "crop": ("conv1d", [1, channels, 4], [channels, 1, 4]),
        }[name]:
            raise ValueError("unexpected update route")
        events[name] = event
    return {"red": red, "events": events}


def sequence_check(weights, initial, inputs, activation):
    torch = trial.torch
    states = {name: trial.context(weights, initial.clone()) for name in trial.ARMS}
    pointers = {name: cache.get_conv_state(0).data_ptr() for name, (_, cache) in states.items()}
    history = initial.clone()
    protected = [x.clone() for x in (weights, initial, inputs)]
    failures = dict.fromkeys(trial.ARMS, 0)
    changed_state = dict.fromkeys(trial.ARMS, 0)
    for step, x in enumerate(inputs, 1):
        history = torch.cat((history[:, :, 1:], x), dim=-1)
        values = {}
        for name, (conv, cache) in states.items():
            with trial.implementation(name):
                values[name] = trial.step(conv, cache, x, activation)
            state = cache.get_conv_state(0)
            if state.data_ptr() != pointers[name] or cache.layers[0].cumulative_length_linear.item() != step + 4:
                raise ValueError("cache identity or length changed")
            if not trial.identical(history, state):
                changed_state[name] += 1
            if not torch.isfinite(values[name]).all():
                raise ValueError("unexpected nonfinite fixture")
        for name in values:
            failures[name] += trial.differences(values["stock"], values[name])
    if any(not trial.identical(x, y) for x, y in zip(protected, (weights, initial, inputs))):
        raise ValueError("synthetic source changed")
    if changed_state["stock"] or trial.qwen.causal_conv1d_update is not trial.STOCK:
        raise ValueError("stock cache or restoration error")
    return {"output_bit_mismatches": failures, "state_failures": changed_state, "steps": len(inputs)}


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global trial
        import decode_qwen_conv as trial

    def test_00_cancellation_includes_history_and_every_update(self):
        torch = trial.torch
        for steps in (16, 15):
            w, initial, inputs = trial.fixture(19287, 7, steps, "cancel")
            self.assertEqual(initial.shape, (1, 7, 4))
            self.assertEqual(inputs.shape, (steps, 1, 7, 1))
            stream = torch.cat((initial[0].T, inputs[:, 0, :, 0]))
            self.assertTrue(trial.identical(stream[2:], stream[:-2]))
            self.assertGreater(stream[0].abs().max().item(), 1)
            self.assertLess(stream[1].abs().max().item(), 0.001)
            self.assertTrue(trial.identical(w[:, :2], -w[:, 2:]))

    def test_detect_signed_zero_and_difference_in_last_channel(self):
        torch = trial.torch
        x = torch.zeros(1, 7, 1, dtype=torch.float16)
        y = x.clone()
        y.view(torch.int16)[0, -1, 0] = -32768
        self.assertEqual(trial.differences(x, y), 1)
        self.assertFalse(trial.identical(x, y))
        self.assertFalse(trial.identical(x, x.float()))
        self.assertFalse(trial.identical(x, x.squeeze(-1)))

    def test_01_dispatch_detects_wasted_convolution_column(self):
        with trial.torch.inference_mode():
            result = dispatch(7)
        self.assertIn("unused", result["red"])
        self.assertEqual(result["events"]["dot"]["op"], "bmm")

    def test_known_impulse_and_order(self):
        torch = trial.torch
        w = torch.tensor([[1, 2, 4, 8]], dtype=torch.float16)
        initial = torch.tensor([[[100, 1, 2, 3]]], dtype=w.dtype)
        x = torch.tensor([[[4]]], dtype=w.dtype)
        with torch.inference_mode():
            for name in trial.ARMS:
                conv, cache = trial.context(w, initial)
                with trial.implementation(name):
                    self.assertEqual(trial.step(conv, cache, x, None).item(), 49)
                    self.assertEqual(trial.step(conv, cache, -x, None).item(), -8)

    def test_unsupported_bias_and_multiple_tokens_stay_stock(self):
        torch = trial.torch
        w, initial, inputs = trial.fixture(21, 7, 2)
        for x, bias in [(inputs[0], w[:, 0]), (torch.cat(tuple(inputs), -1), None)]:
            expected_state = initial.clone()
            expected = trial.STOCK(x, expected_state, w, bias, "silu")
            for op in (trial.ARMS["crop"], trial.ARMS["dot"]):
                state = initial.clone()
                actual = op(x, state, w, bias, "silu")
                self.assertTrue(trial.identical(actual, expected))
                self.assertTrue(trial.identical(state, expected_state))

    def test_patch_is_reversible_on_interruption(self):
        with self.assertRaises(InterruptedError), trial.implementation("dot"):
            self.assertIsNot(trial.STOCK, trial.qwen.causal_conv1d_update)
            raise InterruptedError()
        self.assertIs(trial.STOCK, trial.qwen.causal_conv1d_update)

    def test_all_orders_are_balanced_and_reversed(self):
        rows = list(trial.schedule())
        self.assertEqual(len(rows), 96)
        self.assertEqual(len({order for _, _, order in rows}), 6)
        for a, b in zip(rows[:48], reversed(rows[48:])):
            self.assertEqual(a[1], b[1])
            self.assertEqual(a[2], b[2][::-1])

    def test_exact_threshold_costs_both_passes(self):
        self.assertTrue(trial.passes([3_680_000, 3_680_001]))
        for bad in ([3_680_000], [3_679_999, 9_999_999], [4_000_000, 3_679_999]):
            self.assertFalse(trial.passes(bad))

    def test_negative_control_corrupt_state_is_counted(self):
        torch = trial.torch

        def corrupt(x, state, w, bias=None, activation=None):
            result = trial.STOCK(x, state, w, bias, activation)
            state[:, 0, -1].neg_()
            return result

        with torch.inference_mode(), patch.dict(trial.ARMS, {"corrupt": corrupt}):
            result = sequence_check(*trial.fixture(21, 7, 8), "silu")
        self.assertEqual(result["state_failures"]["corrupt"], 8)
        self.assertGreater(result["output_bit_mismatches"]["corrupt"], 0)


def screen():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contract)
    run = unittest.TextTestRunner(stream=sys.stderr, verbosity=1).run(suite)
    if not run.wasSuccessful() or run.skipped or run.testsRun != 9:
        raise RuntimeError("contract tests failed")
    tests = {}
    for c in (7, trial.CHANNELS):
        tests[c] = {"dispatch": dispatch(c), "cases": {}}
        for case in ("random", "small", "cancel", "edge"):
            data = trial.fixture(19287, c, 16, case)
            for activation in (None, "silu"):
                tests[c]["cases"][f"{case}_{activation}"] = sequence_check(*data, activation)
    exact = [
        name for name in trial.ARMS
        if all(
            not row["state_failures"][name] and not row["output_bit_mismatches"][name]
            for check in tests.values() for row in check["cases"].values()
        )
    ]
    return dict(unit_tests=run.testsRun, checks=tests, exact=exact)
