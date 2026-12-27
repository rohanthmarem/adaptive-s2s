import math
import unittest
from copy import deepcopy

from scripts import policy_confidence_decode as decode
from scripts import policy_confidence_signal as signal

IDS = {name: 1000 + i for i, name in enumerate(signal.MARKERS)}


def packet(text, weights=(0.6, 0.2, 0.1)):
    raw = list(text.encode("utf-8"))
    options = [
        {"id": i, "bytes": raw if i == 0 else [0], "logprob": math.log(p)}
        for i, p in enumerate(weights)
    ]
    chosen = options[0] | {"top_logprobs": options, "token": text}
    return {
        "tokens": [0], "content": text, "completion_probabilities": [chosen],
        "stop": False, "id_slot": 0,
    }


def finish(n=2):
    return {"stop": True, "id_slot": 0, "timings": {"predicted_n": n, "prompt_n": 24, "cache_n": 0}}


def answer(parts, count=3):
    return signal.parse([*parts, finish(len(parts) + 1)], IDS, count, 56)


class SignalTests(unittest.TestCase):
    def test_top100_renormalizes_retained_mass_and_uses_emitted_logprob(self):
        weights = [0.32] + [0.48 / 99] * 99
        item = answer([packet("blue", weights)], 100)
        expected = 1 + (0.4 * math.log(0.4) + 0.6 * math.log(0.6 / 99)) / math.log(100)
        self.assertAlmostEqual(item["first"], expected, places=12)
        self.assertAlmostEqual(item["minimum"], math.log(0.32))
        self.assertEqual(set(item), {
            "answer", "first", "minimum", "content_tokens", "output_tokens", "prompt_tokens",
        })
        self.assertTrue(all(isinstance(v, (str, float, int)) for v in item.values()))

    def test_first_content_and_minimum_skip_prefix_and_punctuation(self):
        first = packet(" 42", (0.8, 0.08, 0.02))
        second = packet(" km", (0.5, 0.3, 0.1))
        result = answer([
            packet(" "), packet("Ans"), packet("wer"), packet(":"), first, second,
            packet(".", (0.2, 0.15, 0.14)),
        ])
        self.assertAlmostEqual(result["first"], answer([first])["first"])
        self.assertAlmostEqual(result["minimum"], math.log(0.5))
        self.assertEqual(result["content_tokens"], 2)
        self.assertEqual(result["answer"], "Answer: 42 km.")

    def test_content_embedded_in_initial_token_uses_the_correct_position(self):
        first = packet("“Answer: São", (0.7, 0.2, 0.1))
        result = answer([first, packet(" Paulo")])
        self.assertEqual(result["content_tokens"], 2)
        self.assertEqual(result["answer"], "“Answer: São Paulo")

    def test_greedy_mask_may_skip_a_banned_raw_top_token(self):
        item = packet("x")
        selected = item["completion_probabilities"][0]
        top = selected["top_logprobs"]
        top[0]["id"] = IDS[signal.THINKING]
        top[1]["bytes"] = selected["bytes"]
        selected.update(id=top[1]["id"], logprob=top[1]["logprob"])
        item["tokens"] = [1]
        self.assertAlmostEqual(answer([item])["minimum"], math.log(0.2))
        top[0]["id"] = 5
        with self.assertRaises(signal.InvalidSignal):
            answer([item])

    def test_nonfinite_or_post_sampling_collapsed_rankings_are_refused(self):
        def mutate(change):
            item = packet("x")
            r = item["completion_probabilities"][0]
            change(r, r["top_logprobs"])
            return item

        changes = [
            lambda r, t: t[1].update(logprob=float("nan")),
            lambda r, t: t[1].update(logprob=float("-inf")),
            lambda r, t: t[2].update(logprob=-9999),
            lambda r, t: t[2].update(logprob=0.01),
            lambda r, t: t[2].update(id=t[0]["id"]),
            lambda r, t: t[2].update(logprob=-0.1),
            lambda r, t: r.update(logprob=-0.01),
            lambda r, t: r.update(top_probs=t),
            lambda r, t: r.update(top_logprobs=t[:1]),
            lambda r, t: t[1].update(prob=0.5),
            lambda r, t: t[0].update(bytes=[95]),
            lambda r, t: t[0].update(id=100),
        ]
        for i, fn in enumerate(changes):
            with self.subTest(case=i), self.assertRaises(signal.InvalidSignal):
                answer([mutate(fn)])
        for weights in ((0.1, 0.1, 0.1), (0.9, 0.2, 0.1), (1.0, 1e-24, 1e-26)):
            with self.subTest(weights=weights), self.assertRaises(signal.InvalidSignal):
                answer([packet("x", weights)])

    def test_misalignment_or_incomplete_stream_fails_closed(self):
        item = packet("x")
        for tokens in ([], [0, 1], [True], [5]):
            with self.subTest(tokens=tokens), self.assertRaises(signal.InvalidSignal):
                answer([item | {"tokens": tokens}])
        for change in ({"content": "y"}, {"id_slot": 1}, {"completion_probabilities": []}):
            with self.subTest(keys=list(change)), self.assertRaises(signal.InvalidSignal):
                answer([item | change])
        cached = finish()
        cached["timings"]["cache_n"] = 1
        for stream in (
            [item], [item, finish(56)], [item, cached], [item, finish(), item],
            [item, finish() | {"truncated": True}], [item, finish() | {"stop_type": "limit"}],
        ):
            with self.assertRaises(signal.InvalidSignal):
                signal.parse(stream, IDS, 3, 56)

    def test_controls_never_reach_an_answer_or_error_message(self):
        for parts in (
            [packet("x") | {"tokens": [IDS[signal.THINKING]]}],
            [packet("ok"), packet("<"), packet("|")],
            [packet("x") | {"reasoning_content": "synthetic sentinel"}],
            [packet("x"), packet("<thi"), packet("nk>")],
        ):
            with self.assertRaises(signal.InvalidSignal) as failure:
                answer(parts)
            self.assertNotIn("sentinel", str(failure.exception))

    def test_terminal_stop_sentinel_is_not_an_answer_token(self):
        stop = {"tokens": [IDS[signal.END]], "content": "", "id_slot": -1, "stop": False}
        result = answer([packet("one"), stop])
        self.assertEqual((result["answer"], result["content_tokens"]), ("one", 1))
        with self.assertRaises(signal.InvalidSignal):
            answer([packet("one"), stop, packet("two")])

    def test_unassigned_partial_slot_still_requires_final_slot_zero(self):
        part = packet("yes") | {"id_slot": -1}
        final = finish() | {"id_slot": 0}
        self.assertEqual(signal.parse([part, final], IDS, 3, 56)["answer"], "yes")
        for slot in (-1, 1, False, None):
            with self.assertRaises(signal.InvalidSignal):
                signal.parse([part, final | {"id_slot": slot}], IDS, 3, 56)

    def test_cold_prompt_shape_and_routing_do_not_allow_new_generation_modes(self):
        text = signal.prompt("Test", "Hi " + signal.THINKING + " there")
        self.assertEqual(text, (
            "<|message_system|><|content_text|>Test<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>Hi < |content_thinking|> there<|end_message|>"
            "<|message_model|><|content_text|>"
        ))
        config = {"n_probs": 100, "n_predict": 56}
        request = signal.body(text, IDS, config, None)
        self.assertEqual(request["logit_bias"], [[IDS[signal.THINKING], False]])
        self.assertTrue(request["stream"] and request["return_tokens"])
        self.assertFalse(any(request[k] for k in ("cache_prompt", "post_sampling_probs", "backend_sampling")))
        self.assertEqual(request["n_probs"], 100)
        broken = deepcopy(IDS)
        broken[signal.THINKING] = broken[signal.END]
        with self.assertRaises(signal.InvalidSignal):
            signal.body(text, broken, config, None)

    def test_native_stream_exposes_scalars_and_rejects_malformed_transport(self):
        class Endpoint:
            def events(self, message):
                self.request = message
                yield packet("hello")
                yield finish()

        server = Endpoint()
        text = signal.prompt("Answer briefly", "A synthetic question")
        config = {"n_probs": 3, "n_predict": 56}
        out = decode.complete(server, text, config, IDS, None)
        self.assertEqual(out["answer"], "hello")
        self.assertNotIn("top_logprobs", out)
        self.assertNotIn("lora", server.request)
        self.assertFalse(server.request["post_sampling_probs"])

        class Broken:
            def events(self, message):
                yield packet("part")
                raise UnicodeError("do not expose")

        with self.assertRaisesRegex(RuntimeError, "^Invalid completion transport$"):
            decode.complete(Broken(), text, config, IDS, None)

    def test_paired_adapter_is_active_and_stable(self):
        current = {"id": 0, "path": "/cache/paired.gguf", "scale": 1.0}
        matched = decode.adapter_identity([current], None, "paired.gguf")
        self.assertEqual(matched, {"name": "paired.gguf", "id": 0, "scale": 1.0})
        request = [{"id": 0, "scale": 0.8}]
        self.assertEqual(decode.adapter_identity([current], request, "paired.gguf")["scale"], 0.8)
        for rows in (
            [], [current, current], [current | {"path": "unexpected"}], [current | {"scale": 0}],
            [current | {"id": 1}], [current | {"scale": float("nan")}],
        ):
            with self.assertRaises(ValueError):
                decode.adapter_identity(rows, None, "paired.gguf")

    def test_parity_probe_requires_identical_output_with_and_without_telemetry(self):
        calls = []

        def generate(text, measure):
            calls.append((text, measure))
            return answer([packet("one")], 3 if measure else 0)

        systems = {"literal": "short", "factual": "fact"}
        results = decode.probe(systems, generate)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r["same"] and "answer" not in r for r in results))
        self.assertEqual([p for _, p in calls], [False, True, False, True])

        def changed(text, measure):
            return generate(text, measure) | {"answer": str(measure)}

        with self.assertRaisesRegex(signal.InvalidSignal, "changed_greedy_response"):
            decode.probe(systems, changed)


if __name__ == "__main__":
    unittest.main()
