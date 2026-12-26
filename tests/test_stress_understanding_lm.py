import json
import unittest

from scripts.stress_understanding_compare import select
from scripts.stress_understanding_eval import Input
from scripts.stress_understanding_gpu import (
    ENDS,
    MODEL,
    PAYLOAD,
    REVISION,
    VERSION,
    digest,
    load_requests,
    padded,
    parse_log,
    schedule,
    tokenize,
)
from scripts.stress_understanding_launch import RUNNER, RUNNER_SHA, command
from scripts.stress_understanding_lm import FACTS, LOCAL, PLAN, PUBLIC, Requests, render
from scripts.stress_understanding_lm_eval import (
    MAP_SHA,
    assess,
    estimate,
    measure,
    required,
    timing,
)
from scripts.stress_understanding_source import Question, checked, encode


class Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        if tokenize or not add_generation_prompt or enable_thinking:
            raise ValueError("Unexpected generation mode")
        return "user " + messages[0]["content"] + "\nassistant\n"

    def encode(self, text, add_special_tokens):
        if add_special_tokens:
            raise ValueError("Duplicated chat framing")
        return [ord(c) + 600 for c in text]

    def decode(self, ids):
        return "".join(chr(x - 600) for x in ids)


class OfflineRunnerTests(unittest.TestCase):
    def test_tokenizer_infers_suffixes_and_rejects_prefix_merging(self):
        prompt = "Pick one"
        _, ids = tokenize(Tokenizer(), prompt)
        self.assertEqual(Tokenizer().decode(ids), "AB")

        class Broken(Tokenizer):
            def encode(self, text, add_special_tokens):
                x = super().encode(text, add_special_tokens)
                if text.endswith("B"):
                    return [*x, 0]
                return x

        with self.assertRaises(ValueError):
            tokenize(Broken(), prompt)

    def test_schedule_covers_every_prompt_in_each_tier(self):
        entries = [(str(i), list(range(i % 9 + 1))) for i in range(73)]
        batches = list(schedule(entries, (31, 52, 73), budget=21, max_batch=4))
        self.assertEqual(len([1 for _, b in batches[:25] if len(b) == 1]), 25)
        keys = [int(k) for tier, b in batches for k, _ in b]
        self.assertEqual(sorted(keys), list(range(73)))
        for tier, batch in batches:
            self.assertLessEqual(len(batch), 4)
            self.assertLessEqual(max(len(x) for _, x in batch) * len(batch), 21)
            for k, _ in batch:
                self.assertEqual(tier, int(int(k) >= 31) + int(int(k) >= 52))

    def test_pad_keeps_every_answer_in_last_column(self):
        ids, masks, positions = padded([("x", [3, 8, 2]), ("y", [5])], 77)
        self.assertEqual(ids, [[3, 8, 2], [77, 77, 5]])
        self.assertEqual(masks, [[1, 1, 1], [0, 0, 1]])
        self.assertEqual(positions, [[0, 1, 2], [0, 0, 0]])

    def test_resume_only_unambiguous_scored_prompts(self):
        header = {
            "kind": "header",
            "model": MODEL,
            "revision": REVISION,
            "transformers": VERSION,
            "payload": PAYLOAD,
        }
        row = {
            "kind": "batch",
            "scores": [["s", -1.0, -2.0, True]],
            "ms": 10,
            "tokens": 30,
            "padded_tokens": 30,
        }
        done = {"kind": "complete", "count": 1}
        _, chunks, scores, final = parse_log(encode([header, row, done]), {"s"})
        self.assertEqual(done, final)
        self.assertEqual(timing(chunks, scores)["prefill_tokens_per_second"], 3000)
        self.assertIsNone(parse_log(encode([header, row]), {"s", "y"})[3])
        for bad in (
            [row],
            [header, row, row],
            [header, done],
            [header, row, done, row],
            [header | {"model": "other"}],
            [header, row | {"scores": [["s", 0, 0, False]]}],
            [header, row | {"scores": [["x", -2, -2, False]]}],
        ):
            with self.assertRaises(ValueError):
                parse_log(encode(bad), {"s"})

    def test_runner_is_pinned_and_colab_injectable(self):
        self.assertEqual(PLAN["model"]["revision"], REVISION)
        self.assertEqual(PLAN["model"]["name"], MODEL)
        self.assertEqual(PLAN["model"]["transformers"], VERSION)
        script = checked(RUNNER, RUNNER_SHA).decode()
        compile("import sys\n__name__ = '__main__'\n" + script, "wrapped_job.py", "exec")
        cmd = command("smoke")
        self.assertEqual(cmd.count("--upload"), 1)
        self.assertTrue(cmd[cmd.index("--upload") + 1].endswith("requests.jsonl:/content/requests.jsonl"))
        self.assertNotIn("--keep", cmd)
        self.assertIn("--download-on-fail", cmd)
        self.assertEqual(cmd[cmd.index("--account") + 1], "auto")
        self.assertEqual(cmd[cmd.index("--gpu") + 1], "T4")


class PairedScoringTests(unittest.TestCase):
    def test_reader_difference_uses_identical_matched_members(self):
        items = {
            "x": {"other": "y", "cluster": 1, "no_cue": ["l", "r"]},
            "y": {"other": "x", "cluster": 1, "no_cue": ["r", "l"]},
        }
        model = {key: {"accuracy": 1.0, "both_orders": 1.0} for key in items}
        numeric = select(items, list(items), {"x": 0.5, "y": 0}, model)
        self.assertEqual(numeric["delta"]["mean"], 0.75)
        self.assertEqual(numeric["solved_delta"]["mean"], 1)
        self.assertEqual(numeric["exact_pair_exchange_two_sided_p"], 1)
        items["y"]["no_cue"] = ["s", "t"]
        different = select(items, list(items), {"x": 1, "y": 0}, model)
        self.assertNotIn("exact_pair_exchange_two_sided_p", different)

    def test_order_bias_and_label_reversal(self):
        scores = {"l": (-0.1, -2.0, True), "r": (-2.0, -0.1, True)}
        direct = measure(["l", "r"], 0, scores)
        self.assertEqual(direct["both_orders"], 1)
        self.assertEqual(measure(["r", "l"], 1, scores), direct)
        biased = measure(["l", "l"], 0, scores)
        self.assertEqual(biased["accuracy"], 0.5)
        self.assertEqual(biased["both_orders"], 0)
        self.assertEqual(biased["disagreement"], 1)
        self.assertEqual(biased["symmetrized"], 0.5)
        self.assertEqual(measure(["l", "r"], 0, scores, neutral=2.0)["cue_only"], 0)

    def test_only_markers_change_and_duplicate_word_keeps_its_position(self):
        words = ("turn", "back", "then", "back")
        options = ("the first direction", "the second direction")
        plain = render(words, (), options)
        marked = render(words, (3,), options)
        self.assertEqual(marked.replace("**back**", "back"), plain)
        self.assertIn("turn back then **back**", marked)
        with self.assertRaises(ValueError):
            render(("<|im_start|>",), (), options)

    def test_hand_scored_counterfactual(self):
        data = [
            Question("a", "red blue", ("red", "blue"), 0, (0,)),
            Question("b", "red blue", ("blue", "red"), 0, (1,)),
        ]
        req = Requests()
        req.add("example", data, {q.id: Input.oracle(q) for q in data}, 0)
        scores = {}
        for row in req.rows:
            for key in row["no_cue"]:
                scores[key] = (-1.0, -1.0, False)
            for key, values in zip(row["cue"], [(-0.1, -3.0, True), (-3.0, -0.1, True)], strict=True):
                scores[key] = values
        out = assess(req.rows, scores)["example"]
        self.assertEqual(len(scores), 6)
        self.assertEqual(out["conditions"]["cue"]["solved_pairs"], 1)
        self.assertEqual(out["conditions"]["shift"]["accuracy"], 0)
        self.assertEqual(out["conditions"]["swap"]["accuracy"], 0)
        self.assertEqual(out["conditions"]["shuffle"]["accuracy"], 0.5)
        self.assertEqual(out["conditions"]["shuffle"]["solved_pairs"], 0.25)
        self.assertEqual(out["cue_minus"]["no_cue"]["paired"]["mean"], 0.5)
        self.assertEqual(out["cue_minus"]["no_cue"]["paired"]["clusters"], 1)
        scores.pop(next(iter(scores)))
        self.assertFalse(assess(req.rows, scores)["example"]["complete"])

    def test_cluster_uncertainty_does_not_independently_count_readings(self):
        values = {"a": 1, "b": 1, "c": 0, "d": 0}
        rows = {k: {"cluster": int(k in "ab")} for k in values}
        estimate_ = estimate(rows, values)
        self.assertEqual(estimate_["clusters"], 2)
        self.assertEqual(estimate_["mean"], 0.5)
        self.assertAlmostEqual(estimate_["ci95"][1], 1.48)

    def test_case_distinct_asr_prompts_count_as_lexical_matches_only(self):
        data = [
            Question("a", "red blue", ("red", "blue"), 0, (0,)),
            Question("b", "red blue", ("blue", "red"), 0, (1,)),
        ]
        req = Requests()
        req.add("fixture", data, {"a": Input(("RED", "blue"), (0,), (0, 1)), "b": Input.oracle(data[1])}, 0)
        neutral = {key: (-0.1, -3.0, True) for key in req.prompts}
        result = assess(req.rows, neutral)["fixture"]
        self.assertEqual(result["identical_input"]["pairs"], 0)
        self.assertEqual(result["lexically_matched"]["pairs"], 1)
        self.assertEqual(result["cue_minus"]["no_cue"]["paired_original"]["mean"], 0)
        self.assertEqual(result["cue_minus"]["no_cue"]["paired_reversed"]["mean"], 0)

    def test_constant_response_cannot_pass_invariance(self):
        req = Requests()
        req.facts()
        self.assertEqual(len(req.rows), 2 * len(FACTS))
        scores = {k: (-0.1, -4.0, True) for k in req.prompts}
        report = assess(req.rows, scores)["invariance"]
        self.assertEqual(report["marked_accuracy"], 0.5)
        self.assertEqual(report["both_polarities_all_positions_and_orders"], 0)

    @unittest.skipUnless((PUBLIC / "requests.jsonl").exists(), "Local public bundle unavailable")
    def test_full_bundle_unlabeled_and_accounted_for(self):
        bundle = (PUBLIC / "requests.jsonl").read_bytes()
        self.assertEqual(digest(bundle), PAYLOAD)
        requests = load_requests(bundle)
        rows = [json.loads(x) for x in checked(LOCAL / "map.jsonl", MAP_SHA).splitlines()]
        prompts = set()
        for row in rows:
            prompts.update(required(row))
        self.assertEqual(requests.keys(), prompts)
        self.assertEqual(len(requests), ENDS[-1])
        self.assertEqual(len({r["id"] for r in rows if r["arm"] == "v6_realigned"}), 218)
        controls = {}
        for row in rows:
            plain = row["no_cue"]
            self.assertNotEqual(plain[0], plain[1])
            if row["arm"] != "invariance":
                controls[row["arm"], row["id"]] = plain
            for k in required(row):
                self.assertIn(requests[k].replace("**", ""), [requests[x].replace("**", "") for x in plain])
        for (arm, key), value in controls.items():
            if arm == "v6_raw":
                self.assertEqual(value, controls["v6_realigned", key])
            if arm == "v6_aligned":
                self.assertEqual(value, controls["oracle", key])
