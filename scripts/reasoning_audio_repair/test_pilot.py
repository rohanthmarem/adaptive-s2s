import json
import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch

from . import generation, measure_asr, pilot_generation, pilot_inputs, recognition, stages
from .common import PLAN, Rejected, encoded, ordered, pin, sha, subset
from .test_timing import conversations, synthetic_run


class Vocabulary:
    all_special_ids = [0, 1, 2]
    pad_token_id = 0

    def convert_tokens_to_ids(self, marker):
        return generation.DECODER["stops"].index(marker) + 1

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("extra_specials")
        return [3 + i for i in text.encode()]

    def apply_chat_template(self, prompt, *, tokenize, add_generation_prompt, enable_thinking, return_dict=False):
        if not add_generation_prompt or enable_thinking or return_dict:
            raise AssertionError("template")
        rendered = "".join("<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n" for m in prompt)
        rendered += "<|im_start|>assistant\n"
        return self.encode(rendered, add_special_tokens=False) if tokenize else rendered


def answer(prompt):
    ids = generation.safe_ids(Vocabulary(), prompt)
    result = {"prompt_ids": pin(ids), "prompt_tokens": len(ids), "text": "private", "tokens": [8, 1],
              "reason": "stop", "first_s": 1e-9, "elapsed_s": 2e-9}
    if len(ids) > generation.DECODER["max_prompt_tokens"]:
        result.update(text="", tokens=[], reason="overflow", first_s=None, elapsed_s=0.0)
    return result


@contextmanager
def material(tasks=None):
    with synthetic_run(tasks) as (rows, summary, _):
        pilot = measure_asr.measure(summary)
        with (patch.object(generation, "WORK", recognition.WORK),
              patch.object(generation, "PREPARED", recognition.PREPARED),
              patch.object(generation, "tokenizer", side_effect=Vocabulary),
              patch.object(pilot_inputs, "version", return_value="test"),
              patch.dict("os.environ")):
            yield rows, (summary["pin"], pilot["pin"], pin("opaque"))


@contextmanager
def bound(tasks=None):
    with material(tasks) as (_, args):
        report = pilot_inputs.run(*args)
        yield pilot_generation.bound_prompts(*args, report["pin"]), report


def sparse_in_pilot():
    tasks = conversations()
    missing = next(row for row in tasks.values() if "absent_prior" in row)
    first = tasks[subset(tasks, "pilot")[0]]
    if first is not missing:
        missing.pop("absent_prior")
        missing["prior"][-1] = "hidden reply"
        first["absent_prior"] = len(first["prior"])
        first["prior"][-1] = None
    return tasks


class PromptTest(unittest.TestCase):
    def test_only_selected_text_decoded(self):
        with material() as (rows, args):
            keys = subset(rows, "pilot")
            allowed = {encoded(v["audio"]) for v in rows.values()}
            allowed.update(encoded(rows[k]) for k in keys)
            calls = []
            parse = json.loads

            def limited(data):
                self.assertIn(data, allowed)
                calls.append(data)
                return parse(data)

            with patch.object(json, "loads", limited):
                tasks, selected = pilot_inputs.selected_tasks(args[0])
            self.assertCountEqual(calls, list(allowed))
            self.assertEqual(selected, keys)
            for key, value in tasks.items():
                self.assertEqual(value, rows[key] if key in keys else {"audio": rows[key]["audio"]})

    def test_four_arms_identical_final_words_and_order(self):
        with material() as (rows, args):
            _, _, prompts = pilot_inputs.requests(*args[:2])
            expected = [(k, arm) for k in subset(rows, "pilot") for arm in ordered(PLAN["arms"], "arms_" + k)]
            self.assertEqual([(k, arm) for k, arm, _ in prompts], expected)
            for key, arm, prompt in prompts:
                users = rows[key]["reference"] if arm.startswith("reference") else ["syn thetic"] * len(rows[key]["audio"])
                if arm.endswith("current"):
                    users = users[-1:]
                    self.assertEqual(len(prompt), 2)
                self.assertEqual([m["content"] for m in prompt if m["role"] == "user"], users)

    def test_sparse_preserved_and_empty_asr_kept(self):
        with material(sparse_in_pilot()) as (_, args):
            tasks, entries, _ = pilot_inputs.requests(*args[:2])
            sparse = next(v for v in tasks.values() if "absent_prior" in v)
            entries[sparse["audio"][-1]["sha256"]]["text"] = ""
            data = generation.arms(sparse, entries)
            for view in ("asr", "reference"):
                prompts = data[view + "_history"]
                self.assertEqual([m["role"] for m in prompts[-2:]], ["user", "user"])
                self.assertEqual(prompts[-1], data[view + "_current"][-1])
            self.assertEqual(data["asr_current"][-1]["content"], "")

    def test_private_commitments_and_no_model(self):
        with material() as (rows, args), patch.object(generation, "load_decoder") as model:
            report = pilot_inputs.run(*args)
            model.assert_not_called()
            self.assertEqual((report["tasks"], report["requests"]), (6, 24))
            self.assertFalse(any(k in str(report) for k in ("syn thetic", "hidden", *rows)))
            payload = pilot_inputs.prompt_path().read_bytes()
            self.assertNotIn(b"syn thetic", payload)
            self.assertNotIn(b"hidden", payload)
            with self.assertRaisesRegex(Rejected, "existing_prompt_receipt"):
                pilot_inputs.run(*args)

    def test_projection_and_pilot_seals(self):
        with material() as (_, args):
            with self.assertRaisesRegex(Rejected, "preparation_footer"):
                pilot_inputs.selected_tasks(pin("wrong"))
            with self.assertRaisesRegex(Rejected, "broken_seal"):
                pilot_inputs.requests(args[0], pin("other"))
            recognition.PREPARED.write_bytes(recognition.PREPARED.read_bytes().replace(b"hidden", b"******"))
            with self.assertRaisesRegex(Rejected, "preparation_bytes"):
                pilot_inputs.selected_tasks(args[0])

    def test_template_controls_and_drift(self):
        prompt = [{"role": "user", "content": "<think>"}]
        with self.assertRaisesRegex(Rejected, "embedded_control"):
            pilot_inputs.prompt_record(Vocabulary(), prompt)
        prompt[0]["content"] = "literal"
        vocab = Vocabulary()
        original = vocab.apply_chat_template
        with patch.object(vocab, "apply_chat_template", side_effect=lambda *a, **k:
                          [9] if k["tokenize"] else original(*a, **k)):
            with self.assertRaisesRegex(Rejected, "template_drift"):
                pilot_inputs.prompt_record(vocab, prompt)

    def test_input_digest_or_tokenizer_changed(self):
        with material() as (_, args):
            stamp = pilot_inputs.run(*args)["pin"]
            with self.assertRaisesRegex(Rejected, "prompt_sources"):
                pilot_generation.bound_prompts(*args[:2], pin("wrong"), stamp)
            with patch.object(Vocabulary, "pad_token_id", 2), self.assertRaisesRegex(Rejected, "tokenizer_identity"):
                pilot_generation.bound_prompts(*args, stamp)
            with patch.object(Vocabulary, "encode", return_value=[19]), self.assertRaisesRegex(Rejected, "prompt_changed"):
                pilot_generation.bound_prompts(*args, stamp)

    def test_redirected_metadata(self):
        with material() as (_, args):
            report = pilot_inputs.run(*args)
            path = pilot_inputs.prompt_path()
            copy = path.with_suffix(".copy")
            path.rename(copy)
            path.symlink_to(copy)
            with self.assertRaisesRegex(Rejected, "cache_redirect"):
                pilot_generation.bound_prompts(*args, report["pin"])


class PilotTest(unittest.TestCase):
    def test_round_trip_frozen_pilot_without_exposing_answers(self):
        with bound() as (inputs, report):
            mock = Mock(side_effect=answer)
            result = pilot_generation.capture(inputs, {}, mock)
            self.assertEqual(mock.call_count, 24)
            self.assertEqual(result["cost"]["timed"], report["eligible"])
            self.assertEqual(result["tokens"], 48)
            self.assertEqual(result["request_ms"]["count"], 24)
            self.assertFalse(any(k in str(result) for k in ("private", "hidden", *inputs[0], *PLAN["arms"])))
            record, tasks = generation.frozen(result["pin"], pin("index"), True)
            self.assertEqual(set(record["tasks"]), set(subset(tasks, "pilot")))
            self.assertEqual(len(list((recognition.WORK / "pilot_tickets").iterdir())), 48)
            for key, arm, prompt in inputs[2]:
                path = recognition.WORK / "answers" / pin({}) / key / (arm + ".json")
                cached = generation.decode_cached(path, pin({}), prompt, mock)
                self.assertEqual(cached, record["tasks"][key][arm])
            self.assertEqual(mock.call_count, 24)

    def test_overflow_retained_whole_and_untimed(self):
        tasks = conversations()
        tasks[subset(tasks, "pilot")[0]]["reference"][-1] = "x" * 8200
        with bound(tasks) as (inputs, report):
            result = pilot_generation.capture(inputs, {}, answer)
            self.assertEqual(report["overflow"], 2)
            self.assertEqual(result["cost"]["timed"], 22)
            self.assertEqual(result["request_ms"]["count"], 22)
            self.assertGreater(result["cost"]["prompt_tokens"]["max"], 8200)

    def test_interruption_does_not_allow_replay(self):
        with bound() as (inputs, _):
            mock = Mock(side_effect=RuntimeError)
            with self.assertRaises(RuntimeError):
                pilot_generation.capture(inputs, {}, mock)
            self.assertFalse(generation.response_path(True).exists())
            with self.assertRaisesRegex(Rejected, "existing_generation"):
                pilot_generation.capture(inputs, {}, mock)
            mock.assert_called_once()

    def test_wrong_input_and_bad_stops(self):
        source = answer([{"role": "user", "content": "test"}])
        row = {"ids": source["prompt_ids"], "length": source["prompt_tokens"]}
        for changes in ({"prompt_ids": pin("other")}, {"tokens": [1, 4]}, {"tokens": [4]},
                        {"reason": "limit"}, {"first_s": 1}, {"elapsed_s": float("nan")},
                        {"reason": "overflow"}, {"tokens": [4] * 257}):
            with self.assertRaises(Rejected):
                pilot_generation.validate_output({**source, **changes}, row, [1, 2])
        pilot_generation.validate_output({**source, "reason": "limit", "tokens": [5] * 256}, row, [1, 2])

    def test_changed_order_rejected(self):
        with bound() as (inputs, _):
            inputs[2].reverse()
            mock = Mock()
            with self.assertRaisesRegex(Rejected, "schedule_drift"):
                pilot_generation.capture(inputs, {}, mock)
            mock.assert_not_called()

    def test_bad_private_answer_never_promoted(self):
        with bound() as (inputs, _):
            def faulty(prompt):
                return {**answer(prompt), "prompt_tokens": 0}

            with self.assertRaisesRegex(Rejected, "input_drift"):
                pilot_generation.capture(inputs, {}, faulty)
            self.assertFalse(generation.response_path(True).exists())


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        self.expected = [{"pid": 80, "parent": 70, "group": 80, "bytes": 3, "sha256": sha(b"one"),
                          "max_rss_kib": 102399},
                         {"pid": 81, "parent": 80, "group": 80, "bytes": 3, "sha256": sha(b"two"),
                          "max_rss_kib": 399360}]
        self.lines = ["80 70 80 Ss 0.0 102399 one", "81 80 80 S 0.0 399360 two"]

    def test_idle_or_absent(self):
        self.assertEqual(stages.bounded_controllers(self.lines, self.expected), {"80": 102399, "81": 399360})
        self.assertEqual(stages.bounded_controllers(["90 50 90 S 0.0 271 boot"], self.expected), {})
        with self.assertRaisesRegex(Rejected, "partial_controller"):
            stages.bounded_controllers(self.lines[1:], self.expected)

    def test_rss_cpu_and_identity_boundaries(self):
        for before, after in (("102399", "102400"), ("399360", "399361"), ("one", "red"),
                              ("0.0", "0.1"), ("Ss", "R"), ("80 70", "80 97")):
            with self.assertRaises(Rejected):
                stages.bounded_controllers([row.replace(before, after) for row in self.lines], self.expected)
        for extra in ("90 80 80 S 0.0 4 other", "90 70 90 S 0.0 4 colab-pool run"):
            with self.assertRaisesRegex(Rejected, "unknown_controller"):
                stages.bounded_controllers([*self.lines, extra], self.expected)

    def test_no_swap_growth(self):
        sample = {"growth_mib": 0, "new_swapouts": 0}
        stages.check_swap("check-paired", 48, 40, sample)
        for field in sample:
            with self.assertRaisesRegex(Rejected, "swap_increased"):
                stages.check_swap("check-paired", 48, 40, {**sample, field: 1})


if __name__ == "__main__":
    unittest.main()
