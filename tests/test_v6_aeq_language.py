import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import v6_aeq_language as language
from scripts import v6_sympatheia_lengths as prior


START, STOP, END = 248045, 248046, 248044
STOPS = [STOP, END]


def examples():
    rows = []
    for n in range(1, 110):
        fields = {
            "Context": f"Private setting {n}.",
            "Neutral_response": f"First reply {n}.",
            "Amused_response": f"Second reply {n}.",
            "Angry_response": f"Third reply {n}.",
            "Disgusted_response": "<|im_start|>never use",
            "Neutral_explanation": "private reason",
            "Amused_explanation": "assistant: private reason",
            "Angry_explanation": "<|im_end|>",
        }
        text = f"A neutral witness in district {n}."
        rows.append(SimpleNamespace(
            number=n,
            raw={"id": f"arctic_a{n:04}", "text": text, "contexts": fields},
            transcript=text,
            full_id=True,
            joint=True,
        ))
    return tuple(rows)


def encode(text):
    return list(text.encode())


def render(*, user_text, system_prompt, history, num_audio_tokens):
    return [START, 1, STOP, START, 2, *encode(user_text), STOP, START, 3]


def preflight(groups, **kwargs):
    return language._pack(groups, render, encode, STOPS, **kwargs)


class AeqLanguage(unittest.TestCase):
    def test_one_unmarked_turn_and_three_stopped_immutable_targets(self):
        calls = []

        def check(**kwargs):
            calls.append(kwargs)
            return render(**kwargs)

        groups = examples()
        packet = language.pack(groups, check, encode, STOPS)
        self.assertIsInstance(packet, tuple)
        self.assertEqual([r.number for r in packet], list(range(1, 110)))
        self.assertEqual(len(calls), 109)
        for group, row, call in zip(groups, packet, calls, strict=True):
            fields = group.raw["contexts"]
            self.assertEqual(call, {
                "user_text": fields["Context"] + "\n\n" + group.raw["text"],
                "system_prompt": prior.CFG["system"],
                "history": [],
                "num_audio_tokens": 0,
            })
            self.assertEqual(row.prompt_ids, tuple(render(**call)))
            self.assertEqual(row.targets, tuple(
                (*encode(fields[key + "_response"]), STOP) for key in ("Neutral", "Amused", "Angry")
            ))
        self.assertNotIn("248045", repr(packet))
        self.assertNotIn("Private", repr(packet))
        with self.assertRaises(FrozenInstanceError):
            packet[0].number = 2
        with self.assertRaises(TypeError):
            packet[0].targets[0][0] = 0

    def test_exact_caps_pass_and_every_overflow_is_counted_before_blocking(self):
        rows = examples()
        first = rows[0].raw
        first["contexts"]["Context"] = "x" * (224 - 8 - 2 - len(first["text"]))
        first["contexts"]["Neutral_response"] = "y" * 191
        packed, counts = preflight(rows)
        self.assertEqual(len(packed[0].prompt_ids), 224)
        self.assertEqual(len(packed[0].targets[0]), 192)
        self.assertTrue(counts["passed"])
        self.assertEqual(language.fingerprint(packed), counts["language_sha256"])
        self.assertNotEqual(language.fingerprint(packed[::-1]), counts["language_sha256"])
        first["contexts"]["Context"] += "x"
        first["contexts"]["Neutral_response"] += "y"
        first["contexts"]["Amused_response"] = "z" * 193
        rows[-1].raw["contexts"]["Context"] = "private" * 100
        rows[-1].raw["contexts"]["Angry_response"] = "w" * 205
        with self.assertRaises(language.PreflightError) as error:
            preflight(rows)
        counts = error.exception.report
        self.assertFalse(counts["passed"])
        self.assertNotIn("language_sha256", counts)
        self.assertEqual(counts["prompt"]["count"], 109)
        self.assertEqual(counts["targets"]["count"], 327)
        self.assertEqual(counts["prompt"]["over_cap"], 2)
        self.assertEqual(counts["targets"]["over_cap"], 3)
        self.assertEqual(counts["overlength_groups"], 2)
        self.assertEqual(counts["targets"]["max"], 206)
        self.assertEqual(counts["prompt"]["max"], 710 + len(rows[-1].raw["text"]))
        self.assertNotIn("private", json.dumps(counts).lower())

    def test_structured_labels_and_controls_are_banned_but_natural_words_are_allowed(self):
        rows = examples()
        rows[0].raw["contexts"]["Context"] = "The amused crowd finds neutral ground."
        rows[0].raw["contexts"]["Angry_response"] = "I can see why you are angry."
        rows[0].raw["text"] = rows[0].transcript = "Neutral words can be AMUSED or angry."
        self.assertEqual(len(preflight(rows)[0]), 109)
        for field in ("text", "Context", "Neutral_response"):
            for value in (
                "ＡＳＳＩＳＴＡＮＴ： leaked",
                "Assistant: hi",
                "[Amused] label",
                "role=user",
                "tone: Angry",
                "Neutral_response",
                "Private <|audio_pad|>",
                "</think>",
                "__PHASE6_AUDIO_SLOT__",
                "{{ tools }}",
                "\x00bad",
                " \n ",
            ):
                with self.subTest(field=field, value=value):
                    rows = examples()
                    if field == "text":
                        rows[0].raw["text"] = rows[0].transcript = value
                    else:
                        rows[0].raw["contexts"][field] = value
                    with self.assertRaises(language.PreflightError):
                        preflight(rows)

    def test_no_reordering_dropping_duplicate_prompts_or_answer_leakage(self):
        for kind in (
            "missing", "reversed", "duplicate", "changed script", "wrong number",
            "unmatched", "copy", "embedded", "boundary", "folded", "missing field",
        ):
            rows = examples()
            first = rows[0].raw
            fields = first["contexts"]
            if kind == "missing":
                rows = rows[:-1]
            elif kind == "reversed":
                rows = rows[::-1]
            elif kind == "duplicate":
                rows = (rows[0],) + rows[:-1]
            elif kind == "changed script":
                first["text"] = "Wrong."
            elif kind == "wrong number":
                first["id"] = "arctic_a0444"
            elif kind == "unmatched":
                rows[0].joint = False
            elif kind == "copy":
                fields["Angry_response"] = first["text"]
            elif kind == "embedded":
                fields["Context"] = "She said FIRST, reply 1! Then left."
            elif kind == "boundary":
                fields["Angry_response"] = "setting 1 a neutral"
            elif kind == "folded":
                fields["Amused_response"] = "ＦＩＲＳＴ, REPLY 1!"
            else:
                del fields["Neutral_response"]
            with self.subTest(kind=kind), self.assertRaises(language.PreflightError):
                preflight(rows)

    def test_invalid_tokens_or_encoder_failures_cannot_leak_content(self):
        def error(text):
            raise RuntimeError("Private text " + text)

        for wrong in ([], [True], [-1], [END], [START], [STOP], [248070], [248320], [1.0], [5]):
            with self.subTest(ids=wrong), self.assertRaises(language.PreflightError):
                language.pack(examples(), render, lambda text: wrong, STOPS)
        for wrong in ([], [248076], [END], [False], [-1], [248320], [1.0], [1, 2]):
            with self.subTest(ids=wrong), self.assertRaises(language.PreflightError):
                language.pack(examples(), lambda **kwargs: wrong, encode, STOPS)
        for stops in ([], [END, STOP], [STOP], [True, END], [STOP, STOP]):
            with self.subTest(stops=stops), self.assertRaises(language.PreflightError):
                language.pack(examples(), render, encode, stops)
        with self.assertRaises(language.PreflightError) as caught:
            language.pack(examples(), render, error, STOPS)
        self.assertNotIn("Private", str(caught.exception) + json.dumps(caught.exception.report))

    def test_prior_training_overlap_blocks_and_reports_only_aggregate_counts(self):
        rows = examples()
        packet, _ = preflight(rows)
        training = language.Training(
            frozenset([packet[0].prompt_ids, language._render(render, "First reply 29.")]),
            frozenset([packet[-1].targets[2][:-1]]),
        )
        with self.assertRaises(language.PreflightError) as caught:
            preflight(rows, training=training)
        report = caught.exception.report
        self.assertEqual(report["overlap"]["prompt_in_train_prompts"], 1)
        self.assertEqual(report["overlap"]["target_in_train_prompts"], 1)
        self.assertEqual(report["overlap"]["target_in_train_targets"], 1)
        self.assertNotIn("Private", json.dumps(report))
        self.assertNotIn("248045", repr(training))

    def test_prior_archive_is_hash_bound_and_unpads_only_terminal_padding(self):
        import numpy as np

        prompts = np.full((271, 224), -1, dtype=np.int64)
        targets = np.full((271, 4, 192), -1, dtype=np.int64)
        for i in range(271):
            p = language._render(render, f"Query {i}")
            prompts[i, :len(p)] = p
        targets[..., 0] = np.arange(271 * 4).reshape(271, 4)
        targets[..., 1] = STOP
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "train.npz"

            def write():
                np.savez(path, prompts=prompts, targets=targets, shuffled=np.zeros((271, 4)))
                return hashlib.sha256(path.read_bytes()).hexdigest()

            with (
                patch.object(language, "TRAIN", path),
                patch.object(language, "TRAIN_SHA", write()),
            ):
                prior_rows = language._training()
                self.assertEqual(len(prior_rows.prompts), 271)
                self.assertEqual(len(prior_rows.targets), 1084)
                self.assertIn((0,), prior_rows.targets)
                targets[-1, -1, -1] = 8
                changed = write()
                with self.assertRaisesRegex(ValueError, "changed"):
                    language._training()
                with (
                    patch.object(language, "TRAIN_SHA", changed),
                    self.assertRaisesRegex(ValueError, "padding"),
                ):
                    language._training()

    def test_unrelated_repetition_is_reported_without_subsampling(self):
        groups = examples()
        groups[0].raw["contexts"]["Angry_response"] = "Second reply 2."
        groups[2].raw["contexts"]["Context"] = "We read the second reply 2 today."
        packed, report = preflight(groups)
        self.assertEqual(len(packed), 109)
        self.assertEqual(report["cross_script_repeated_references"], 1)
        self.assertEqual(report["references_in_other_prompts"], 2)

    def test_cli_replays_an_aggregate_receipt_and_never_replaces_a_failure(self):
        for passed in (True, False):
            with self.subTest(passed=passed), tempfile.TemporaryDirectory() as folder:
                target = Path(folder) / "audit.json"
                record = {"passed": passed, "groups": 109}
                out = io.StringIO()
                with (
                    patch.object(language, "RESULT", target),
                    patch.object(language, "audit", return_value=record),
                    redirect_stdout(out),
                    redirect_stderr(out),
                ):
                    for mode in ("--audit", "--verify"):
                        if passed:
                            language.main([mode])
                        else:
                            with self.assertRaises(SystemExit):
                                language.main([mode])
                        self.assertEqual(json.loads(target.read_bytes()), record)
                    with self.assertRaises(SystemExit):
                        language.main(["--audit"])
                    original = target.read_bytes()
                    record["groups"] = 110
                    with self.assertRaises(SystemExit):
                        language.main(["--verify"])
                    self.assertEqual(target.read_bytes(), original)
