import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from scripts import policy_confidence_capture as capture
from scripts import policy_confidence_ledger as ledger
from scripts import policy_confidence_panel as panel
from scripts import policy_confidence_score as score
from scripts import policy_confidence_signal as signal


def clips():
    return [
        {
            "key": f"k{i}",
            "question": f"q{i}",
            "wav": f"wav{i}",
            "split": "dev" if i < 2 else "test",
            "primary": True,
        }
        for i in range(4)
    ]


def captured():
    return [
        capture.row(clip, "Blue or red?", "Blue or red.", "ok")
        for clip in clips()
    ]


def answer(_):
    return dict(
        answer="blue", first=0.8, minimum=-0.5, content_tokens=1, prompt_tokens=16, output_tokens=2
    )


SYSTEMS = {"literal": "Answer naturally", "factual": "Only the fact"}


class CaptureTests(unittest.TestCase):
    def test_literal_anchor_carries_the_frozen_separate_system_and_only_asr_text(self):
        instructions = ledger.systems()
        manifest = panel.read(Path(panel.read(panel.DESIGN)["inputs"]["anchor_source"]))
        settings = manifest["profiles"]["literal_stream"]
        self.assertEqual(settings["reply_policy"], "separate")
        self.assertEqual(instructions["literal"], settings["system"])
        self.assertNotEqual(instructions["literal"], instructions["factual"])
        self.assertIn("I don't know", instructions["factual"])
        message = signal.prompt(instructions["literal"], "What color?")
        self.assertTrue(message.endswith(
            signal.USER + signal.TEXT + "What color?" + signal.END + signal.MODEL + signal.TEXT
        ))

    def test_disagreement_has_no_oracle_and_no_false_match_for_missing_asr(self):
        self.assertIsNone(capture.disagreement("", "speech"))
        self.assertIsNone(capture.disagreement("speech", ""))
        self.assertEqual(capture.disagreement("Blue car.", "blue car!"), 0)
        self.assertEqual(capture.disagreement("Bright blue car", "blue truck"), 2 / 3)
        self.assertEqual(capture.disagreement("blue", "red"), 1)

    def test_entire_recording_and_partial_frame_reach_the_adapter_once(self):
        class Fake:
            def __init__(self):
                self.text = "decoded"
                self.frames = []
                self.closed = False

            def begin(self, start):
                self.origin = start
                return self

            def push(self, start, piece):
                self.frames.append((start, piece))
                return True

            def stop(self, end, samples):
                self.stopped = end, samples
                return self

            def metrics(self):
                return {"status": "ok"}

            def cancel(self):
                self.closed = True

        model = Fake()
        self.assertEqual(capture.recognized(model, b"abcdefg", 3), ("decoded", "ok"))
        self.assertEqual(model.frames, [(0, b"abc"), (3, b"def"), (6, b"g")])
        self.assertEqual(model.stopped, (7, b"abcdefg"))
        self.assertTrue(model.closed)

    def test_schedule_cannot_condition_on_metadata_or_reference(self):
        base = ledger.schedule("test", clips(), captured(), SYSTEMS)
        self.assertEqual([r.arm for r in base], ["literal", "factual", "factual", "literal"])
        self.assertTrue(all(r.key in ("k2", "k3") for r in base))
        privileged = [
            r | {"reference": "secret", "prompt": "gold", "group": "fake", "reader": 456}
            for r in clips()
        ]
        self.assertEqual(ledger.schedule("test", privileged, captured(), SYSTEMS), base)
        self.assertTrue(all("Blue or red?" in r.body and "secret" not in r.body for r in base))
        tainted = captured()
        tainted[0]["reference"] = "injected"
        with self.assertRaises(ValueError):
            ledger.schedule("test", clips(), tainted, SYSTEMS)
        with self.assertRaises(ValueError):
            ledger.schedule("test", clips(), list(reversed(captured())), SYSTEMS)

    def test_held_rows_do_not_become_part_of_the_calibration_schedule(self):
        rows = captured()
        rows[2]["transcript"] = "independently held"
        self.assertEqual(
            ledger.schedule("dev", clips(), captured(), SYSTEMS),
            ledger.schedule("dev", clips(), rows, SYSTEMS),
        )

    def test_no_retries_no_raw_failure_text_and_explicit_denominators(self):
        rows = captured()
        rows[2] = capture.row(clips()[2], "", "blue", "missing")
        requests = ledger.schedule("test", clips(), rows, SYSTEMS)
        calls = []

        def failed(text):
            calls.append(text)
            if len(calls) == 1:
                raise signal.InvalidSignal("do not retain")
            raise OSError("opaque failure")

        records = list(ledger.execute(requests, failed))
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            [r["status"] for r in records],
            ["asr_failure", "asr_failure", "invalid_signal", "decoder_failure"],
        )
        self.assertEqual(len(ledger.validate_outputs(requests, records)), 4)
        self.assertNotIn("do not retain", json.dumps(records))
        self.assertNotIn("opaque failure", json.dumps(records))

    def test_failed_or_partial_alignment_cannot_introduce_a_scored_alternative(self):
        jobs = ledger.schedule("dev", clips(), captured(), SYSTEMS)
        outputs = list(ledger.execute(jobs, answer))
        with self.assertRaises(ValueError):
            ledger.validate_outputs(jobs, outputs[:-1])
        with self.assertRaises(ValueError):
            ledger.validate_outputs(jobs, list(reversed(outputs)))
        with self.assertRaises(ValueError):
            list(ledger.execute(jobs, lambda text: answer(text) | {"top_logprobs": []}))


class StateTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.root = root
        for module, name, value in (
            (panel, "LOCAL", root),
            (panel, "PANEL", root / "cohort.json"),
            (ledger, "RECEIPTS", {s: root / f"{s}.json" for s in ("capture", "dev", "test")}),
            (ledger, "SERVER", root / "server.json"),
            (ledger, "CALIBRATION", root / "thresholds.json"),
            (ledger, "DECISIONS", root / "decisions.json"),
        ):
            stack.enter_context(patch.object(module, name, value))
        stack.enter_context(patch.object(panel, "manifest", side_effect=clips))
        stack.enter_context(patch.object(ledger, "systems", return_value=SYSTEMS))
        panel.freeze(panel.PANEL, clips())
        panel.freeze(ledger.SERVER, {"synthetic": True})
        ledger.output("capture", captured())

    def test_cold_ledger_detects_input_and_output_drift(self):
        requests = ledger.jobs("dev")
        output = list(ledger.execute(requests, answer))
        ledger.output("dev", output)
        self.assertEqual(len(ledger.predictions("dev")), len(requests))
        with self.assertRaises(ValueError):
            ledger.output("dev", output)
        ledger.stream_path("dev").write_text("")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            ledger.predictions("dev")

    def test_development_lock_precedes_test_and_no_labels_are_used_for_choices(self):
        dev = ledger.jobs("dev")
        ledger.output("dev", ledger.execute(dev, answer))
        truth = {"k0": "blue", "k1": "red"}
        with patch.object(score, "official", return_value=truth) as labels:
            rule = score.development()
            labels.assert_called_once_with("dev", clips()[:2])
        self.assertEqual(rule["exact"], 1)
        held = ledger.jobs("test")
        ledger.output("test", ledger.execute(held, answer))
        with patch.object(score, "labels", side_effect=AssertionError):
            frozen = score.held_choices()
            panel.freeze(ledger.DECISIONS, frozen)
            accepted = score.verify_decisions()
        self.assertEqual(accepted["first"], {"k2": True, "k3": True})
        with self.assertRaisesRegex(ValueError, "closed"):
            score.development()
        ledger.CALIBRATION.write_text("{}")
        with self.assertRaises((ValueError, KeyError)):
            score.verify_decisions()

    def test_paired_predictions_are_sealed_before_reference_and_manual_join(self):
        rows = clips()
        paired = rows[2]
        for suffix in ("b", "c"):
            rows.append(paired | {"key": "k2-" + suffix, "primary": False})
        config = panel.read(panel.DESIGN)
        config["selection"]["test_cross_region_questions"] = 1
        config["primary"]["draws"] = 100
        with ExitStack() as stack:
            for name, value in (
                ("PANEL", self.root / "paired-panel.json"),
                ("DESIGN", self.root / "paired-design.json"),
                ("LOCAL", self.root / "paired-local"),
            ):
                stack.enter_context(patch.object(panel, name, value))
            for name in ("SCORES", "MASK", "BLIND", "GRADES"):
                stack.enter_context(patch.object(score, name, self.root / (name + ".json")))
            stack.enter_context(patch.object(panel, "manifest", return_value=rows))
            receipts = {s: self.root / (s + "2.json") for s in ledger.RECEIPTS}
            stack.enter_context(patch.object(ledger, "RECEIPTS", receipts))
            panel.freeze(panel.DESIGN, config)
            panel.freeze(panel.PANEL, rows)
            capture_rows = [capture.row(c, "What color?", "What color!", "ok") for c in rows]
            ledger.output("capture", capture_rows)
            ledger.output("dev", ledger.execute(ledger.jobs("dev"), answer))
            with patch.object(score, "official", return_value={"k0": "blue", "k1": "red"}):
                score.development()

            held = ledger.jobs("test")
            predictions = list(ledger.execute(held, answer))
            for item in predictions:
                if item["key"] == "k3":
                    item.update(answer="orange", first=0.1)
            ledger.output("test", predictions)
            panel.freeze(ledger.DECISIONS, score.held_choices())
            accepted = score.verify_decisions()["first"]
            self.assertFalse(accepted["k3"])
            self.assertEqual(sum(accepted.values()), 3)
            references = {
                r["key"]: {"prompt": "What color?", "reference": "blue"}
                for r in rows if r["split"] == "test"
            }
            def synthetic_labels(split, cohort, **kwargs):
                if split == "dev":
                    return {"k0": {"reference": "blue"}, "k1": {"reference": "red"}}
                return references

            with patch.object(score, "labels", side_effect=synthetic_labels):
                result = score.evaluate()
                self.assertEqual(result["outcomes"]["ungated"]["n"], 2)
                self.assertEqual(result["outcomes"]["paired"]["delta"], 0.5)
                self.assertEqual(result["cross_region"]["counts"]["n"], 3)
                panel.freeze(score.SCORES, result)
                self.assertEqual(score.blinded(), 2)
            view, _ = score.manual_view()
            self.assertEqual({tuple(v[:2]) for v in view.values()}, {("What color?", "blue")})
            codes = "".join("C" if x[2] == "blue" else "W" for x in view.values())
            (panel.LOCAL / "codes.txt").write_text(codes)
            score.seal_manual()
            manual = score.manual_counts()
            self.assertEqual(manual["counts"]["factual"], {"C": 1, "W": 1})
            self.assertEqual(manual["counts"]["gate"], {"C": 1, "G": 1})
            self.assertEqual(manual["factual_to_gate"], {"CC": 1, "WG": 1})
            tampered = panel.read(ledger.DECISIONS)
            tampered["accept"]["first"]["k3"] = True
            ledger.DECISIONS.write_text(panel.packed(tampered))
            with self.assertRaisesRegex(ValueError, "pre-label"):
                score.verify_decisions()

    def test_held_output_is_blocked_without_calibration_receipt(self):
        requests = ledger.jobs("test")
        with self.assertRaises(FileNotFoundError):
            ledger.output("test", ledger.execute(requests, answer))
        self.assertFalse(ledger.stream_path("test").exists())


if __name__ == "__main__":
    unittest.main()
