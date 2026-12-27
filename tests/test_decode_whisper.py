from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import decode_whisper_pilot as pilot
from decode_whisper_pilot import compare, readiness, waveform, worker
from decode_whisper_probe import candidate, profile, summarize
from decode_whisper_study import DEST, ROOT, SAMPLES, pcm, read
from synthesis_focus_slot import Sample


class Tokenizer:
    eot = 100

    def split_to_word_tokens(self, ids):
        self.ids = ids
        words = {1: " It", 2: " costs", 3: " 12", 4: ".", 5: "50", 6: "!", 100: "eot"}
        return [words[i] for i in ids], []


class Model:
    def __init__(self, complete=True):
        self.clock = 0
        self.complete = complete
        self.segments = [{"seek": 0, "tokens": [110, 1, 2, 3, 4, 5, 6, 150]}]

    def encode(self, data):
        self.clock += 800
        return data

    def generate_with_fallback(self, encoded):
        self.clock += 400
        return encoded

    def _split_segments_by_timestamps(self, tokens):
        return self.segments, 800, self.complete

    def add_word_timestamps(self, segments, tokenizer, encoder_output, frames, prepend, append, **kwargs):
        self.find_alignment()
        self.clock += 5
        return 0.0

    def find_alignment(self):
        self.clock += 120

    def run(self, *, repeats=1, text="It costs 12. 50!", skip=False, fail=False):
        for _ in range(repeats):
            data = self.generate_with_fallback(self.encode(None))
            if not skip:
                groups, _, _ = self._split_segments_by_timestamps(tokens=data)
                self.add_word_timestamps(
                    [groups], Tokenizer(), data, 800, "(", ".!", last_speech_timestamp=0.0
                )
            if fail:
                raise RuntimeError("cancel")
        self.clock += 2
        return SimpleNamespace(text=text, words=((text, 0.0, 1.0),) if text else ())


class TestWhisper(unittest.TestCase):
    def probe(self, model, **kwargs):
        return profile(model, lambda: model.run(**kwargs), clock=lambda: model.clock)

    def test_projection_filters_special_tokens_and_preserves_punctuation(self):
        model, tokenizer = Model(), Tokenizer()
        self.assertEqual(candidate(model.segments, tokenizer, "(", ".!"), "It costs 12. 50!")
        self.assertEqual(tokenizer.ids, [1, 2, 3, 4, 5, 6, 100])
        self.assertEqual(model.segments[0]["tokens"], [110, 1, 2, 3, 4, 5, 6, 150])

    def test_lead_excludes_encoder_and_search(self):
        model = Model()
        result, record = self.probe(model)
        self.assertEqual(result.text, "It costs 12. 50!")
        self.assertEqual((record["encode_ms"], record["search_ms"], record["alignment_ms"]), (800, 400, 125))
        self.assertEqual(record["find_alignment_ms"], 120)
        self.assertEqual((record["preview_at_ms"], record["asr_ms"], record["lead_ms"]), (1200, 1327, 127))
        self.assertTrue(record["hit"])
        self.assertNotIn("It costs", str(record))
        self.assertNotIn("add_word_timestamps", vars(model))

    def test_ambiguous_tail_or_silence_never_qualifies(self):
        for model, kwargs in ((Model(False), {}), (Model(), {"skip": True, "text": ""})):
            _, record = self.probe(model, **kwargs)
            self.assertFalse(record["offered"])
            self.assertEqual(record["lead_ms"], 0)

    def test_matching_text_on_a_later_window_is_still_a_miss(self):
        for args in ({"repeats": 2}, {"text": "It costs 12.50!"}):
            _, record = self.probe(Model(), **args)
            self.assertTrue(record["offered"])
            self.assertFalse(record["hit"])
            self.assertEqual(record["lead_ms"], 0)

    def test_cancel_restores_instance(self):
        model = Model()
        before = dict(vars(model))
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            self.probe(model, fail=True)
        self.assertEqual(set(before), set(vars(model)))

    def test_embedded_punctuation_and_multiple_segments(self):
        tokenizer = SimpleNamespace(
            eot=9, split_to_word_tokens=lambda ids: ([" (", "free", ")", ",", " yes", "eot"], [])
        )
        self.assertEqual(
            candidate([{"tokens": [1, 2, 3]}, {"tokens": [4, 5]}], tokenizer, "(", "),"), "(free), yes"
        )

    def test_empty_text_and_missing_words_never_hit(self):
        model = Model()
        _, record = self.probe(model, text="")
        self.assertEqual(record["lead_ms"], 0)
        self.assertFalse(record["hit"])

    def test_order_cannot_change_measured_output(self):
        for order in ("AB", "BA"):
            model = Model()
            row = compare(model, model.run, order)
            self.assertTrue(row["hit"])
            self.assertEqual(row["word_count"], 1)
            self.assertNotIn("It costs", str(row))

    def test_word_time_drift_rejects_entire_pair(self):
        model = Model()
        offsets = iter([0.1, 0.11])

        def changed():
            result = model.run()
            result.words = ((result.text, next(offsets), 1.0),)
            return result

        with self.assertRaisesRegex(ValueError, "timestamps"):
            compare(model, changed, "BA")

    def test_foreign_worker_and_unstable_memory_rejected(self):
        with patch.dict("os.environ", {}, clear=True), self.assertRaisesRegex(SystemExit, "supervised"):
            worker()
        for available, pressure, free in ((6.9, 1, 1200), (8, 2, 1200), (8, 1, 900)):
            state = Sample(0, available, pressure, 1, free)
            self.assertFalse(
                readiness(SimpleNamespace(sample=lambda state=state: state))["eligible_for_stability_check"]
            )
        state = Sample(0, 8, 1, 1, 1200)
        with patch("decode_whisper_pilot.competing", return_value=999):
            self.assertFalse(
                readiness(SimpleNamespace(sample=lambda state=state: state))["eligible_for_stability_check"]
            )

    @unittest.skipUnless((ROOT / "data/conversation/ami_scenario/audio_samples").exists(), "Local AMI corpus")
    def test_ami_clip_samples_equal_original_benchmark(self):
        import numpy as np
        import soundfile as sf

        channels = set()
        for trial in read(DEST)["evidence"]["pilot"]:
            name, tick = trial["meeting"], trial["tick"]
            path = ROOT / "data/conversation/ami_scenario/audio_samples" / f"{name}.Mix-Headset.wav"
            if not path.is_file():
                self.skipTest("AMI development recording unavailable")
            with sf.SoundFile(path) as source:
                channels.add(source.channels)
                source.seek(tick * 1280 - SAMPLES)
                expected = source.read(SAMPLES, dtype="float32")
            if expected.ndim == 2:
                expected = expected.mean(axis=1, dtype=np.float32)
            actual = waveform(pcm(name, tick))
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertEqual(channels, {1, 2})

    def test_guard_stops_a_mocked_child_before_recording_under_swap_or_pressure(self):
        for level, used in ((1, 30.25), (2, 30.0)):
            state = Sample(0, 8, level, used, 1200)
            slot = SimpleNamespace(start=lambda: (30, 8.0, 755), sample=lambda state=state: state)
            with (
                TemporaryDirectory() as temp,
                patch.multiple(
                    pilot,
                    Slot=lambda slot=slot: slot,
                    RESULT=Path(temp) / "result.json",
                    readiness=lambda _: {"eligible_for_stability_check": True},
                    pressure=lambda: 1,
                    competing=lambda: None,
                    verify=lambda: None,
                ),
                patch.object(pilot.subprocess, "Popen") as launch,
            ):
                child = launch.return_value
                child.poll.return_value = None
                with self.assertRaisesRegex(SystemExit, "memory pressure"):
                    pilot.run()
                child.kill.assert_called_once()
                self.assertFalse(pilot.RESULT.exists())

    def test_all_turn_gate_caps_prompt_and_charges_misses(self):
        records = [self.probe(Model())[1], self.probe(Model(), text="wrong")[1], self.probe(Model(False))[1]]
        report = summarize(records, [90, 150])
        self.assertEqual(report["hits"], 1)
        self.assertEqual(report["offers"], 2)
        self.assertAlmostEqual(report["gross_ms"], 108.5 / 3, places=3)
        self.assertAlmostEqual(report["net_40ms_miss"], 68.5 / 3, places=3)


if __name__ == "__main__":
    unittest.main()
