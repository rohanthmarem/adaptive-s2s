from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import decode_word_note_panel as panel
import decode_word_note_predict as predict
import decode_word_note_report as report
import decode_word_note_study as study
from decode_word_note_align import anchored

from adaptive_s2s.note_codec import NoteCodec
from adaptive_s2s.tick_alignment import SYMBOLS
from adaptive_s2s.types import Transcript, Word


def fixture():
    tokens = [
        {
            "start_ms": i * 80,
            "end_ms": (i + 1) * 80,
            "available_ms": (i + 3) * 80,
            "speech_id": 0,
            "tone_id": 0,
            "delivery_id": 0,
        }
        for i in range(8)
    ]
    codec = NoteCodec(list("abcdefgh"), list("pqrst"), [[0.0] * 8] * 256, [[0.1] * 5] * 256, 8, 2, 12)
    words = [Word("a", 0.0, 0.2, 0.8), Word("new", 0.2, 0.4, 0.9), Word("day", 0.4, 0.6, 0.7)]
    trace = {
        "tick_ms": 80,
        "delay_ms": 160,
        "codes_per_stream": 256,
        "tokens": tokens,
        "audio_ms": 800.0,
        "text": "a new day",
        "words": [vars(w).copy() for w in words],
    }
    return trace, Transcript(trace["text"], words), codec


class StubHead:
    def __init__(self, scores):
        self.scores = scores

    def attach(self, trace, hidden):
        trace["focus"] = {"available_ms": trace["audio_ms"], "kind": "requested_emphasis"}
        for row, score in zip(trace["words"], self.scores, strict=True):
            row["focus_id"] = score


def fixture_packets():
    trace, text, codec = fixture()
    capture = predict.Capture({"timing": StubHead([8, 9, 7]), "listeners": StubHead([7, 230, 8])})
    capture.attach(trace, np.zeros((10, 8)))
    note, sha = predict.round_trip(trace, text, codec)
    control, timing_sha = predict.round_trip(capture.timing, text, codec)
    return {"acoustic": note, "timing": control, "sha256": sha, "timing_sha256": timing_sha}


class Codec(unittest.TestCase):
    def test_both_packed_heads_keep_independent_scores_and_exact_words(self):
        pair = fixture_packets()
        self.assertNotEqual(pair["sha256"], pair["timing_sha256"])
        self.assertEqual([w["focus_id"] for w in pair["acoustic"]["words"]], [7, 230, 8])
        self.assertEqual([w["focus_id"] for w in pair["timing"]["words"]], [8, 9, 7])
        packets = {k: deepcopy(pair) for k in panel.ARMS}
        predict.packet_identity(packets)
        packets["gamma20"]["acoustic"]["words"][0]["prob"] = 0.0
        with self.assertRaises(ValueError):
            predict.packet_identity(packets)

    def test_postpack_mismatch_and_output_privacy(self):
        trace, expected, codec = fixture()
        StubHead([6, 90, 4]).attach(trace, None)
        trace["words"][0]["prob"] = 0.11
        with self.assertRaises(ValueError):
            predict.round_trip(trace, expected, codec)
        for data in [trace, {"bad": "unexpected raw string"}, [{"text": "private"}]]:
            with self.assertRaises(ValueError):
                report.aggregate_only(data)

    def test_known_synthetic_emissions_on_a_nonzero_offset(self):
        wave = np.zeros(16000, dtype=np.float32)
        logits = np.full((50, len(SYMBOLS)), -100.0)
        logits[:, 0] = 0.0
        for frame, char in ((5, "a"), (8, "|"), (12, "b")):
            logits[frame, SYMBOLS.index(char)] = 100.0
        raw = Transcript("a b", [Word("a", 0.02, 0.06), Word("b", 0.07, 0.3)])
        recovered = anchored(wave, logits, wave[320:8000], raw)
        self.assertAlmostEqual(recovered.words[0].start, 0.0225)
        self.assertAlmostEqual(recovered.words[1].end, 0.3025)
        self.assertLessEqual(recovered.words[0].end, recovered.words[1].start)


class Runner(unittest.TestCase):
    def test_cpu_pressure_deadline_and_unguarded_worker(self):
        with patch.dict(os.environ, {study.PARENT: "wrong"}), self.assertRaisesRegex(SystemExit, "guarded"):
            study.worker("ami")
        with (
            patch.dict(os.environ, {study.START: "2000-01-01T00:00:00Z", study.END: "2001-01-01T00:00:00Z"}),
            self.assertRaisesRegex(SystemExit, "slot"),
        ):
            study.window()
        self.assertEqual(study.stop_reason(1, 0, None, 2016 * study.MIB, 100), "combined_peak")
        self.assertEqual(study.stop_reason(1, 8.1, None, 0, 10), "memory_pressure")
        self.assertEqual(study.stop_reason(2, 0, None, 0, 6), "memory_pressure")
        self.assertEqual(study.stop_reason(1, 0, None, 0, 1), "deadline")
        self.assertIsNone(study.stop_reason(1, 8, None, 0, 5))

    def test_incomplete_or_duplicate_study_is_not_overwritten(self):
        def fake(stage, path, *args):
            if stage == "ami":
                study.write_json(path, {"worker_peak_bytes": 42, "text": "private"})
            else:
                study.write_json(path, {"worker_peak_bytes": 42, "audit": {"words": 10}})
            return {"status": 0}

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(panel, "DIR", Path(temp)),
            patch.object(panel, "SEAL", Path(temp) / "registration"),
            patch.object(study, "window", return_value=datetime.now(UTC) + timedelta(minutes=5)),
            patch.object(study, "Slot"),
            patch.object(study, "ready", return_value=(None, 12)),
            patch.object(study, "validate_guard") as guard,
            patch.object(study, "supervise", side_effect=fake) as launch,
        ):
            panel.SEAL.write_text("registered")
            with self.assertRaisesRegex(ValueError, "speech records"):
                study.run("ami")
            self.assertFalse((panel.DIR / "ami.json").exists())
            self.assertTrue((panel.DIR / "ami_interrupted.json").exists())
            guard.assert_not_called()
            study.run("ivie")
            guard.assert_called_once_with({"status": 0}, 42)
            self.assertFalse((panel.DIR / "ivie_interrupted.json").exists())
            result = panel.read(panel.DIR / "ivie.json")
            self.assertEqual(result["result_sha256"], panel.signature(result["payload"]))
            for stage in study.STAGES:
                with self.assertRaisesRegex(ValueError, "Existing"):
                    study.run(stage)
            self.assertEqual(launch.call_count, 2)

    def test_mocked_ami_retains_empty_turn_and_incomplete_match(self):
        example = fixture()[1]
        blank = Transcript("", [])
        turns = [
            {
                "words": ["a", "new", "day", "please"],
                "reference": [[0.0, 0.2], [0.2, 0.4], [0.4, 0.6], [0.6, 0.8]],
                "start": 0,
                "stop": 16000,
                "team": k,
            }
            for k in ("t1", "t2")
        ]

        def answer(t):
            return (
                dict.fromkeys(panel.ARMS, t),
                {},
                {
                    "transcript": "opaque",
                    "words": len(t.words),
                    "samples": 16000,
                    "asr_ms": 1.0,
                    "moved": dict.fromkeys(panel.ARMS, 0),
                    "retime_ms": {"gamma20": 0.1, "wav2vec2": 0.2},
                },
            )

        with (
            patch.object(predict, "Models") as models,
            patch.object(panel, "select", return_value=turns),
            patch.object(predict, "meeting_audio", return_value=np.zeros(16000)),
            patch.object(sys, "stdout", io.StringIO()),
        ):
            models.return_value.predict.side_effect = [answer(example), answer(blank)]
            data = json.loads(json.dumps(predict.run_ami(), allow_nan=False, sort_keys=True))
        spec = {"turns": 2, "teams": {"t1": 1, "t2": 1}, "samples": 32000, "words": 8}
        report.aggregate_only(data)
        report.check_ami(data, spec)
        self.assertEqual(data["results"]["pooled"]["arms"]["gamma20"]["both_within"], 3 / 8)
        data["results"]["pooled"]["reference"] -= 1
        with self.assertRaises(ValueError):
            report.check_ami(data, spec)

    def test_resource_receipt_rejects_missing_member_and_time_overrun(self):
        log = {
            "stop": None,
            "status": 0,
            "available_gb": 10.1,
            "min_swap_free_mib": 1000,
            "min_available_gb": 7.5,
            "swap_growth_mib": 8,
            "sum_rss_bytes": 100,
            "rss_at_peak_bytes": [90, 10],
            "sampled_peak_mib": 0.01,
            "start": "2026-12-27T07:00:00Z",
            "latest": "2026-12-27T07:02:00Z",
            "elapsed_s": 110.0,
        }
        study.validate_guard(log, 80)
        for broken in (
            {"rss_at_peak_bytes": [90]},
            {"elapsed_s": 120},
            {"swap_growth_mib": 9},
            {"available_gb": 10},
        ):
            with self.assertRaises(ValueError):
                study.validate_guard(log | broken, 80)

    def test_mocked_ivie_run_checks_original_packet_before_opening_label_clock(self):
        with (
            patch.object(predict, "Models") as models,
            patch.object(panel, "read") as read,
            patch("soundfile.read", return_value=(np.zeros(1600), 16000)),
            patch.object(np, "load") as load,
            patch.object(sys, "stdout", io.StringIO()),
        ):
            key = "b-c2-f2_6"
            pairs = {k: fixture_packets() for k in panel.ARMS}
            models.return_value.predict.return_value = (None, pairs, {})
            read.side_effect = [
                {"ivie": {"keys": [key]}},
                {"clocks": {"bounded_whisper_base.en": {"recordings": {key: {"sha256": "wrong"}}}}},
            ]
            with self.assertRaisesRegex(ValueError, "before IViE"):
                predict.run_ivie()
            load.assert_not_called()

    def test_mocked_complete_ivie_pipeline_serializes_only_aggregates(self):
        pair = fixture_packets()
        hit = {"hits": 1, "covered": 1, "near": 1}
        miss = {"hits": 0, "covered": 0, "near": 0}
        profile = {"n": 1, "acoustic": hit, "timing": hit, "length": miss, "rotated": miss}
        key = "b-c2-f2_6"
        ledger = {
            "words": 3,
            "sha256": pair["sha256"],
            "emitted": dict.fromkeys(["conservative", "expanded"], profile),
        }
        original = {
            "clocks": {"bounded_whisper_base.en": {"recordings": {key: ledger}, "totals": {"words": 3}}}
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(predict, "Models") as models,
            patch.object(panel, "read") as read,
            patch.object(panel, "IVIE", Path(tmp)),
            patch("soundfile.read", return_value=(np.zeros(12800), 16000)),
            patch.object(sys, "stdout", io.StringIO()),
            patch.dict(panel.SPEC["ivie"], {"all_p_marks": 1}),
        ):
            fake = {
                "transcript": "opaque",
                "words": 3,
                "samples": 12800,
                "asr_ms": 1.0,
                "moved": dict.fromkeys(panel.ARMS, 0),
                "retime_ms": {"gamma20": 0.1, "wav2vec2": 0.2},
            }
            models.return_value.predict.return_value = (None, dict.fromkeys(panel.ARMS, pair), fake)
            read.side_effect = [{"ivie": {"keys": [key]}}, original, original]
            inputs = {key: [["a", 0, 10], ["new", 10, 20], ["day", 20, 30]]}
            np.savez(
                Path(tmp) / "emphasis_clocks.npz", data=np.frombuffer(json.dumps(inputs).encode(), np.uint8)
            )
            (Path(tmp) / "labels").mkdir()
            (Path(tmp) / f"labels/{key}.pms").write_bytes(b"#\n0 0 %\n0.3 0 P\n0.6 0 %\n")
            result = predict.run_ivie()
            result = json.loads(json.dumps(result, allow_nan=False, sort_keys=True))
            report.aggregate_only(result)
            report.check_ivie(result, {"keys": [key]})
            self.assertEqual(result["results"]["totals"]["scored"], 3)


if __name__ == "__main__":
    unittest.main()
