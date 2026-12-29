import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import current_thread
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from inkling_duplex.phrase_delivery import speak
from scripts import v6_phrase_timing as d27
from scripts import v6_voice_timing as timing


def panel():
    return tuple(
        d27.Clip(str(i), team, "meeting" + str(i), 0, 16000, f"wave{i}")
        for i, team in enumerate(d27.TEAMS * 2)
    )


class FakeVoice:
    def __init__(self):
        self._ready = False
        self.thread = None
        self.renders = []

    def warm(self):
        self.thread = current_thread()
        self._ready = True

    def synthesize(self, text):
        self.renders.append(current_thread())
        return np.array([0, 0.00001, 0.1, len(text)], np.float32)

    def cancel(self):
        raise AssertionError("No cancellation expected")


def trial(clip, voice):
    def phrases(turn, current, submit):
        submit("Hello.", 0.001)
        submit("How are you?", 0.002)

    speaker = d27.ObservedVoice(voice)
    start = perf_counter()
    delivered = speak(SimpleNamespace(deliver_phrases=phrases), clip, speaker, lambda: True, mode="early")
    audio = d27.audio_audit(delivered, speaker.calls, start, perf_counter())
    return {
        "status": "candidate", "asr_s": 0.125, "input_sha256": clip.pcm,
        "cpu_s": 0.3, "asr_sha256": "recognition",
        "delivery": delivered.metrics, "audio": audio,
        "request": {
            "first_token_s": 0.1, "control": "audio", "tick_source": "stream", "code": 2,
            "speech_sha256": "logits", "input_samples": 16000, "limited": False, "incomplete": False,
        },
        "language": {
            "prompt_ids": [81, 41], "token_ids": [1, 2, 248046],
            "offer_positions": [2, 3], "token_wall_s": 0.25, "token_active_s": 0.22,
            "verified_ids": True, "natural": True, "offers_match": True, "causal_prefixes": True,
            "exact_text": True, "decoded_sha256": "reply", "rendered_sha256": "reply",
        },
    }


def paired_panel():
    turns = panel()
    probe = timing.Probe(FakeVoice())
    probe.warm()
    sample = trial(turns[0], probe)
    probe.measure(sample, "fresh")
    blocks = []
    for arm, group in timing.schedule(turns):
        fresh = arm == "fresh"
        rows = [
            deepcopy(sample) | {
                "clip": c.id, "input_sha256": c.pcm, "arm": arm, "estimated_nonquiet_s": 0.5 if fresh else 0.25,
            }
            for c in group
        ]
        blocks.append({
            "arm": arm, "startup_s": 0.125 if fresh else 0.5, "warm_s": 0.1,
            "startup_cpu_s": 0.09, "close_s": 0.001, "rows": rows,
        })
    return turns, blocks


class Timing(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_registered_crossover_with_distinct_first_teams(self):
        turns = panel()
        blocks = timing.schedule(turns)
        self.assertEqual([name for name, _ in blocks], ["fresh", "persistent", "persistent", "fresh"])
        self.assertEqual(blocks[0][1], blocks[1][1])
        self.assertEqual(blocks[2][1], blocks[3][1])
        self.assertNotEqual(blocks[0][1][0].team, blocks[2][1][0].team)
        self.assertCountEqual(blocks[0][1] + blocks[2][1], turns)
        for bad in (turns[:-1], turns[::-1], turns[:-1] + turns[:1]):
            with self.assertRaises(ValueError):
                timing.schedule(bad)

    def test_full_synthetic_comparison_checks_thread_ownership_and_onsets(self):
        voices = []

        def factory():
            voices.append(FakeVoice())
            return voices[-1]

        report = timing.compare(self.folder, panel(), factory, trial, lambda: None)
        self.assertEqual(report["matched"], 10)
        self.assertEqual(report["first"]["ready"]["delta"]["n"], 2)
        self.assertEqual(report["repeat"]["ready"]["delta"]["n"], 8)
        self.assertEqual([b["voice_threads"] for b in report["blocks_s"]], [5, 1, 1, 5])
        self.assertEqual(len(voices), 4)
        for i, voice in enumerate(voices):
            self.assertEqual(len(voice.renders), 10)
            self.assertTrue(all(not owner.is_alive() for owner in voice.renders))
            self.assertEqual(voice.thread in voice.renders, i in (1, 2))
            for j in range(5):
                _, begin = d27._read(self.folder / f"{i}.{j}.begin.json")
                row, _ = d27._read(self.folder / f"{i}.{j}.result.json")
                self.assertEqual(row["begin_sha256"], begin)
                self.assertEqual(row["nonquiet_index"], 2)
                self.assertEqual(row["audio"]["voice"][0]["leading_zero_frames"], 1)
                self.assertAlmostEqual(row["estimated_nonquiet_s"], row["audio"]["ready_s"] + 2 / 24000)
        self.assertFalse(report["device_playback"])
        with self.assertRaises(FileExistsError):
            timing.compare(self.folder, panel(), factory, trial, lambda: None)
        self.assertEqual(len(voices), 4)

    def test_startup_charged_only_once_per_session(self):
        turns, blocks = paired_panel()
        result = timing.summarize(turns, blocks)
        self.assertEqual(result["startup"]["startup"]["delta"]["p50"], 375)
        self.assertEqual(result["all"]["estimated_nonquiet"]["delta"]["p50"], -250)
        self.assertEqual(result["first"]["charged_nonquiet"]["delta"]["p50"], 125)
        self.assertEqual(result["repeat"]["charged_nonquiet"]["delta"]["p50"], -250)
        self.assertEqual(result["all"]["charged_nonquiet"]["delta"]["p95"], 125)
        self.assertEqual(result["all"]["charged_nonquiet"]["delta"]["mean"], -175)
        self.assertAlmostEqual(result["all"]["charged_ready"]["delta"]["mean"], 75)
        self.assertEqual(result["all"]["charged_nonquiet"]["higher"], 2)

    def test_nonquiet_clock_accounts_for_pending_silence_and_late_blocks(self):
        probe = timing.Probe(FakeVoice())
        probe.warm()
        first = np.full(2400, timing.THRESHOLD / 2, np.float32)
        second = np.array([0, -0.1], np.float32)
        for arrival, onset in ((0.06, 0.15), (0.4, 0.4)):
            probe.calls = [(current_thread(), a, 0.001) for a in (first, second)]
            row = {"audio": {"voice": [
                {"frames": len(raw), "pcm_sha256": d27.digest(raw, "<f4"), "pcm_s": t}
                for raw, t in ((first, 0.05), (second, arrival))
            ]}}
            probe.measure(row, "persistent")
            self.assertEqual(row["nonquiet_index"], 2401)
            self.assertAlmostEqual(row["estimated_nonquiet_s"], onset + 1 / timing.RATE)

    def test_measurement_refuses_misattributed_owner_or_pcm(self):
        for corrupt, error in ((False, RuntimeError), (True, ValueError)):
            probe = timing.Probe(FakeVoice())
            probe.warm()
            row = trial(panel()[0], probe)
            if corrupt:
                row["audio"]["voice"][0]["pcm_sha256"] = "wrong"
            with self.assertRaises(error):
                probe.measure(row, "persistent")

    def test_cancelled_backend_output_has_no_onset(self):
        probe = timing.Probe(FakeVoice())
        probe.warm()
        probe.synthesize("late")
        row = {"audio": {"voice": [], "frames": 0}, "delivery": {"cancelled": True}}
        probe.measure(row, "persistent")
        self.assertEqual(row["backend_calls"], 1)
        self.assertIsNone(row["estimated_nonquiet_s"])
        self.assertIsNone(row["nonquiet_index"])

    def test_identity_mismatch_is_kept_out_of_speed_comparison(self):
        turns, blocks = paired_panel()
        bad = blocks[1]["rows"][0]
        bad["nonquiet_index"] += 1
        bad["language"]["prompt_ids"][-1] += 1
        bad["language"]["token_ids"][0] += 1
        bad["language"]["offer_positions"][0] += 1
        bad["audio"]["pcm_sha256"] = "changed"
        bad["audio"]["voice"][0]["text_sha256"] = "changed"
        bad["audio"]["voice"][0]["leading_zero_frames"] += 1
        bad["audio"]["voice"][1]["nonquiet_index"] += 1
        report = timing.summarize(turns, blocks)
        self.assertEqual(report["planned"], 10)
        self.assertEqual(report["matched"], 9)
        self.assertEqual(set(report["coverage"][0]["issues"]), {
            "identity/nonquiet_index", "identity/token_ids", "identity/prompt_ids", "identity/offer_positions",
            "identity/pcm_sha256", "phrase/text_sha256", "phrase/nonquiet_index", "phrase/leading_zero_frames",
        })

    def test_nonrecognition_limit_cancel_and_quiet_audio_keep_original_denominator(self):
        turns, blocks = paired_panel()
        failed = blocks[0]["rows"]
        failed[0] = {"clip": failed[0]["clip"], "arm": "fresh", "status": "no_recognition", "nonquiet_index": None}
        failed[1]["request"]["limited"] = True
        failed[2]["delivery"]["cancelled"] = True
        failed[3]["nonquiet_index"] = None
        failed[4]["language"]["exact_text"] = False
        report = timing.summarize(turns, blocks)
        self.assertEqual(report["matched"], 5)
        counts = report["outcomes"]["fresh"]
        self.assertEqual(counts["trials"], 10)
        self.assertEqual(counts["status_no_recognition"], 1)
        self.assertEqual(counts["cancelled"], 1)
        self.assertEqual(counts["stale_pcm"], 1)
        self.assertEqual(counts["limited"], 1)
        self.assertEqual(counts["no_onset"], 2)

    def test_changed_panel_or_missing_arm_cannot_be_scored(self):
        turns, blocks = paired_panel()
        with self.assertRaises(ValueError):
            timing.summarize(turns, blocks[:-1])
        blocks[-1]["rows"][0]["arm"] = "persistent"
        with self.assertRaises(ValueError):
            timing.summarize(turns, blocks)
        blocks[-1]["rows"][0]["arm"] = "fresh"
        blocks[-1]["rows"].reverse()
        with self.assertRaises(ValueError):
            timing.summarize(turns, blocks)

    def test_guard_precedes_voice_creation(self):
        factory = Mock()
        with self.assertRaises(SystemExit):
            timing.compare(self.folder, panel(), factory, trial, Mock(side_effect=SystemExit("stop")))
        factory.assert_not_called()
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_interrupted_request_keeps_begin_failure_and_closes_worker(self):
        voice = FakeVoice()
        with self.assertRaisesRegex(OSError, "render"):
            timing.block(
                self.folder, 0, "persistent", panel()[:5], lambda: voice,
                Mock(side_effect=OSError("render")), lambda: None,
            )
        self.assertFalse(voice.thread.is_alive())
        _, digest = d27._read(self.folder / "0.0.begin.json")
        failure, _ = d27._read(self.folder / "0.0.error.json")
        self.assertEqual(failure, {"begin_sha256": digest, "exception": "OSError"})
        self.assertFalse((self.folder / "0.1.begin.json").exists())
