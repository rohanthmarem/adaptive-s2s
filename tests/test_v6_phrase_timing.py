import json
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from inkling_duplex.tone_reply import ToneReplies
from inkling_duplex.turn_encoder import TurnEncoder
from scripts import v6_phrase_timing as timing


def cohort():
    return [
        {
            "kind": "ami", "split": "validation", "team": team, "meeting": team + "_m",
            "start": i * 5000, "stop": (i + 1) * 5000, "id": f"{team}-{i}", "pcm": f"{i}-{team}",
        }
        for team in timing.TEAMS for i in range(24)
    ]


class Panel(unittest.TestCase):
    def test_fixed_two_per_team_exposed_only_plus_one_unused_smoke(self):
        rows = cohort()
        smoke, panel = timing.select(rows)
        self.assertEqual(Counter(c.team for c in panel), {t: 2 for t in timing.TEAMS})
        self.assertEqual(len(set((smoke, *panel))), 11)
        rows += [{"kind": "ami", "split": "test"}, {"kind": "expresso", "split": "train"}]
        self.assertEqual(timing.select(reversed(rows)), (smoke, panel))

    def test_missing_or_ambiguous_roster_refused(self):
        rows = cohort()
        with self.assertRaises(ValueError):
            timing.select(rows[:-1])
        rows[-1]["id"] = rows[0]["id"]
        with self.assertRaises(ValueError):
            timing.select(rows)

    def test_duplicate_pcm_and_overlapping_windows_are_skipped(self):
        rows = cohort()
        first, second, *others = sorted(rows[:24], key=lambda r: timing.sha(("D27.ami.v1:" + r["id"]).encode()))
        second.update(start=first["start"] + 1, stop=first["stop"] + 1)
        others[0]["pcm"] = first["pcm"]
        smoke, panel = timing.select(rows)
        used = {clip.id for clip in (*panel, smoke)}
        self.assertIn(first["id"], used)
        self.assertTrue(used.isdisjoint({second["id"], others[0]["id"]}))

    def test_all_six_orders_and_balanced_within_team(self):
        orders = [timing.order(i) for i in range(10)]
        self.assertEqual(len(set(orders)), 6)
        for first, second in zip(orders[:5], orders[5:], strict=True):
            self.assertEqual(first, second[::-1])
            self.assertCountEqual(first, timing.MODES)
        for control in ("complete", "delayed"):
            self.assertEqual(sum(x.index("early") < x.index(control) for x in orders), 5)

    def test_precision_must_precede_imports_and_lease(self):
        timing.fresh_precision({"MLX_ENABLE_TF32": "0"}, {"numpy": None})
        for flag, loaded in ((None, {}), ("1", {}), ("0", {"mlx.core": None}), ("0", {"mlx": None})):
            with self.assertRaises(RuntimeError):
                timing.fresh_precision({"MLX_ENABLE_TF32": flag}, loaded)


class Vocabulary:
    all_special_ids = (*timing.STOP_IDS, 248077)

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise ValueError("Unexpected normalization")
        words = {1: "This is ready.", 2: " We can begin.", 3: " Unfinished", 248077: "<|blocked|>"}
        return "".join(words[i] for i in ids)


class Generator:
    ids = (1, 2, 248046)

    @contextmanager
    def stream(self, prompt, tone, stops, cap):
        yield (
            SimpleNamespace(
                index=i, token_id=token, is_stop=token in stops,
                finish_reason="stop" if token in stops else "length" if i == len(self.ids) - 1 else None,
                elapsed_s=0.1 * (i + 1), active_s=0.08 * (i + 1),
            )
            for i, token in enumerate(self.ids)
        )


class Delivery(unittest.TestCase):
    def setUp(self):
        self.pcm = np.linspace(-0.1, 0.1, 3001, dtype=np.float32)
        self.clip = timing.Clip("a", "team", "one", 0, len(self.pcm), timing.digest(self.pcm, "<f4"))
        self.asr = Mock()
        self.asr.begin.return_value.finish.return_value = SimpleNamespace(
            status="ok", speech=SimpleNamespace(text="What happens next?")
        )
        reader = Mock()
        reader.stream.return_value.finish.return_value = np.array([[2, 1, 0, 0, 0, 1, 1, 0]], np.float32)
        source = TurnEncoder(reader)
        self.clock = source.attach(self.asr)
        self.addCleanup(self.clock.close)
        worker = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(worker.shutdown)
        self.generator = Generator()
        self.agent = ToneReplies(
            worker, source, self.generator, Mock(return_value=[91, 48]), Vocabulary(),
            timing.STOP_IDS, "system", audit=True,
        )
        self.voice = Mock()
        self.voice.synthesize.side_effect = lambda text: np.array([0, len(text), ord(text[0])], np.float32)

    def trial(self, mode, current=lambda: True):
        return timing.measure(self.agent, self.clock, self.voice, self.pcm, mode, current) | {"session_start": 0}

    def triple(self):
        return {mode: self.trial(mode) for mode in timing.MODES}

    def test_matched_timings_use_nonzero_pcm_not_offer(self):
        triple = self.triple()
        self.assertEqual(timing.issues(self.clip, triple), set())
        for mode, row in triple.items():
            language, audio = row["language"], row["audio"]
            self.assertEqual(language["prompt_ids"], [91, 48])
            self.assertEqual(language["token_ids"], [1, 2, 248046])
            self.assertEqual(language["offer_positions"], [3] if mode == "complete" else [2, 3])
            self.assertEqual(language["decoded_words"], 6)
            self.assertEqual(audio["voice"][0]["leading_zero_frames"], 1)
            self.assertEqual(audio["ready_s"], audio["voice"][0]["pcm_s"])
            self.assertGreaterEqual(audio["recording_s"], audio["ready_s"])
            self.assertGreaterEqual(audio["ready_s"], row["delivery"]["first_submit_s"])
            self.assertEqual(row["request"]["tick_source"], "stream")
            if mode != "early":
                self.assertGreaterEqual(audio["ready_minus_generation_s"], 0)
        held = triple["delayed"]["delivery"]
        self.assertLessEqual(held["first_offer_s"], held["generation_s"])
        self.assertLessEqual(held["generation_s"], held["first_submit_s"])
        self.assertEqual(triple["early"]["audio"]["pcm_sha256"], triple["delayed"]["audio"]["pcm_sha256"])
        self.assertNotEqual(triple["early"]["audio"]["pcm_sha256"], triple["complete"]["audio"]["pcm_sha256"])

    def test_omitted_words_and_noncausal_prefixes_are_detected(self):
        decisions = timing.Decisions(self.generator)
        with decisions.stream([91, 48], 3, timing.STOP_IDS, 192) as events:
            list(events)
        request = self.trial("early")["request"]
        bad = timing.language_audit(
            decisions, [("This is ready. We can begin.", 1)], [("This is ready.",)], request, Vocabulary(),
        )
        self.assertFalse(bad["exact_text"])
        self.assertFalse(bad["offers_match"])
        self.assertFalse(bad["causal_prefixes"])
        self.assertEqual(bad["tail_words"], 3)
        request["prompt_sha256"] = "corrupt"
        self.assertFalse(timing.language_audit(decisions, [], [], request, Vocabulary())["verified_ids"])

    def test_identity_failures_are_separate_from_speed(self):
        triple = self.triple()
        triple["early"]["language"]["token_ids"][0] = 111
        triple["complete"]["language"]["prompt_ids"][1] = 111
        triple["delayed"]["audio"]["voice"][0]["pcm_sha256"] = "other"
        triple["complete"]["asr_sha256"] = "changed"
        triple["complete"]["request"]["speech_sha256"] = "changed"
        triple["delayed"]["input_sha256"] = "changed"
        report = timing.summarize([self.clip], list(triple.values()))
        self.assertEqual(report["matched_turns"], 0)
        self.assertEqual(report["paired"]["delayed"], {})
        self.assertEqual(set(report["coverage"][0]["issues"]), {
            "identity/token_ids", "identity/prompt_ids", "chunks/pcm_sha256", "identity/asr_sha256",
            "identity/speech_sha256", "identity/input_sha256", "delayed/input",
        })

    def test_truncation_retains_prefix_audio_and_missing_word_count(self):
        self.generator.ids = (1, 3)
        rows = list(self.triple().values())
        report = timing.summarize([self.clip], rows)
        self.assertEqual(rows[0]["language"]["tail_words"], 1)
        self.assertEqual(report["matched_turns"], 0)
        self.assertEqual(report["outcomes"]["early"]["limited"], 1)
        self.assertEqual(report["outcomes"]["delayed"]["noncandidate_with_pcm"], 1)
        self.assertEqual(report["outcomes"]["complete"]["noncandidate_with_pcm"], 0)

    def test_failed_asr_revocation_and_blocked_output_keep_denominator(self):
        self.generator.ids = (248077, 248046)
        blocked = self.trial("early")
        revoked = self.trial("delayed", lambda: False)
        self.asr.begin.return_value.finish.return_value = SimpleNamespace(status="empty", speech=None)
        failed = self.trial("complete")
        report = timing.summarize([self.clip], [blocked, revoked, failed])
        self.assertEqual(report["planned_turns"], 1)
        self.assertEqual(report["matched_turns"], 0)
        self.assertEqual(report["outcomes"]["early"]["status_blocked"], 1)
        self.assertEqual(report["outcomes"]["delayed"]["cancelled"], 1)
        self.assertEqual(report["outcomes"]["complete"]["status_no_recognition"], 1)
        self.voice.synthesize.assert_not_called()

    def test_silent_chunk_cannot_qualify(self):
        self.voice.synthesize.side_effect = lambda text: np.zeros(30, np.float32)
        row = self.trial("early")
        self.assertFalse(row["audio"]["usable"])
        self.assertIsNone(row["audio"]["ready_s"])

    def test_cancel_during_synthesis_preserves_work_but_no_returned_audio(self):
        revoked = Event()

        def revoke(phrase):
            revoked.set()
            return np.ones(12, np.float32)

        self.voice.synthesize.side_effect = revoke
        row = self.trial("complete", lambda: not revoked.is_set())
        self.assertTrue(row["delivery"]["cancelled"])
        self.assertEqual(row["audio"]["frames"], 0)
        self.assertEqual(row["audio"]["voice"][0]["frames"], 12)
        self.assertFalse(row["audio"]["voice"][0]["assembled"])
        self.assertFalse(row["audio"]["usable"])

    def test_reordered_pcm_cannot_qualify(self):
        metrics = self.trial("early")["delivery"]
        one, two = np.array([1, 0], np.float32), np.array([2, 3], np.float32)
        result = SimpleNamespace(samples=np.concatenate([two, one]), metrics=metrics)
        audio = timing.audio_audit(result, [("One", one, 0, 1), ("Two", two, 1, 2)], 0, 3)
        self.assertFalse(audio["usable"])
        self.assertFalse(audio["voice"][0]["assembled"])
        self.assertEqual(audio["ready_s"], 1)
        self.assertEqual(audio["held_after_ready_s"], 2)

    def test_inserted_sentence_pause_is_distinct_from_missing_signal(self):
        sentences = {
            "This is ready.": [1.0], "We can begin.": [2.0], "This is ready. We can begin.": [1, 0, 0, 2],
        }
        self.voice.synthesize.side_effect = lambda text: np.array(sentences[text], np.float32)
        rows = list(self.triple().values())
        report = timing.summarize([self.clip], rows)
        self.assertEqual(report["complete_same_nonzero_sequence"], 1)
        self.assertFalse(report["coverage"][0]["complete_same_pcm"])
        sentences["This is ready. We can begin."][-1] = 0
        rows[-1] = self.trial("complete")
        self.assertEqual(timing.summarize([self.clip], rows)["complete_same_nonzero_sequence"], 0)

    def test_signed_overlap_uses_the_measured_generation_boundary(self):
        signal = np.ones(8, np.float32)
        metrics = {
            "sample_rate": 24000, "first_submit_s": 0.5, "first_synth_s": 0.75,
            "first_nonzero_pcm_s": 1.0, "wall_s": 2.5, "cancelled": False,
            "backpressure": False, "phrase_count": 1, "synth_count": 1,
        }
        for generation, gap in ((2, -1), (1, 0), (0.25, 0.75)):
            result = SimpleNamespace(samples=signal, metrics=metrics | {"generation_s": generation})
            audio = timing.audio_audit(result, [("Ready", signal, 5.75, 6)], 5, 7.5)
            self.assertEqual(audio["ready_minus_generation_s"], gap)
            self.assertEqual(audio["held_after_ready_s"], 1.5)
            self.assertTrue(audio["usable"])

    def test_signed_paired_deltas_and_first_session_sensitivity(self):
        clips = [self.clip] * 10
        triple = self.triple()
        for mode, value in zip(timing.MODES, (0.5, 0.75, 0.25), strict=True):
            triple[mode]["audio"]["ready_s"] = value
        rows = [triple[mode] for i in range(10) for mode in timing.order(i)]
        report = timing.summarize(clips, rows)
        self.assertEqual(report["matched_turns"], 10)
        self.assertEqual(report["paired"]["delayed"]["ready"]["p50"], -250)
        self.assertEqual(report["paired"]["complete"]["ready"]["p95"], 250)
        self.assertEqual(report["excluding_session_first"]["delayed"]["ready"]["lower"], 9)
        self.assertEqual(timing.statistics(range(10))["p95"], 9)
        with self.assertRaises(ValueError):
            timing.summarize(clips, rows[:-1])
        rows[-1] = rows[-1] | {"session_start": 29}
        with self.assertRaises(ValueError):
            timing.summarize(clips, rows)


class Receipts(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "experiment"
        self.clips = timing.select(cohort())[1][:2]
        self.identity = {"plan": "v1"}
        self.journal = timing.Journal(self.folder, self.identity, self.clips, resume=False)

    def resume(self):
        return timing.Journal(self.folder, self.identity, self.clips, resume=True)

    def stop_after(self, count):
        guard = Mock(side_effect=[None] * count + [SystemExit("pressure")])
        with self.assertRaisesRegex(SystemExit, "pressure"):
            self.journal.collect(lambda *_: {"status": "no_recognition"}, guard, 0.25)

    def test_between_triples_resume_once_with_original_schedule(self):
        self.stop_after(3)
        saved = {f: f.read_bytes() for f in self.folder.iterdir()}
        journal = self.resume()
        requests = []

        def measure(clip, mode):
            requests.append((clip.id, mode))
            return {"status": "no_recognition"}

        journal.collect(measure, lambda: None, 0.5)
        self.assertEqual(requests, [(self.clips[1].id, m) for m in timing.order(1)])
        for path, content in saved.items():
            self.assertEqual(path.read_bytes(), content)
        report = self.resume().finish()
        self.assertEqual(report["sessions"], [{"ordinal": 0, "setup_s": 0.25}, {"ordinal": 3, "setup_s": 0.5}])
        self.assertEqual(report["outcomes"]["early"]["trials"], 2)
        self.assertEqual(json.loads((self.folder / "summary.json").read_bytes())["value"], report)
        with self.assertRaises(FileExistsError):
            journal.finish()
        with self.assertRaises(ValueError):
            self.resume()

    def test_no_fresh_run_over_existing_folder_or_interrupted_triple(self):
        self.stop_after(2)
        with self.assertRaisesRegex(ValueError, "verified session"):
            self.journal.collect(Mock(), Mock(), 0.2)
        with self.assertRaises(FileExistsError):
            timing.Journal(self.folder, self.identity, self.clips, resume=False)
        with self.assertRaisesRegex(ValueError, "complete triple"):
            self.resume()

    def test_dangling_start_refuses_resume_even_at_boundary(self):
        self.stop_after(3)
        start, _ = self.journal.paths(3)
        start.write_bytes(b"interrupted")
        with self.assertRaisesRegex(ValueError, "Unfinished request"):
            self.resume()

    def test_failure_preserved_and_terminal(self):
        with self.assertRaisesRegex(RuntimeError, "broken"):
            self.journal.collect(Mock(side_effect=RuntimeError("broken")), lambda: None, 0.1)
        _, result = self.journal.paths(0)
        row = json.loads(result.read_bytes())["value"]["row"]
        self.assertEqual(row, {"status": "error", "exception": "RuntimeError"})
        with self.assertRaisesRegex(ValueError, "failed request"):
            self.resume()

    def test_changed_runtime_and_panel_are_rejected(self):
        self.stop_after(3)
        with self.assertRaisesRegex(ValueError, "runtime or schedule"):
            timing.Journal(self.folder, {"plan": "v2"}, self.clips, resume=True)
        with self.assertRaisesRegex(ValueError, "runtime or schedule"):
            timing.Journal(self.folder, self.identity, self.clips[::-1], resume=True)

    def test_missing_and_modified_rows_are_rejected(self):
        self.stop_after(3)
        _, result = self.journal.paths(1)
        raw = result.read_bytes()
        result.write_bytes(raw.replace(b"no_recognition", b"candidate"))
        with self.assertRaisesRegex(ValueError, "Changed receipt"):
            self.resume()
        result.unlink()
        with self.assertRaisesRegex(ValueError, "missing receipt"):
            self.resume()

    def test_swapped_but_self_consistent_receipts_are_rejected(self):
        self.stop_after(3)
        first, second = (self.journal.paths(i)[1] for i in (0, 1))
        first.write_bytes(second.read_bytes())
        with self.assertRaisesRegex(ValueError, "Changed or failed request"):
            self.resume()
