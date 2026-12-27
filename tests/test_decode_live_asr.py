from __future__ import annotations

import os
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import decode_live_asr_metrics as metrics
import decode_live_asr_models as models
import decode_live_asr_panel as panel
import decode_live_asr_report as report
import decode_live_asr_study as study
from synthesis_focus_slot import Sample

from inkling_duplex.speech import RecognizedSpeech


def example():
    return {
        "id": "a" * 64,
        "team": "team_03",
        "kind": "main",
        "start": 0,
        "stop": 4 * panel.SR,
        "words": [("uh", 0, 2400), ("we", 3200, 5760), ("can't", 6400, 11200), ("stop", 12800, 17600)],
    }


def good(row):
    return RecognizedSpeech(
        " ".join(w for w, _, _ in row["words"]),
        tuple((w, a / panel.SR, b / panel.SR) for w, a, b in row["words"]),
    )


def timed(ms):
    return {"wall": ms, "ready": ms, "flush": ms, "tail": 0, "max_backlog": 0, "cpu": ms}


def record(ms, team="team_03", kind="main"):
    row = example()
    return {
        "id": row["id"],
        "team": team,
        "kind": kind,
        "ms": timed(ms),
        "counts": metrics.score(row, good(row)),
        "text_digest": "a" * 64,
        "output_digest": "b" * 64,
    }


class Panels(unittest.TestCase):
    def test_original_validation_and_test_are_never_selected(self):
        rows = [{"team": str(i), "speakers": {"A": str(i)}, "split": "train"} for i in range(20)]
        other = [{"speakers": {"B": "18"}}]
        rows.extend(
            [
                {"team": "validation", "speakers": {"C": "19"}, "split": "validation"},
                {"team": "t", "speakers": {"C": "hidden"}, "split": "test"},
            ]
        )
        with patch.object(panel, "read", side_effect=[rows, other]):
            groups = panel.split()
        left, right = [{s for r in groups[k] for s in r["speakers"].values()} for k in panel.SETS]
        self.assertFalse(left & right)
        self.assertTrue(all(r["split"] == "train" for rows in groups.values() for r in rows))
        self.assertFalse((left | right) & {"18", "19", "hidden"})
        self.assertEqual((len(left), len(right)), (8, 10))

    def test_registration_includes_only_wave_ids_and_counts(self):
        data = panel.read(panel.DATA)
        for stage, main, brief in [(study.DEV, 48, 16), (study.HELD, 99, 20)]:
            info = data["panels"][stage]
            self.assertEqual(info["clips"]["main"] + info["clips"]["long"], main)
            self.assertEqual(len(info["rows"]), main + brief)
            for r in info["rows"]:
                self.assertEqual(set(r), {"id", "kind", "meeting", "team", "start", "stop", "pcm"})
                if r["kind"] != "brief":
                    self.assertTrue(4 * panel.SR <= r["stop"] - r["start"] <= 10 * panel.SR)
            self.assertEqual(len({r["id"] for r in info["rows"]}), main + brief)

    def test_excludes_overlap_cross_talk_truncations_and_prior_intervals(self):
        m = {"meeting": "a", "team": "t", "samples": 90000}
        group = [(10000 + i * 15000, 25000 + i * 15000, "s", "ok") for i in range(4)]
        self.assertIsNotNone(panel.eligible(group, m, []))
        for last in ((54000, 70000, "s", "ok"), (55000, 70000, "z", "ok"), (55000, 70000, "s", "")):
            self.assertIsNone(panel.eligible(group[:-1] + [last], m, []))
        self.assertIsNone(panel.eligible(group, m, [(70000, 70001)]))
        self.assertIsNotNone(panel.eligible(group, m, [(70000 + panel.PAD, 75000)]))

    def test_sequences_keep_overlapping_longer_intervals(self):
        raw = [
            (0, 26000, "A", "one"),
            (300, 1500, "B", "no"),
            (28000, 30000, "A", "ok"),
            (35120, 40000, "A", "next"),
        ]
        self.assertEqual([len(g) for g in panel.sequences(raw)], [3, 1])

    def test_control_order_reversed_and_confirmation_requires_selection(self):
        cases = study.order(study.DEV)
        self.assertEqual([k for _, k in cases[:5]], [k for _, k in cases[:4:-1]])
        self.assertEqual({k for _, k in study.order(study.HELD, "feed")}, {"live", "default", "feed"})
        for wrong in (None, "live", "default"):
            with self.assertRaises(ValueError):
                study.order(study.HELD, wrong)


class Scoring(unittest.TestCase):
    def test_cluster_resampling_preserves_unequal_counts(self):
        values = np.array([1, 21, 10, 19, 25, 1, 8, 6])
        ids = np.array([2, 0, 1, 1, 1, 2, 1, 2])
        draws = np.random.default_rng(21).integers(3, size=(311, 3))
        expected = [np.percentile(np.concatenate([values[ids == t] for t in run]), [50, 95]) for run in draws]
        np.testing.assert_allclose(metrics.cluster_quantiles(values, ids, draws), expected)

    def test_normalization_retains_uttered_fillers_and_repetitions(self):
        self.assertEqual(
            metrics.tokens("Uh, we we CAN’T re-start 12."), ["uh", "we", "we", "cant", "restart", "12"]
        )
        data = metrics.score(example(), good(example()))
        self.assertEqual(
            [data[k] for k in ("edits", "short", "short_hits", "fillers", "filler_hits", "both")],
            [0, 2, 2, 1, 1, 4],
        )

    def test_missing_and_extra_words(self):
        row = example()
        hyp = RecognizedSpeech("we can't stop now", good(row).words[1:] + (("now", 1.2, 1.3),))
        c = metrics.score(row, hyp)
        self.assertEqual([c[k] for k in ("edits", "both", "short_hits", "filler_hits")], [2, 3, 1, 0])
        self.assertEqual(c["ref"], 4)
        self.assertEqual(c["hyp"], 4)

    def test_ambiguous_filler_has_no_free_time_match(self):
        row = example()
        row["words"].insert(1, ("uh", 2400, 3200))
        c = metrics.score(row, good(example()))
        self.assertEqual((c["ambiguous"], c["edits"], c["both"], c["filler_hits"]), (2, 1, 3, 0))

    def test_collar_is_inclusive_and_both_edges_required(self):
        row = example()
        ref = good(row)
        c = metrics.score(
            row,
            RecognizedSpeech(
                ref.text, (("uh", 0.08, 0.23), ("we", 0.28, 0.441), ("can't", 0.4, 0.4), ("stop", 0.8, 4.2))
            ),
        )
        self.assertEqual(c["both"], 1)
        self.assertEqual(c["invalid_intervals"], 2)

    def test_missing_timestamps_retain_text_without_credit(self):
        c = metrics.score(example(), RecognizedSpeech("uh we can't stop", ()))
        self.assertEqual((c["both"], c["edits"], c["missing_clock"]), (0, 0, 1))
        empty = metrics.score(example(), RecognizedSpeech("", ()))
        self.assertEqual((empty["both"], empty["edits"], empty["empty"]), (0, 4, 1))
        with self.assertRaises(ValueError):
            metrics.score(example(), RecognizedSpeech("changed", good(example()).words))

    def test_production_threads_are_an_independent_speed_control(self):
        def rows(ms):
            return [record(ms), record(ms, kind="brief")]

        r = metrics.compare({"live": rows(900), "default": rows(400), "moon": rows(310), "feed": rows(20)})
        self.assertEqual(r["selected"], "moon")
        self.assertTrue(r["gates"]["moon"]["screen"])
        self.assertFalse(r["gates"]["moon"]["default_speed"])
        self.assertTrue(r["gates"]["feed"]["default_speed"])

    def test_clip_level_pairing_and_team_signs(self):
        left = [record(1, str(i)) for i in range(5) for _ in range(2)]
        right = deepcopy(left)
        for r in right:
            r["counts"]["both"] -= 1
        pair = metrics.paired(left, right)
        self.assertEqual(pair["edge"]["delta"], -0.25)
        self.assertEqual(pair["edge"]["p"], 2 / 32)
        self.assertEqual(pair["edge"]["ci95"], [-0.25, -0.25])
        with self.assertRaises(ValueError):
            metrics.paired(left, right[::-1])

    def test_early_veto_and_brief_limit(self):
        left = [record(1000), record(1000, kind="brief")]
        right = [record(200), record(200, kind="brief")]
        right[0]["counts"]["filler_hits"] = 0
        self.assertIsNone(metrics.compare({"live": left, "default": left, "moon": right})["selected"])
        right[0]["counts"]["filler_hits"] = 1
        right[1]["counts"].update(edits=1, exact=0)
        gate = metrics.compare({"live": left, "default": left, "moon": right})["gates"]["moon"]
        self.assertTrue(gate["screen"])
        self.assertFalse(gate["general"])


class Recognizers(unittest.TestCase):
    def test_cropped_encoding_does_not_modify_shared_whisper_class(self):
        class Fake:
            def __init__(self, path, **kwargs):
                self.args = kwargs

            def transcribe(self, audio, **kwargs):
                return self.encode(np.zeros((80, 3000)))

            def encode(self, features):
                return features.shape[-1]

        modules = {
            "faster_whisper": SimpleNamespace(WhisperModel=Fake),
            "faster_whisper.utils": SimpleNamespace(_MODELS={"base.en": "release"}),
        }
        with patch.dict(sys.modules, modules), patch("adaptive_s2s.asr.cached_model_path", return_value="."):
            compact = models.compact_recognizer().asr._model
            for seconds, expected in ((0.5, 400), (4, 500), (4.01, 600), (10, 1100), (31, 3000)):
                self.assertEqual(compact.transcribe(np.empty(round(seconds * 16000))), expected)
            self.assertEqual(Fake("orig").transcribe([]), 3000)
            self.assertTrue(compact.args["local_files_only"])

    def fake(self, stream=True):
        model = object.__new__(models.Moonshine)
        model.paced = False
        model.stream = stream
        model.cached = None
        model.engine = MagicMock()
        return model

    def test_timed_stream_waits_for_last_chunk_and_flushes_once(self):
        model = self.fake()
        stream = model.engine.create_stream.return_value
        line = SimpleNamespace(
            text="Yes.", words=[SimpleNamespace(word="Yes.", start=0.01, end=0.04)], is_complete=True
        )
        stream.stop.return_value = SimpleNamespace(lines=[line])
        clock = [0]

        def push(*args, **kwargs):
            clock[0] += 36_000_000

        def close():
            clock[0] += 15_000_000

        stream.add_audio.side_effect = push
        stream.close.side_effect = close
        with patch.object(models, "perf_counter_ns", side_effect=lambda: clock[0]):
            result, ms = models.measure(model, np.zeros(1024))
        self.assertEqual(result.text, "Yes.")
        self.assertEqual(ms["tail"], 40)
        self.assertEqual(ms["flush"], 15)
        self.assertEqual(ms["ready"], 55)
        self.assertEqual(ms["wall"], 87)
        stream.start.assert_called_once()
        stream.stop.assert_called_once()
        stream.close.assert_called_once()

    def test_partial_frame_and_error_cleanup(self):
        model = self.fake()
        stream = model.engine.create_stream.return_value
        stream.stop.return_value = None
        with self.assertRaises(ValueError):
            models.measure(model, np.zeros(523))
        self.assertEqual([len(c.args[0]) for c in stream.add_audio.call_args_list], [512, 11])
        stream.close.assert_called_once()

    def test_cancel_discards_pending_words_without_an_end_of_turn_flush(self):
        model = self.fake()
        first, second = MagicMock(), MagicMock()
        model.engine.create_stream.side_effect = [first, second]
        turn = model.begin()
        turn.push(np.zeros(512, dtype=np.float32))
        turn.cancel()
        turn.cancel()
        first.stop.assert_not_called()
        first.close.assert_called_once()
        with self.assertRaises(RuntimeError):
            turn.finish()
        with self.assertRaises(RuntimeError):
            turn.push(np.zeros(1))
        second.stop.return_value = SimpleNamespace(lines=[])
        next_turn = model.begin()
        next_turn.push(np.zeros(512))
        self.assertEqual(next_turn.finish(), RecognizedSpeech("", ()))
        second.close.assert_called_once()

    def test_stream_releases_native_handle_on_failed_start_push_or_finish(self):
        for fail in ("start", "add_audio", "stop"):
            model = self.fake()
            stream = model.engine.create_stream.return_value
            getattr(stream, fail).side_effect = ValueError(fail)
            with self.assertRaisesRegex(ValueError, fail):
                models.measure(model, np.zeros(1024))
            stream.close.assert_called_once()

    def test_interim_text_cannot_be_used_as_a_final_answer(self):
        with self.assertRaisesRegex(ValueError, "final transcription"):
            models.final_speech(SimpleNamespace(lines=[SimpleNamespace(is_complete=False)]))

    def test_untimed_fallback_does_not_match_changed_audio(self):
        model = self.fake(False)
        calls = model.engine.transcribe_without_streaming
        calls.side_effect = [
            SimpleNamespace(lines=[SimpleNamespace(text=term, words=None, is_complete=True)])
            for term in ("yes", "no")
        ]
        audio = np.zeros(2000, dtype=np.float32)
        self.assertEqual(model.words(audio), [])
        audio[5] = 1
        self.assertEqual(model.transcribe(audio), "no")
        self.assertEqual(calls.call_count, 2)

    def test_untimed_fallback_never_repeats_decode(self):
        model = self.fake(False)
        model.engine.transcribe_without_streaming.return_value = SimpleNamespace(
            lines=[SimpleNamespace(text="yes", words=None, is_complete=True)]
        )
        result, _ = models.measure(model, np.zeros(2000))
        self.assertEqual(result, RecognizedSpeech("yes", ()))
        model.engine.transcribe_without_streaming.assert_called_once()


class GuardTests(unittest.TestCase):
    def test_mock_worker_keeps_words_off_disk(self):
        truth = example()
        audio = bytes(truth["stop"] * 2)
        fake = MagicMock()
        fake.words.return_value = list(good(truth).words)
        options = dict.fromkeys(study.THREAD_LIMITS, "1")
        options.update(
            {
                study.PREFIX + "PARENT": str(os.getppid()),
                "ONNX_PROVIDER": "CPUExecutionProvider",
                study.PREFIX + "ORIGIN": "1",
            }
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(study, "slot_end"),
            patch.object(os, "getpgrp", return_value=os.getpid()),
            patch.object(os, "getpriority", return_value=19),
            patch.dict(os.environ, options | {study.PREFIX + "RESULT": str(Path(temp) / "rows")}),
            patch.object(study, "block_rows", return_value=[truth | {"pcm": study.sha(audio)}]),
            patch.object(panel, "pcm", return_value=audio),
            patch.object(panel, "panel", return_value=[truth]),
            patch.object(models, "recognizer", return_value=fake),
        ):
            study.worker(study.DEV, 0, "live")
            path = Path(temp) / "rows"
            self.assertNotIn("can't", path.read_text())
            self.assertEqual(panel.read(path)["rows"][0]["counts"]["both"], 4)
            fake.close.assert_called_once()

    def test_final_report_can_be_rebuilt_and_rejects_new_result(self):
        def records(stage, block, arm):
            m = {"live": 880, "default": 455, "feed": 22, "moon": 152, "compact": 492}[arm]
            return (
                {"guard": {"arm": arm}, "warmup": {}, "peak": 1, "paced": []},
                [record(m, str(block)), record(m, str(block), "brief")],
            )

        spec = {
            k: {"main_words": 8, "brief_words": 8, "main_short": 4, "main_filled_pauses": 2}
            for k in panel.SETS
        }
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(panel, "ROOT", Path(temp)),
            patch.object(panel, "SEAL", Path(temp) / "seal"),
            patch.object(panel, "DATA", Path(temp) / "data"),
            patch.object(panel, "implementation", return_value={"a": "b"}),
            patch.object(study, "path_of", return_value=Path(temp) / "data"),
            patch.object(report, "load", side_effect=records),
            patch("builtins.print"),
        ):
            study.write_json(panel.DATA, {"panels": spec})
            study.write_json(panel.SEAL, {"a": "b"})
            report.publish(study.DEV, None)
            chosen = report.verify(study.DEV)["selected"]
            self.assertEqual(chosen, "moon")
            report.publish(study.HELD, chosen)
            self.assertEqual(report.verify(study.HELD)["selected"], chosen)
            path = panel.ROOT / (study.DEV + ".json")
            study.write_json(path, panel.read(path) | {"selected": "feed"})
            with self.assertRaises(ValueError):
                report.verify(study.HELD)

    def test_no_unverified_launch(self):
        with patch.dict(os.environ, {study.PREFIX + "PARENT": "unknown"}), self.assertRaises(SystemExit):
            study.worker("development", 0, "live")
        with (
            patch.dict(
                os.environ,
                {
                    study.PREFIX + "FROM": "2001-01-01T00:00:00Z",
                    study.PREFIX + "UNTIL": "2001-01-02T00:00:00Z",
                },
            ),
            self.assertRaises(SystemExit),
        ):
            study.slot_end()

    def test_pressure_memory_swap_deadline(self):
        state = Sample(0, 8.5, 2, 2000, 800)
        self.assertIsNone(study.stop_reason(state, 2000, 0, 30))
        self.assertEqual(study.stop_reason(state, 1999.99, 0, 30), "swap_growth")
        self.assertEqual(study.stop_reason(state, 2000, 0, 1), "deadline")
        self.assertEqual(study.stop_reason(state, 2000, 2020 * study.MIB, 3), "memory_cap")
        for s in (Sample(0, 8.49, 1, 0, 1000), Sample(0, 9, 4, 0, 1000), Sample(0, 9, 2, 0, 799)):
            self.assertTrue(study.stop_reason(s, 0, 0, 60))

    def test_duplicate_export_and_raw_transcript_rejected(self):
        log = {
            "start": "2001-01-01T00:00:00Z",
            "end": "2001-01-01T00:10:00Z",
            "elapsed_s": 32,
            "stage": study.DEV,
            "arm": "live",
            "block": 0,
            "pressure": 1,
            "status": 0,
            "stop": None,
            "sampled_peak_mib": 100,
            "supervisor_bytes": 100,
            "min_available_gib": 10,
            "min_swap_free_mib": 1200,
            "swap_growth_mib": 0,
            "sum_rss_bytes": 1000,
            "rss_at_peak_bytes": [1000],
        }
        data = {
            "warmup": {"launch_ms": 1, "warmup_ms": 5, "ready_ms": 6},
            "peak": 1000,
            "rows": [record(100)],
            "paced": [],
        }
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(panel, "SEAL", panel.PROTOCOL),
            patch.object(study, "block_rows", return_value=data["rows"]),
            patch.object(study, "path_of", return_value=Path(temp) / "private"),
        ):
            data["rows"][0]["text"] = "private"
            with self.assertRaises(ValueError):
                report.save(study.DEV, 0, "live", data, log)
            del data["rows"][0]["text"]
            report.save(study.DEV, 0, "live", data, log)
            with self.assertRaises(FileExistsError):
                report.save(study.DEV, 0, "live", data, log)
            meta, rows = report.load(study.DEV, 0, "live")
            self.assertEqual(rows, data["rows"])
            meta["guard"]["swap_growth_mib"] = 0.1
            with self.assertRaises(ValueError):
                report.check(study.DEV, 0, "live", meta, rows)
