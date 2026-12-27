from __future__ import annotations

import ast
import io
import json
import math
import os
import sys
import tarfile
import tempfile
import unittest
import zlib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import analysis, design, prepare, repair, run, sources


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.sample = SimpleNamespace(available=11, used=500, free=1070, pressure=1)
        self.stats = [6, 14]
        self.init = {
            "samples": 11, "pressure": 1, "min_free_mib": 900, "stable_s": 10,
            "initial_swapouts": 14, "swapouts": 14, "growth_mib": 0,
            "available_gib": 10.7, "launch_file_backed_gib": 5.5, "min_file_backed_gib": 5.5,
        }
        self.pre = SimpleNamespace(
            end=None, remaining=500, low=500, record=lambda: self.init,
            slot=SimpleNamespace(sample=lambda: self.sample, memory=SimpleNamespace(stats=None)),
        )

    def guard(self, preparing=False):
        return design.Guard(self.pre, lambda _: self.stats, preparing)

    def test_launch_stricter_than_running(self):
        g = self.guard()
        g.require()
        self.sample.available = 9
        self.stats[0] = 4.2
        g.checkpoint()
        with self.assertRaises(SystemExit):
            g.require()
        self.assertEqual(g.stopped, "launch_file_backed")

    def test_each_launch_must_have_headroom(self):
        g = self.guard()
        for i in range(1, 4):
            before = g.record()
            g.require()
            g.checkpoint()
            design.limits.check_sequence(before, g.record(), i)
        self.sample.available = 10.59
        with self.assertRaises(SystemExit):
            g.require()
        self.assertEqual(g.stopped, "launch_headroom")

    def test_no_fifth_process(self):
        g = self.guard()
        for _ in range(4):
            g.require()
        with self.assertRaises(RuntimeError):
            g.require()

    def test_no_growth_from_low(self):
        g = self.guard()
        g.require()
        self.sample.used = 492
        g.checkpoint()
        self.sample.used += 0.001
        self.assertEqual(g.observe(), "swap_growth")
        self.sample.used = 480
        self.assertEqual(g.observe(), "swap_growth")

    def test_swapouts_always_fail(self):
        g = self.guard()
        g.require()
        self.stats[1] += 1
        self.assertEqual(g.observe(), "swapouts")

    def test_preflight_and_memory_caps(self):
        for prep, cap in ((True, 400), (False, 2016)):
            g = self.guard(prep)
            g.require()
            g.checkpoint(cap * 2**20 - 1)
            self.assertEqual(g.observe(cap * 2**20), "memory_cap")
        for key, value in (("growth_mib", 0.001), ("available_gib", 10.59), ("stable_s", 9.999)):
            with patch.dict(self.init, {key: value}), self.assertRaises(ValueError):
                self.guard()

    def test_live_failure_reasons(self):
        for attr, value, reason in (
            ("available", 8.89, "headroom"), ("pressure", 2, "pressure"), ("free", 799.9, "free_swap"),
            ("used", float("nan"), "invalid_measurement"),
        ):
            g = self.guard()
            g.require()
            with patch.object(self.sample, attr, value):
                self.assertEqual(g.observe(), reason)
        g = self.guard()
        g.require()
        self.pre.remaining = 2.999
        self.assertEqual(g.observe(), "deadline")

    def test_wrong_slot_and_missing_clearance(self):
        class FakeTime(datetime):
            @classmethod
            def now(cls, tz):
                return cls(2026, 12, 27, 21, 50, tzinfo=UTC)

        start, end = design.SPEC["slots"]["slurp"]["native"]
        env = {design.KEY + "FROM": start, design.KEY + "UNTIL": end}
        with patch.object(design, "datetime", FakeTime), patch.dict(os.environ, env):
            self.assertEqual(design.slot("native", "slurp"), [start, end])
            for action, cohort in (("prepare", "slurp"), ("native", "commands"), ("fallback", "slurp")):
                with self.assertRaises(SystemExit):
                    design.slot(action, cohort)
            os.environ[design.KEY + "UNTIL"] = "2026-12-27T22:01:00Z"
            with self.assertRaises(SystemExit):
                design.slot("native", "slurp")

    def test_budget_and_locked_module(self):
        rows = [{"samples": 32000}] * 40
        self.assertEqual(design.worker_budget(rows, "native"), 127)
        self.assertEqual(design.worker_budget(rows, "fallback"), 187)
        self.assertEqual(run.MODULE, "decode_live_asr_gamma.empty.run")
        self.assertEqual(design.ORDER, ((0, "stock"), (0, "repair"), (1, "repair"), (1, "stock")))
        self.assertGreater(len(design.dependencies()), 20)
        for path in Path(__file__).parent.glob("*.py"):
            ast.parse(path.read_text())
        self.assertFalse("numpy" in sys.modules or "torch" in sys.modules)


class SourceTest(unittest.TestCase):
    def test_requires_original_license_entry(self):
        file = "1-100032-A-0.wav"
        self.assertEqual(sources.credit(file, "text [1-100032-A.ogg]"), "1-100032-A.ogg")
        self.assertEqual(sources.credit(file, "[1-100032-A-0.ogg]"), "1-100032-A-0.ogg")
        with self.assertRaises(ValueError):
            sources.credit(file, "[1-100032-B.ogg]")

    def test_reject_unbounded_and_redirected_requests(self):
        with self.assertRaises(ValueError):
            sources.Fetch("commands").get("bad", "/", "x", 10000001)
        valid = {"Content-Range": "bytes 1-20/90", "Content-Length": "20"}
        design.source.validate_range(206, valid, 1, 20, 90)
        for status, headers in (
            (200, valid), (302, valid), (206, valid | {"Content-Encoding": "gzip"}),
            (206, valid | {"Content-Range": "bytes 0-19/90"}), (206, valid | {"Content-Length": "22"}),
        ):
            with self.assertRaises(ValueError):
                design.source.validate_range(status, headers, 1, 20, 90)

    def test_flac_header_and_incomplete_last_entry(self):
        def header(rate, channels, samples):
            word = (rate << 44) + ((channels - 1) << 41) + (15 << 36) + samples
            return b"fLaC\x80\x00\x00\x22" + bytes(10) + word.to_bytes(8, "big") + bytes(16)

        raw = header(16000, 1, 8000)
        self.assertEqual(sources.flac_size(raw), [8000, 16000])
        self.assertIsNone(sources.flac_size(header(16000, 2, 9000)))
        self.assertIsNone(sources.flac_size(header(16000, 1, 80001)))
        self.assertIsNone(sources.flac_size(raw[:-1]))
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w") as f:
            for name in ("333-headset", "334", "335"):
                info = tarfile.TarInfo(f"slurp_real/audio-{name}.flac")
                info.size = len(raw)
                f.addfile(info, io.BytesIO(raw))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prefix"
            path.write_bytes(zlib.compress(stream.getvalue()[:2577], wbits=31))
            self.assertEqual(set(sources.archive_files(path, path.with_suffix(".tar"))), {"audio-334.flac"})

    def test_train_filter_ignores_asr_error_and_quality(self):
        rows = [
            {"slurp_id": i, "sentence": text, "intent": intent,
             "recordings": [{"file": str(i), "status": "rejected", "wer": 1.0}]}
            for i, (text, intent) in enumerate((
                ("Could you open it?", "home"), ("Stop.", "home"), ("Add two", "qa_maths"),
                ("open 7", "home"), ("yes", "home"),
            ))
        ]
        with tempfile.TemporaryDirectory() as folder:
            train, meta = Path(folder) / "train", Path(folder) / "metadata"
            train.write_text("\n".join(json.dumps(r) for r in rows))
            design.source.freeze(meta, {
                str(i): {"recordings": {str(i): {"usrid": "FO-77" if i else "UNK-77", "recid": i}}}
                for i in range(5)
            })
            chosen = sources.slurp_eligible(train, meta, set("0123"))
        self.assertEqual([(r["kind"], r["speaker"]) for r in chosen], [("regular", "77"), ("brief", "77")])

    @staticmethod
    def mock_rows():
        return [
            {"file": f"{i}-{kind}", "speaker": str(i), "prompt": f"{i}-{kind}",
             "recording": f"{i}-{kind}", "ref": f"{i} {kind}", "kind": kind}
            for i in range(32) for kind in ("brief", "regular")
        ]

    def test_exact_32_speakers_and_no_leak(self):
        rows = self.mock_rows()
        a = sources.slurp_select(rows)
        self.assertEqual(sources.slurp_select(rows[::-1]), a)
        self.assertEqual(Counter((r["kind"], r["block"]) for r in a), {
            (k, b): 16 for b in [0, 1] for k in ["brief", "regular"]
        })
        self.assertEqual(len({(r["block"], r["speaker"]) for r in a}), 32)
        with self.assertRaises(ValueError):
            sources.slurp_select(rows[1:])
        with self.assertRaises(ValueError):
            sources.slurp_select(rows[:-1] + [rows[-1] | {"ref": rows[1]["ref"]}])

    def test_shared_and_unshared_speakers_remain_balanced(self):
        rows = self.mock_rows()
        for index in range(1, 28, 2):
            rows[index]["speaker"] = str(index + 100)
        chosen = sources.slurp_select(rows)
        self.assertEqual(len({r["speaker"] for r in chosen}), 46)
        self.assertEqual(len({(r["speaker"], r["block"]) for r in chosen}), 46)
        self.assertEqual(set(Counter((r["kind"], r["block"]) for r in chosen).values()), {16})

    def test_no_repeated_transfer_speakers(self):
        rows = [
            {"path": word + "/" + str(i), "ref": word, "speaker": str(i)}
            for word in sources.WORDS for i in range(72)
        ]
        chosen = sources.command_select(rows)
        self.assertEqual(len({r["speaker"] for r in chosen}), 64)
        self.assertEqual(Counter((r["ref"], r["block"]) for r in chosen), {
            (w, b): 4 for b in [0, 1] for w in sources.WORDS
        })
        with self.assertRaises(ValueError):
            sources.command_select([r for r in rows if r["ref"] != "go"])

    def test_member_checksum_protection(self):
        data = b"synthetic" * 15
        encoded = zlib.compress(data, wbits=-15)
        row = {"path": "sample", "method": 8, "raw": len(data), "crc": zlib.crc32(data), "size": len(encoded)}
        local = design.source.LOCAL.pack(b"PK\x03\x04", 20, 0, 8, 0, 0, 0, 0, 0, 6, 0)
        blob = local + b"sample" + encoded
        self.assertEqual(sources.extract(blob, row), data)
        for key, value in (("path", "else"), ("raw", 10), ("crc", 0), ("size", len(encoded) + 1)):
            with self.assertRaises(ValueError):
                sources.extract(blob, row | {key: value})

    def test_preparation_rejects_control_leaks(self):
        chosen = sources.slurp_select(self.mock_rows())
        for k, n in (("noise", 2), ("silence", 2), ("environment", 4)):
            chosen.extend({"file": f"{k}{i}", "kind": k, "ref": "", "block": i % 2} for i in range(2 * n))
        for i, row in enumerate(chosen):
            row.update(id=sources.rank(row["file"]), pcm=str(i), samples=32000)
        self.assertEqual(prepare.validate("slurp", chosen)["speakers"], 32)
        with patch.dict(chosen[0], {"pcm": chosen[1]["pcm"]}), self.assertRaises(ValueError):
            prepare.validate("slurp", chosen)
        with patch.dict(chosen[-1], {"ref": "phantom"}), self.assertRaises(ValueError):
            prepare.validate("slurp", chosen)


class DecodeTest(unittest.TestCase):
    def test_vad_mask_and_padding(self):
        scores = [0.1] * 8 + [0.7, 0.6, 0.6, 0.5] + [0.1] * 6
        result = repair.bounds(scores, 18 * 512)
        self.assertEqual(result, (2048, 8192, 1536))
        self.assertEqual((result[1] + result[2] - result[0]) % 2560, 0)
        for values in ([0.8] * 3, [0.65] * 8, [0.8, 0.8, 0, 0.9, 0.93], [0] * 5):
            self.assertIsNone(repair.bounds(values, 512 * len(values)))
        self.assertEqual(repair.bounds([1] * 4, 1999), (0, 1999, 561))
        for values, n in (([math.nan], 512), ([-0.1], 512), ([0.8], 513), ([], 0), ([], 96001)):
            with self.assertRaises(ValueError):
                repair.bounds(values, n)

    def turn(self, initial, enabled=True):
        class Stream:
            def update_transcription(self, flag):
                return SimpleNamespace(lines=[SimpleNamespace(text=initial if flag else "partial", is_complete=flag)])

        stream = Stream()
        base = Mock(_stream=stream)
        base.finish.side_effect = lambda: stream.update_transcription(True).lines[0]
        backend = Mock()
        backend.begin.return_value = base
        decoder = repair.Decoder(backend, object() if enabled else None, str)
        turn = decoder.begin()
        stream.update_transcription(False)
        turn.push([0, 1, 2])
        return turn, base

    def test_nonempty_and_control_never_use_voice_or_retry(self):
        for initial, enabled in (("a  word", True), ("", False)):
            turn, base = self.turn(initial, enabled)
            with patch.object(repair, "speech_slice") as gate, patch.object(repair, "final_once") as retry:
                result = turn.finish()
                gate.assert_not_called()
                retry.assert_not_called()
            self.assertEqual(result.text, initial)
            self.assertTrue(turn.record["partial_text"])
            self.assertEqual(turn.record["complete_lines"], 1)
            self.assertEqual(turn.record["original"], " ".join(initial.split()))
            turn.cancel()
            self.assertFalse(turn.frames)
            base.cancel.assert_called_once()

    def test_blank_silent_turn_declines(self):
        turn, _ = self.turn(" ")
        with patch.object(repair, "speech_slice", return_value=(None, None)), patch.object(repair, "final_once") as retry:
            self.assertEqual(turn.finish().text, " ")
            retry.assert_not_called()
        self.assertEqual(turn.record["route"], "no_voice")

    def test_only_one_fresh_turn_even_if_still_empty(self):
        for output in ("recovered", ""):
            turn, _ = self.turn("")
            with (
                patch.object(repair, "speech_slice", return_value=([1], (0, 1, 0))),
                patch.object(repair, "final_once", return_value=SimpleNamespace(text=output)) as retry,
            ):
                self.assertEqual(turn.finish().text, output)
                retry.assert_called_once()
                self.assertEqual(turn.record["route"], "retry_text" if output else "retry_blank")

    def test_fresh_stream_always_closes_without_partial(self):
        for error in (True, False):
            stream = Mock()
            engine = Mock()
            engine.create_stream.return_value = stream
            if error:
                stream.stop.side_effect = ValueError("not complete")
            with patch.dict(sys.modules, {"decode_live_asr_models": SimpleNamespace(final_speech=str)}):
                if error:
                    with self.assertRaises(ValueError):
                        repair.final_once(engine, Mock())
                else:
                    repair.final_once(engine, Mock())
            engine.create_stream.assert_called_once_with(update_interval=30.0)
            stream.start.assert_called_once()
            stream.add_audio.assert_called_once()
            stream.stop.assert_called_once()
            stream.close.assert_called_once()


class GateTest(unittest.TestCase):
    @staticmethod
    def row(blank=False, corrected=False):
        return {
            "decoder": {
                "original": "" if blank else "yes", "blank": blank, "final_lines": 1, "complete_lines": 1,
                "route": "retry_text" if corrected else "original",
            },
            "score": {"edits": int(blank and not corrected), "hyp": int(not blank or corrected)},
            "raw_score": {"hyp": int(not blank or corrected)},
            "ms": {"ready": 150, "callback": 0.001, "cpu": 40},
            "status": "empty" if blank and not corrected else "ok", "error": None,
            "frames": 32, "accepted": 32, "samples": 16000, "consumed": 16000, "raw_text_digest": "yes",
            "native_digest": "ok", "output_digest": "ok", "fallback": 0,
        }

    def pairs(self):
        return [
            ({"ref": "yes" if i < 8 else "", "kind": "brief", "speaker": i},
             self.row(i < 3 or i == 8), self.row(i < 3 or i == 8, i < 2))
            for i in range(9)
        ]

    def test_benefit_and_opportunity_independent(self):
        pairs = self.pairs()
        self.assertTrue(analysis.evaluate(pairs, "native")["qualifies"])
        self.assertEqual(analysis.evaluate(pairs[1:], "native")["state"], "inconclusive_opportunity")
        pairs[1][0]["speaker"] = 0
        self.assertFalse(analysis.evaluate(pairs, "native")["qualifies"])

    def test_false_alarm_digest_latency_and_drop_overrule(self):
        for key, value in (
            ("consumed", 15500), ("native_digest", "changed"), ("status", "timeout"), ("raw_text_digest", "new"),
        ):
            pairs = self.pairs()
            pairs[4][2][key] = value
            self.assertFalse(analysis.evaluate(pairs, "native")["qualifies"])
        for key, value in (("callback", 33), ("cpu", 1000), ("ready", 1600)):
            pairs = self.pairs()
            pairs[5][2]["ms"][key] = value
            self.assertFalse(analysis.evaluate(pairs, "native")["qualifies"])
        pairs = self.pairs()
        pairs[-1][2]["raw_score"]["hyp"] = 1
        self.assertFalse(analysis.evaluate(pairs, "native")["qualifies"])

    def test_fallback_savings_are_required(self):
        pairs = self.pairs()
        self.assertFalse(analysis.evaluate(pairs, "fallback")["qualifies"])
        for _, row, _ in pairs[:2]:
            row["fallback"] = 1
        self.assertTrue(analysis.evaluate(pairs, "fallback")["qualifies"])
        pairs[2][2]["score"]["edits"] = 9
        self.assertFalse(analysis.evaluate(pairs, "fallback")["qualifies"])

    def test_new_phantom_is_not_offset_by_recovered_words(self):
        pairs = self.pairs()
        pairs[-1][2]["score"]["hyp"] = 1
        changes = analysis.transitions(pairs)
        self.assertEqual(changes["new_negative_output"], 1)
        self.assertEqual(changes["fewer_edits"], 2)
        self.assertEqual(changes["native_status"]["empty->ok"], 2)
        self.assertFalse(analysis.evaluate(pairs, "native")["qualifies"])
