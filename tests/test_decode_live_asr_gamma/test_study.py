from __future__ import annotations

import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import decode_live_asr_panel as panel
from decode_live_asr_gamma import design as d
from decode_live_asr_gamma import observe, pipeline, receipts, report, study
from spoken_reasoning import write_json

from inkling_duplex.speech import RecognizedSpeech


def utterance(i):
    kind = ("main", "main", "brief", "brief", "long", "long")[i]
    n = {"main": 64000, "brief": 16000, "long": 98000}[kind]
    terms = (
        [("yes", 3500, n - panel.PAD)]
        if kind == "brief"
        else [
            ("uh", panel.PAD, 4700),
            ("we", 5350, 9100),
            ("can", 9500, 14500),
            ("stop", 16800, n - panel.PAD),
        ]
    )
    return {
        "id": f"{i:064x}",
        "team": "team" + str(i % 2),
        "kind": kind,
        "start": 0,
        "stop": n,
        "words": terms,
    }


def trial(phase, arm, truth, paced=False):
    final = RecognizedSpeech(
        " ".join(t for t, a, b in truth["words"]),
        tuple((t, a / 16000, b / 16000) for t, a, b in truth["words"]) if arm != "text_only" else (),
    )
    status = "ok" if arm in d.CLOCKS else "text_only" if arm == "text_only" else "control"
    n = truth["stop"]
    latency = {"live": 1050, "default": 420, "text_only": 84, "gamma_text": 156, "gamma_native": 175}[arm]
    stream = arm not in d.CONTROLS
    flush = latency - 2 * stream
    active = flush + 31 * stream
    align = 14 * stream
    wall = (n / 16 + latency) if paced else active + int(stream)
    times = {
        "ready": latency,
        "flush": flush,
        "tail": 2 * stream,
        "wall": wall,
        "max_backlog": 8 * stream,
        "cpu": active,
    }
    costs = {
        "begin": int(stream),
        "push": 30 * stream,
        "frames": ((n + 511) // 512) * stream,
        "slow_frames": 0,
        "slowest_push": int(stream),
        "native_intervals": len(final.words) if arm == "gamma_native" else 0,
        "service": active,
        "text_ready": latency - align,
        "alignment": align,
        "paced": paced,
    }
    return observe.diagnostics_for(phase, arm, truth, pipeline.Final(final, status), times, costs)


def example(phase, block, arm):
    guard = {
        "arm": arm,
        "block": block,
        "stage": phase,
        "start": "2026-12-27T00:00:00Z",
        "end": "2026-12-27T00:20:00Z",
        "elapsed_s": 35.0,
        "pressure": 1,
        "min_available_gib": 10.0,
        "min_swap_free_mib": 1100,
        "swap_growth_mib": 0,
        "supervisor_bytes": 100,
        "sampled_peak_mib": 10.0,
        "sum_rss_bytes": 500,
        "rss_at_peak_bytes": [500],
        "status": 0,
        "stop": None,
    }
    source = [utterance(i) for i in range(block, 6, 2)]
    rows = [trial(phase, arm, r, phase != d.DEV and arm in d.CLOCKS) for r in source]
    paced = []
    if phase == d.DEV and arm in d.CLOCKS:
        for r in source:
            if r["kind"] != "brief":
                x = trial(phase, arm, r, True)
                paced.append(
                    {
                        "id": x["id"],
                        "costs": x["costs"],
                        "ms": x["ms"],
                        "same_text": True,
                        "same_output": True,
                    }
                )
    return {
        "rows": rows,
        "peak": 500,
        "process_cpu_ms": 6800,
        "paced": paced,
        "warmup": {"ready_ms": 45.0, "warmup_ms": 15.0, "launch_ms": 30.0, "ready_cpu_ms": 120.0},
    }, guard


def controls():
    return {a: [r for b in (0, 1) for r in example(d.DEV, b, a)[0]["rows"]] for a in d.ARMS}


class ReceiptTests(unittest.TestCase):
    def test_timing_excludes_neither_the_actual_stream_nor_queued_work(self):
        trial_row = trial(d.HELD, "gamma_native", utterance(0), True)
        receipts.check_time(trial_row, 64000, paced=True, stream=True)
        for section, k in (
            ("ms", "wall"),
            ("ms", "tail"),
            ("costs", "text_ready"),
            ("costs", "push"),
            ("costs", "frames"),
        ):
            bad = deepcopy(trial_row)
            bad[section][k] -= 1
            with self.assertRaises(ValueError):
                receipts.check_time(bad, 64000, paced=True, stream=True)
        with self.assertRaises(ValueError):
            receipts.check_time(trial_row, 64000, paced=False, stream=True)

    def test_clock_failure_keeps_reference_denominator_and_exact_text(self):
        row = utterance(0)
        observation = trial(d.DEV, "gamma_text", row)
        missed = pipeline.Final(RecognizedSpeech("uh we can stop", ()), "no_path")
        record = observe.diagnostics_for(
            d.DEV, "gamma_text", row, missed, observation["ms"], observation["costs"]
        )
        receipts.check_row(record, row, d.DEV, "gamma_text")
        self.assertEqual(record["counts"]["both"], 0)
        self.assertEqual(record["counts"]["edits"], 0)
        self.assertEqual(record["counts"]["missing_clock"], 1)
        self.assertEqual(record["text_digest"], observation["text_digest"])
        score = report.summarize([record, observation])
        self.assertEqual(score["counts"]["ref"], 8)
        self.assertEqual(score["rates"]["edge"], 0.5)
        self.assertEqual(score["rates"]["clock_given_match"], 0.5)
        self.assertEqual(score["status"], {"ok": 1, "no_path": 1})
        self.assertEqual(score["ms"]["final_from_lexical_end"]["median"], 316)
        with self.assertRaises(ValueError):
            receipts.check_row(record | {"status": "ok"}, row, d.DEV, "gamma_text")

    def test_row_rejects_transcript_fields_or_duplicate_edits(self):
        row = utterance(0)
        result = trial(d.DEV, "gamma_native", row)
        for changes in (
            {"text": "raw"},
            {"counts": result["counts"] | {"edits": 3}},
            {"character_both": 5},
            {"edits": result["edits"] | {"unexpected": 0}},
        ):
            with self.assertRaises(ValueError):
                receipts.check_row(result | changes, row, d.DEV, "gamma_native")

    def test_worker_refuses_unguarded_execution_and_prior_failure(self):
        with patch.dict(os.environ, {study.first.PREFIX + "PARENT": "none"}), self.assertRaises(SystemExit):
            observe.worker(d.DEV, 0, "live")
        with patch.object(report, "verify", return_value={"selected": None}):
            for phase in (d.HELD, d.EXTERNAL):
                with self.assertRaises(ValueError):
                    report.prior_choice(phase)
        with self.assertRaises(ValueError):
            d.order(d.HELD, "text_only")

    def test_short_slot_refuses_to_start_a_paced_block(self):
        guard = MagicMock(remaining=32)
        with (
            patch.object(d, "receipt", return_value=Path("/path/does/not/exist")),
            patch.object(d, "block_rows", return_value=[utterance(0)] * 8),
            patch.object(study, "supervise") as launch,
            self.assertRaises(SystemExit),
        ):
            study.run_block(d.HELD, 0, "gamma_text", guard)
        launch.assert_not_called()

    def test_paced_parity_and_eligibility_precede_latency(self):
        cases = controls()
        logs = [
            example(d.DEV, 0, a)[1]
            | {"worker_peak_bytes": 500, "process_cpu_ms": 5000, "ready_ms": 45, "ready_cpu_ms": 120}
            for a in d.ARMS
        ]
        result = report.compare(cases, logs, [])
        self.assertEqual(result["selected"], "gamma_text")
        self.assertNotIn("text_only", result["gates"])
        result = report.compare(cases, logs, [{"arm": "gamma_text", "same_output": False}])
        self.assertEqual(result["selected"], "gamma_native")
        for arm in d.CLOCKS:
            cases[arm][0]["counts"]["filler_hits"] = 0
        self.assertIsNone(report.compare(cases, logs, [])["selected"])


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for obj, attr, val in [
            (d, "DIR", root),
            (d, "SEAL", root / "implementation.json"),
            (d.exposure, "OUT", root / "exposure.json"),
            (d.hcrc, "DATA", root / "external_inputs.json"),
            (panel, "DATA", root / "inputs.json"),
        ]:
            stack.enter_context(patch.object(obj, attr, val))
        stack.enter_context(patch.object(d, "confirm"))
        stack.enter_context(
            patch.object(
                report,
                "prior_records",
                side_effect=lambda k: controls()["gamma_native" if k == "feed" else k],
            )
        )
        rows = [utterance(i) for i in range(6)]
        sample = {"main_words": 16, "main_filled_pauses": 4, "main_short": 4, "brief_words": 2, "rows": rows}
        write_json(panel.DATA, {"panels": dict.fromkeys(panel.SETS, sample)})
        write_json(
            d.hcrc.DATA,
            {
                "main": {"words": 16, "primary_fillers": 4, "short": 4, "local_fillers": 0},
                "brief": {"words": 2},
                "rows": rows,
            },
        )
        write_json(d.SEAL, {"hash": "fake"})
        write_json(d.exposure.OUT, {"exposure": "test"})

    def test_chained_receipts_cannot_reselect_or_discard_an_observation(self):
        with patch("builtins.print"):
            for phase in d.PHASES:
                chosen = report.prior_choice(phase)
                for block, arm in d.order(phase, chosen):
                    payload, guard = example(phase, block, arm)
                    d.receipt(phase, block, arm).parent.mkdir(exist_ok=True, parents=True)
                    receipts.save(phase, block, arm, payload, guard)
                    with self.assertRaises(FileExistsError):
                        receipts.save(phase, block, arm, payload, guard)
                report.publish(phase, chosen)
                result = panel.read(d.result(phase))
                self.assertEqual(result["selected"], "gamma_text")
                self.assertEqual(result["paired_digests"]["controls"]["same_output"], 6)
            selected = d.result(d.DEV)
            keep = selected.read_bytes()
            write_json(selected, panel.read(selected) | {"selected": "gamma_native"})
            with self.assertRaises(ValueError):
                report.verify(d.EXTERNAL)
            selected.write_bytes(keep)
            one = d.receipt(d.HELD, 1, "gamma_text")
            one.write_text("\n".join(one.read_text().splitlines()[:-1]))
            with self.assertRaises(ValueError):
                report.verify(d.EXTERNAL)
