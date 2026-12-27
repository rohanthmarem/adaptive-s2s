import hashlib
import json
import random
import sys
import unittest
import wave
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from reasoning_gap_data import ACTIONS, CLOCK
from reasoning_gap_fusion import rule, search_rule
from reasoning_gap_model import ARMS, WEIGHTS
from reasoning_gap_reference import BACKCHANNEL, HANDOVER, RESUME, Reference, union
from reasoning_gap_smart_ami import (
    SPEC,
    Source,
    block_path,
    forecast,
    header,
    indices,
    infer,
    pcm32,
    persist,
    prefix,
    recover,
    restore,
    validate_audio,
)
from reasoning_gap_smart_ami_score import (
    CURVES,
    NOMINAL,
    criterion,
    crosscheck,
    evaluate,
    join,
    ledger,
    point,
    policies,
    schedule,
    score,
    worker,
)
from reasoning_gap_smart_live import PACKET, SmartRule
from reasoning_gap_trigger import track


def corpus(path, vad, channels=1):
    size = len(vad) * PACKET
    x = np.arange(size + 17, dtype=np.int16)
    samples = x if channels == 1 else np.column_stack((x, x // 4))
    with wave.open(str(path), "wb") as output:
        output.setframerate(16000)
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.writeframes(samples.tobytes())
    row = SimpleNamespace(meeting="unit", samples=size + 17, count=len(vad), audio=path)
    return Source(row, "vad", hashlib.sha256(samples[:size]).hexdigest(), "features")


def records(source, p, probability=0.95, cost_ms=20):
    events, _, _ = track(p)
    rule = SmartRule.load()
    model = SimpleNamespace(probability=lambda _: probability)
    rows = []
    with wave.open(str(source.row.audio), "rb") as stream:
        validate_audio(stream, source)
        for event in events:
            row = infer(event, prefix(stream, event), model, rule)
            row[-2:] = [cost_ms * 1_000_000, 0]
            rows.append(row)
    return events, rows


def annotation():
    gaps = union(
        [
            (320000, 1024000),
            (1280000, 3000000),
            (3200000, 3840000),
            (3900000, 4200000),
            (4300000, 6400000),
        ]
    )
    speech = union(
        [
            (80000, 320000),
            (1024000, 1280000),
            (3000000, 3200000),
            (3840000, 3900000),
            (4200000, 4300000),
            (6400000, 6700000),
        ]
    )
    mask = np.array([True, False, False, True, False])
    return Reference(
        gaps,
        np.array([RESUME, HANDOVER, BACKCHANNEL, RESUME, HANDOVER]),
        mask,
        mask,
        ~mask,
        speech,
        union([]),
        union([]),
        Counter(),
    )


class AmiInputs(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base = Path(work.name)
        self.p = np.asarray(([1] * 5 + [0] * 19) * 4, dtype=np.float32)
        self.source = corpus(self.base / "unit.wav", self.p, 2)

    def test_resumed_forecast_never_repeats_valid_work_or_opens_labels(self):
        events, limits, _ = track(self.p)
        data = {"stops": np.array([e.stop for e in events]), "limits": np.array(limits)}
        self.source.row.team = "unit"
        folder = self.base / "cache"
        lock = self.base / "seal.json"
        predictions = []

        def fake_predict(x):
            predictions.append(len(x))
            return 0.95

        source = SimpleNamespace(
            row=self.source.row,
            vad="vad",
            pcm=self.source.pcm,
            features="features",
            clock=lambda: (self.p, events, data),
        )
        package = SimpleNamespace(
            LocalSmart=lambda: SimpleNamespace(probability=fake_predict)
        )
        with (
            patch.dict(sys.modules, {"reasoning_gap_external_smart": package}),
            patch.dict(SPEC["inputs"], {"candidates": 4, "meetings": 1}),
            patch("reasoning_gap_smart_ami.provenance", return_value={"frozen": 1}),
            patch("reasoning_gap_smart_ami.checked"),
            patch("reasoning_gap_smart_ami.sources", return_value=[source]),
            patch("reasoning_gap_smart_ami.BATCH", 2),
            patch("reasoning_gap_smart_ami.CACHE", folder),
            patch("reasoning_gap_smart_ami.LOCK", lock),
            patch("reasoning_gap_smart_ami_score.reference") as labels,
            patch("builtins.print"),
        ):
            with patch("reasoning_gap_smart_ami.time.time", side_effect=[1, 1, 100]):
                self.assertFalse(forecast(100))
            self.assertFalse(lock.exists())
            self.assertEqual(len(predictions), 2)
            self.assertTrue(forecast(float("inf")))
            before = lock.read_bytes()
            self.assertEqual(len(predictions), 4)
            self.assertTrue(forecast(float("inf")))
            self.assertEqual(lock.read_bytes(), before)
            self.assertEqual(len(predictions), 4)
            with (
                patch(
                    "reasoning_gap_smart_ami_score.committed",
                    return_value=json.loads(before),
                ),
                patch(
                    "reasoning_gap_smart_ami_score.provenance",
                    return_value={"frozen": 1},
                ),
                patch("reasoning_gap_smart_ami_score.sources", return_value=[source]),
                patch("reasoning_gap_smart_ami_score.CACHE", folder),
            ):
                snapshot, _, telemetry = join()
            self.assertEqual(snapshot["triggers"], telemetry["submitted"])
            labels.assert_not_called()

    def test_only_complete_packets_and_mono_prefix(self):
        with wave.open(str(self.source.row.audio), "rb") as f:
            validate_audio(f, self.source)
            first = track(self.p)[0][0]
            samples = prefix(f, first)
        self.assertEqual(len(samples), 12 * PACKET)
        for index in (1, 7, 509, 12 * PACKET - 1):
            self.assertEqual(samples[index], (index + index // 4) / 65536)
        self.assertEqual(pcm32(b"\x00\x80", 1).item(), -1.0)
        with (
            wave.open(str(self.source.row.audio), "rb") as f,
            self.assertRaisesRegex(ValueError, "Different audio"),
        ):
            validate_audio(f, Source(self.source.row, "vad", "wrong", "features"))

    def test_checkpoint_round_trip_and_corruption(self):
        events, rows = records(self.source, self.p)
        identity = header("test", self.source, 0)
        path = block_path(self.base, self.source, 0)
        rule = SmartRule.load()
        persist(path, identity, rows)
        self.assertEqual(restore(self.base, "test", self.source, events, rule)[0], rows)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            recover(path, header("changed", self.source, 0), events, rule)
        with self.assertRaisesRegex(ValueError, "prefix"):
            recover(path, identity, events[::-1], rule)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            recover(path, identity, events[:-1], rule)
        payload = json.loads(path.read_bytes())
        payload["records"][0][5] = 94
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            recover(path, identity, events, rule)

    def test_incomplete_checkpoint_chain_resumes_at_first_missing_batch(self):
        events, rows = records(self.source, self.p)
        with patch("reasoning_gap_smart_ami.BATCH", 2):
            chunks = list(indices(events))
            self.assertEqual([i for i, _ in chunks], [0, 2])
            for index, (offset, group) in enumerate(chunks):
                path = block_path(self.base, self.source, offset)
                persist(
                    path,
                    header("test", self.source, offset),
                    rows[offset : offset + len(group)],
                )
                if index == 0:
                    with self.assertRaises(FileNotFoundError):
                        restore(
                            self.base, "test", self.source, events, SmartRule.load()
                        )
            recovered, files = restore(
                self.base, "test", self.source, events, SmartRule.load()
            )
            self.assertEqual(recovered, rows)
            self.assertEqual(len(files), 2)

    def test_mismatched_lock_prevents_references(self):
        with (
            patch(
                "reasoning_gap_smart_ami_score.committed",
                return_value={"provenance": "old"},
            ),
            patch("reasoning_gap_smart_ami_score.provenance", return_value="new"),
            patch("reasoning_gap_smart_ami_score.sources") as source,
            self.assertRaisesRegex(ValueError, "Changed forecast"),
        ):
            join()
        source.assert_not_called()

    def test_callback_rejects_wrong_pcm_prefix(self):
        _, rows = records(self.source, self.p)
        rows[0][3] = "0" * 64
        with self.assertRaisesRegex(ValueError, "prefix differs"):
            worker(self.source, self.p, rows)

    def test_worker_ceil_timeout_and_eof(self):
        for cost, delay, status in (
            (1, 8, "smart"),
            (32, 8, "smart"),
            (33, 9, "smart"),
            (128, 11, "smart"),
            (129, 19, "timeout"),
        ):
            events, rows = records(self.source, self.p, 0.9999, cost)
            actual, telemetry = worker(self.source, self.p, rows)
            self.assertEqual(rows[0][5], 7)
            self.assertEqual(
                actual, [(e.stop * CLOCK, (e.stop + delay) * CLOCK) for e in events]
            )
            self.assertEqual(telemetry[status], 4)
        truncated = np.asarray([1] * 4 + [0] * 7, dtype=np.float32)
        source = corpus(self.base / "partial.wav", truncated)
        _, rows = records(source, truncated, 0.9999)
        actual, telemetry = worker(source, truncated, rows)
        self.assertEqual(actual, [])
        self.assertEqual(telemetry["pending"], 1)

    def test_resume_before_callback_and_no_retry_during_busy_work(self):
        vad = np.asarray([1] * 4 + [0] * 7 + [1] * 4 + [0] * 25, dtype=np.float32)
        source = corpus(self.base / "busy.wav", vad)
        _, rows = records(source, vad, 0.9999, 500)
        actual, telemetry = worker(source, vad, rows)
        self.assertEqual(actual, [(15 * CLOCK, 34 * CLOCK)])
        self.assertEqual(
            (telemetry["cancelled"], telemetry["worker_busy"], telemetry["submitted"]),
            (1, 1, 1),
        )

    def test_frozen_comparators_and_rotation(self):
        p = np.asarray([1] * 12 + [0] * 18 + [1] * 51 + [0] * 7, dtype=np.float32)
        source = corpus(self.base / "other.wav", p)
        for probability in (0.0, 0.2, 0.5, 0.7999, 0.8, 0.85, 0.95, 1.0):
            events, rows = records(source, p, probability)
            clocks = policies(events, rows)
            self.assertEqual(clocks["short"], [31, 19])
            self.assertEqual(Counter(clocks["smart_fit"]), Counter(clocks["rotated"]))
            for i, e in enumerate(events):
                x = SimpleNamespace(count=e.count, p=probability)
                self.assertEqual(clocks["smart_cap"][i], rule("smart_cap", x))
                self.assertEqual(
                    clocks["smart_burst_rule"][i], rule("smart_burst_rule", x)
                )
                self.assertEqual(
                    clocks["smart_burst_search"][i],
                    search_rule(SPEC["controls"]["burst_search"], x),
                )


class AmiScores(unittest.TestCase):
    def test_five_independent_units_and_all_meetings_reach_the_report(self):
        ref = annotation()
        stops = np.array([10, 40, 100, 121, 134])
        limits = np.array([20, 43, 16, 10, 70])
        waits = {name: [19] * len(stops) for name in NOMINAL}
        rows = [
            SimpleNamespace(team=f"team_{i // 4}", meeting=f"file_{i}", length=6800000)
            for i in range(20)
        ]
        predicted = {
            r.meeting: (
                {"stops": stops, "limits": limits},
                waits,
                schedule(stops, limits, waits["smart_fit"]),
            )
            for r in rows
        }

        def controls(row, key):
            sweep = np.tile(ACTIONS, (len(stops), 1))
            curves = {
                name: sweep
                if name == "fixed"
                else np.resize(sweep, (len(stops), len(WEIGHTS)))
                for name in ARMS
            }
            return curves | {"filler": None}

        chosen = {
            "gamma_int8": {
                "harm_per_hour": ["gamma_int8", 18],
                "delay_ms": ["gamma_int8", 19],
            }
        }
        modules = "reasoning_gap_smart_ami_score."
        with (
            patch(
                modules + "frozen_rows",
                return_value=([(r, None) for r in rows], chosen),
            ),
            patch(modules + "annotation_archive"),
            patch(modules + "ZipFile"),
            patch(modules + "reference", return_value=ref),
            patch(modules + "frozen_output", side_effect=controls),
        ):
            prepared = evaluate(predicted)
        groups = prepared[0]
        prior = {
            "teams": [
                {
                    "triggers": g.candidates,
                    "recording_us": g.time,
                    "handovers": g.coverage["handover"],
                    "holds": g.coverage["hold"],
                    "curves": {k: np.round(g.curve(k), 8).tolist() for k in CURVES},
                }
                for g in groups.values()
            ],
            "coverage": groups["team_0"].coverage,
        }
        with (
            TemporaryDirectory() as path,
            patch(modules + "join", return_value=({}, predicted, Counter())),
            patch(modules + "evaluate", return_value=prepared),
            patch(modules + "checked"),
            patch(modules + "committed", return_value={"test": prior}),
            patch(modules + "digest", return_value="synthetic"),
            patch(modules + "costs", return_value={}),
            patch(modules + "RESULT", Path(path) / "report.json"),
            patch("builtins.print"),
        ):
            score()
            report = json.loads((Path(path) / "report.json").read_bytes())
        self.assertEqual(len(report["meetings"]), 20)
        self.assertEqual(len(report["independent_teams"]), 5)
        arm = report["estimates"]["smart_fit"]
        self.assertEqual(arm["macro"], report["baseline"]["fixed_608"]["macro"])
        self.assertEqual(arm["vs_reference"]["fixed_608"]["mean"], [0.0, 0.0])
        self.assertFalse(report["criterion"]["pass"])

    def test_randomized_crosscheck_including_no_audio_and_cancellation(self):
        rng = random.Random(57109)
        ref = annotation()
        for _ in range(128):
            stops = np.asarray([rng.randint(j, j + 6) for j in range(1, 205, 21)])
            limits = np.diff(np.r_[stops, 235]) - 1
            waits = [rng.choice((*ACTIONS, None)) for _ in stops]
            counts = crosscheck(ref, stops, limits, waits)
            self.assertEqual(counts["sent"], len(schedule(stops, limits, waits)))
        self.assertEqual(schedule([10], [7], [None]), [])
        self.assertEqual(schedule([10], [7], [7]), [(10 * CLOCK, 17 * CLOCK)])

    def test_support_duplicate_and_all_opportunity_cost(self):
        observed = ledger(
            annotation(),
            [
                (0, 320000),
                (0, 600000),
                (320000, 1100000),
                (1200000, 1600000),
                (4200000, 4800000),
                (5100000, 5200000),
            ],
        )
        self.assertEqual(observed["harm"], 4)
        self.assertEqual(observed["handover_hits"], 2)
        self.assertEqual(observed["gain_us"], 2380000)
        self.assertEqual(observed["duplicate"], 2)
        self.assertEqual(observed["speech"], 1)
        team = SimpleNamespace(time=3_600_000_000, coverage={"handover": {"gaps": 4}})
        self.assertEqual(point(observed, team), [4, 1005.0])

    def test_all_matched_tests_required(self):
        good = {"infeasible": 0, "paired95_feasible": [0.01, 0.5]}
        arm = {
            "counts": {"hold_same_act": 2},
            "matched": {
                k: {c: dict(good) for c in ("harm_per_hour", "delay_ms")}
                for k in ("fixed", "vad")
            },
        }
        results = {"smart_fit": arm}
        baseline = {"fixed_608": {"counts": {"hold_same_act": 2}}}
        self.assertTrue(criterion(results, baseline)["pass"])
        arm["matched"]["vad"]["delay_ms"]["infeasible"] = 1
        self.assertFalse(criterion(results, baseline)["pass"])
        arm["matched"]["vad"]["delay_ms"] = dict(good)
        arm["counts"]["hold_same_act"] = 3
        self.assertFalse(criterion(results, baseline)["pass"])


if __name__ == "__main__":
    unittest.main()
