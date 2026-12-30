import io
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts import decode_d49 as run
from scripts import decode_d49_guard as guard
from scripts import decode_d49_native as native
from scripts import decode_d49_results as results
from scripts import decode_d49_seal as seal
from scripts.reasoning_audio_repair.common import encoded, pin, sha
from tests import test_decode_d47_results as prior
from tests import test_v6_sentence_preview as speech
from tests.test_decode_d48 import WORDS, observe, trace_for


def records(channels=128, taps=3, dilation=1, frames=769):
    count = (frames + 383) // 384
    conv = [channels, frames, taps, dilation, count]
    helper = [1, channels * min(frames - 384, 384), 1, 1, 2, 1, 1] if count > 1 else [0, 0, 0, 0, 2, 1, 0]
    return [[channels, frames, 0, 0, channels, 64, 64 * frames, 1, 1, 2, 1, 1], conv + helper]


def cases():
    out = []
    for i, shape in enumerate(seal.fixture_grid()):
        hashes = [pin([i, label]) for label in ("sine", "conv")]
        out.append(dict(shape=shape, control_ops=[], tiles_ops=records(*shape), finite=True,
                        byte_equal=True, control=hashes, tiles=list(hashes)))
    return out


class NativeProof(unittest.TestCase):
    def test_isolated_offline_build_invokes_one_compiler_with_contraction_off(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / "tiles.cpp"
            source.write_bytes(b"test source")
            report = {"control_sha256": seal.CONTROL_SHA}

            def compiler(argv, **kwargs):
                self.assertEqual(argv[0], "clang++")
                self.assertIn("-ffp-contract=off", argv)
                self.assertIn("-Wl,-exported_symbol,_D49Drain", argv)
                self.assertEqual(Path(argv[-1]), root / seal.LIBRARY)
                self.assertTrue(kwargs["check"])
                Path(argv[-1]).write_bytes(b"test library")

            with patch.object(seal, "BUILD", root), patch.object(seal, "SOURCE", source), patch.object(
                native, "stage_headers"
            ) as headers, patch.object(native.subprocess, "run", side_effect=compiler) as invoke:
                native.build(report)
            invoke.assert_called_once()
            self.assertEqual(headers.call_args.args[1], native.OFFLINE)
            self.assertEqual(report["compiler_calls"], 1)
            self.assertEqual(report["dylib_sha256"], sha(b"test library"))

    def test_build_drift_blocks_parity_and_receipt_publication(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / "tiles.cpp"
            source.write_bytes(b"test source")
            library = root / seal.LIBRARY
            library.write_bytes(b"test library")
            completed = dict(source_sha256=sha(b"test source"), headers=native.HEADERS,
                             dylib_sha256=sha(b"test library"), control_sha256=seal.CONTROL_SHA,
                             machine="arm64", runtime="1.32.0", compiler_calls=1)
            with patch.object(seal, "BUILD", root), patch.object(seal, "SOURCE", source), patch.object(
                seal, "completed", return_value=(completed, sha(b"build"))
            ), patch.object(seal, "CONTROL", root):
                library.write_bytes(b"unexpected")
                with self.assertRaisesRegex(ValueError, "dylib_sha256"):
                    seal.built(sha(b"plan"))

    def test_session_must_keep_cpu_provider_no_spinning_and_one_thread(self):
        voice = Mock()
        engine = voice._load.return_value.sess
        engine.get_providers.return_value = ["CPUExecutionProvider"]
        options = engine.get_session_options.return_value
        options.intra_op_num_threads = 1
        options.get_session_config_entry.return_value = "0"
        self.assertIs(run.inspect_engine(voice)(), engine)
        for threads, spin, providers in ((3, "0", ["CPUExecutionProvider"]), (1, "1", ["CPUExecutionProvider"]),
                                        (1, "0", ["CoreMLExecutionProvider", "CPUExecutionProvider"])):
            options.intra_op_num_threads = threads
            options.get_session_config_entry.return_value = spin
            engine.get_providers.return_value = providers
            with self.assertRaisesRegex(ValueError, "changed_session"):
                run.inspect_engine(voice)

    def test_full_registered_grid_and_one_frame_tail(self):
        grid = cases()
        seal.check_fixtures(grid)
        self.assertEqual(len(grid), 20)
        one = seal.operations(records(frames=384), 1)
        two = seal.operations(records(frames=385), 1)
        self.assertEqual(one["counts"]["helpers"], 1)
        self.assertEqual(two["counts"]["helpers"], 2)
        self.assertEqual(two["counts"]["helper_cells"], 385 * 64 + 128)
        self.assertEqual(seal.operations(records(256, 11, 5), 1)["counts"]["peak_scratch_bytes"], 8_650_752)

    def test_tail_can_move_between_lanes_except_fixed_second_tile(self):
        rows = records(frames=769)
        rows[1][5:7] = [2, 128 * 385]
        self.assertEqual(seal.operations(rows, 1)["counts"]["helper_tiles"], 2)
        rows = records(frames=385)
        rows[1][6] = 128 * 384
        with self.assertRaises(ValueError):
            seal.operations(rows, 1)

    def test_reject_invalid_shapes_slices_and_clocks(self):
        for op, index, value in ((0, 0, 64), (0, 1, True), (0, 3, 1), (0, 4, 127), (0, 6, 1),
                                 (1, 1, 770), (1, 2, 9), (1, 3, 6), (1, 4, 4), (1, 5, 0), (1, 6, 0),
                                 (1, 7, -1), (1, 8, 5), (1, 9, 0), (1, 10, 0), (1, 11, 2)):
            with self.subTest(op=op, index=index), self.assertRaises(ValueError):
                rows = records()
                rows[op][index] = value
                seal.operations(rows, 1)

    def test_fixture_denominators_and_crossovers(self):
        rows = cases()
        for invalid in (rows[:-1], rows[::-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                seal.check_fixtures(invalid)
        for key, value in (("control_ops", records()), ("tiles_ops", []), ("finite", False),
                           ("byte_equal", False), ("tiles", rows[3]["control"])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                altered = deepcopy(rows)
                altered[0][key] = value
                seal.check_fixtures(altered)

    def test_fixture_detects_signed_zero_and_preserves_negative(self):
        first = np.zeros((1, 128, 1), dtype="f")
        other = first.copy()
        other[0, 0, 0] = -0.0
        meter = Mock()
        meter.read.side_effect = [[], records(frames=1)]
        case = {"shape": [128, 3, 1, 1]}
        with patch.object(native, "graph_bytes", return_value=b"graph"), patch.object(
            native, "evaluate", side_effect=[[first, first], [first, other]]
        ) as evaluate, self.assertRaisesRegex(ValueError, "fixture_difference"):
            native.fixture_case(None, np.random.default_rng(4), meter, case)
        self.assertFalse(case["byte_equal"])
        self.assertNotEqual(case["control"][1], case["tiles"][1])
        self.assertEqual(evaluate.call_count, 2)

    def test_negative_drain_is_a_hard_failure(self):
        meter = native.Meter.__new__(native.Meter)
        meter.drain = Mock(return_value=-1)
        with self.assertRaisesRegex(ValueError, "drain"):
            meter.read()

    def test_guard_cannot_reuse_a_nonempty_destination(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp).resolve()
            (folder / "veto.json").touch()
            with patch.object(guard, "HERE", folder), patch.object(guard, "committed") as lookup:
                with self.assertRaisesRegex(ValueError, "fresh"):
                    guard.admit()
                lookup.assert_not_called()


class Publication(unittest.TestCase):
    def voice(self, render=speech.waveform):
        self.trace = {"jobs": []}
        self.meter = Mock()
        self.meter.read.side_effect = lambda: records()
        return run.measured_voice(speech.Voice, self.meter, self.trace)(render)

    def test_voice_joins_before_each_meter_read(self):
        voice = self.voice()
        result = speech.trial(voice=voice)
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(self.meter.read.call_count, 2)
        for job, work in zip(self.trace["jobs"], result["work"], strict=True):
            self.assertTrue(job["finished"] and not job["aborted"])
            self.assertEqual(job["frames"], work["generated_frames"])
            self.assertEqual(job["thread_cpu_ns"], work["thread_cpu_ns"])
            self.assertEqual(job["wall_ns"], work["wall_ns"])

    def test_preapproval_barge_in_records_wasted_private_work_without_release(self):
        voice = self.voice()
        generator = speech.Generator()
        turn = speech.Watch(generator)

        def cancel(i):
            if i == 3:
                speech.sync(voice.done)
                turn.cancel()

        generator.before = cancel
        result = speech.trial(generator=generator, voice=voice, turn=turn)
        self.assertEqual(result["status"], "cancelled")
        self.assertFalse(turn.published)
        self.assertIsNone(result["audio"])
        self.assertIsNotNone(result["work"][0]["discard_ns"])
        self.assertTrue(self.trace["jobs"][0]["frames"] > 0)
        self.assertEqual(self.meter.read.call_count, 1)

    def test_interruption_during_second_call_has_no_late_release(self):
        generator = speech.Generator((1, 2, 3, 4, 5, speech.STOPS[0]))
        turn = speech.Watch(generator)

        def interrupt(text):
            if text == "Bring the map.":
                turn.cancel()
            return speech.waveform(text)

        result = speech.trial(generator=generator, voice=self.voice(interrupt), turn=turn)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(len(turn.published), 1)
        self.assertTrue(self.trace["jobs"][1]["aborted"])
        self.assertEqual(self.meter.read.call_count, 2)

    def test_failed_render_drains_telemetry_without_retry(self):
        generator = speech.Generator()
        turn = speech.Watch(generator)
        voice = self.voice(Mock(side_effect=RuntimeError("operator stop")))
        with self.assertRaisesRegex(RuntimeError, "operator stop"):
            speech.trial(generator=generator, voice=voice, turn=turn)
        self.assertFalse(turn.published)
        self.assertEqual(self.meter.read.call_count, 1)
        self.assertFalse(self.trace["jobs"][0]["finished"])

    def test_meter_failure_fences_audio(self):
        generator = speech.Generator()
        turn = speech.Watch(generator)
        voice = self.voice()
        self.meter.read.side_effect = RuntimeError("overlap")
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            speech.trial(generator=generator, voice=voice, turn=turn)
        self.assertFalse(turn.published)


def contract():
    parts = prior.fake.trial(0, "preview")["audio"]["segments"]
    return SimpleNamespace(**(vars(prior.CONTRACT) | {
        "plan": sha(b"plan"), "native": sha(b"receipt"), "candidate": sha(b"candidate"),
        "control": {"words_sha256": pin(WORDS), "offer_after": 1},
        "segments": [{k: v[k] for k in ("frames", "pcm", "leading_zeros")} for v in parts],
    }))


def operators(variant):
    return [record for _ in range(48) for record in records()] if variant == "tiles" else []


def turn(i, variant):
    trace = trace_for(2)
    origin = 20_000 + i * 5_100_000_000
    verified = trace["request_ns"] + 1200
    trace.update(index=i, variant=variant, released_streams=i + 1, disposed=True, warm_ops=operators(variant),
                 cycle_start_ns=origin - 2500, cycle_end_ns=origin + verified + 400, cycle_cpu_ns=1600,
                 admitted_to_capture_ns=origin, voice_warm_ns=400, voice_cpu_ns=200,
                 turn_wall_ns=trace["request_ns"] + 1010, verified_ns=verified, turn_cpu_ns=1200,
                 disposal_begin_ns=origin + verified + 10, disposal_end_ns=origin + verified + 200,
                 library_sha256=contract().candidate if variant == "tiles" else seal.CONTROL_SHA)
    delivery = trace["delivery"]
    delivery.update(work=[prior.fake.work(6, 406, True), prior.fake.work(440, 840)], cpu_ns=800, wall_ns=900)
    delivery["audio"].update(release_ns=[420, 870], first_nonzero_ready_ns=420,
                             projected_first_nonzero_ns=420 + 10**9 // 24000)
    trace["jobs"] = [
        dict(preview=w["preview"], finished=True, aborted=False, frames=w["generated_frames"], calls=1,
             thread_cpu_ns=w["thread_cpu_ns"], wall_ns=w["wall_ns"], ops=operators(variant))
        for w in delivery["work"]
    ]
    return trace


def model():
    runs = [turn(i, v) for i, v in enumerate(seal.ORDER)]
    observed = [observe(t)[0] for t in runs]
    return prior.receipt() | {
        "study": "D49", "plan_sha256": contract().plan, "protocol_sha256": seal.PROTOCOL_SHA,
        "native_sha256": contract().native, "candidate_sha256": contract().candidate,
        "d48_sha256": seal.PRIOR_SHA, "runs": runs, "observations": observed, "quality_claim": False,
        "first_admitted_to_ready_ns": 20_000 + observed[0]["ns"]["capture_to_ready"],
        "voice_warm_ns": 400, "wall_ns": 48_000_000_000, "process_cpu_ns": 40_000,
    }


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.object(seal, "OUTPUT", self.root))
        self.enterContext(patch.object(seal, "registration", return_value=contract()))
        self.enterContext(patch.object(results, "RESULT", self.root / "result.json"))
        self.folder = self.root / "pace/replies"
        self.folder.mkdir(parents=True)
        for i in range(9):
            (self.folder / f"{i}-preview.wav").write_bytes(prior.fake.wav())
        self.model = model()
        self.save(self.model)

    def save(self, value, **changes):
        raw = encoded(value) + b"\n"
        (self.root / "pace/model.json").write_bytes(raw)
        proof = prior.fake.proof("pace", sha(raw)) | {"elapsed": 51.0, "concurrent": 1} | changes
        (self.root / "pace_guard.json").write_bytes(encoded(proof))

    def rejects(self, mutations):
        for path, value in mutations:
            with self.subTest(path=path):
                changed = deepcopy(self.model)
                parent = changed
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = value
                self.save(changed)
                with self.assertRaises(ValueError):
                    results.collect()

    def test_rebuild_from_clocks_accepts_timing_miss_as_negative_and_redacts_private_data(self):
        with patch.object(run.lane, "turn", side_effect=AssertionError("borrowed worker")), redirect_stdout(io.StringIO()):
            results.main(["--write"])
            results.main(["--verify"])
        raw = results.RESULT.read_bytes()
        for secret in (b"DO_NOT_EXPORT", b"token_sha256", str(self.root).encode(), str(prior.fake.BASE).encode()):
            self.assertNotIn(secret, raw)
        public = seal.parse(raw)
        self.assertTrue(public["matched"])
        self.assertFalse(public["summary"]["timing_screen"])
        self.assertEqual(public["failed_gates"], ["all_earlier", "median_earlier_150ms"])
        self.assertEqual(public["summary"]["warm_counts"]["tiles"]["next_deadlines"], 248)
        self.assertEqual(public["summary"]["warm_counts"]["tiles"]["candidate_helpers"], 768)
        self.assertEqual(public["summary"]["warm_counts"]["control"]["candidate_helpers"], 0)
        self.assertEqual(public["summary"]["warm"][1]["ns"]["tts_caller_plus_helper_cpu"], 204)
        self.assertEqual(public["summary"]["paired_ready_median_ns"], 0)

    def test_rejects_native_route_and_operator_changes(self):
        self.rejects([
            (("candidate_sha256",), sha(b"other")), (("native_sha256",), sha(b"wrong")),
            (("runs", 2, "library_sha256"), seal.CONTROL_SHA), (("runs", 1, "warm_ops"), records()),
            (("runs", 2, "warm_ops"), []), (("runs", 2, "jobs", 1, "ops"), []),
            (("runs", 2, "jobs", 0, "ops", 1, 6), 0), (("runs", 2, "jobs", 0, "ops", 1, 3), 3),
            (("runs", 2, "jobs", 1, "ops", 0, 9), 900),
        ])

    def test_rejects_overlapping_lifetime_fabricated_summary_and_cpu_errors(self):
        self.rejects([
            (("runs", 2, "disposed"), False), (("runs", 8, "cycle_start_ns"), 200),
            (("runs", 5, "cycle_cpu_ns"), 1), (("runs", 5, "disposal_begin_ns"), 7),
            (("runs", 7, "variant"), "tiles"), (("runs", 2, "arm"), "serial"),
            (("observations", 0, "ns", "end_to_ready"), 0), (("process_cpu_ns",), 10),
            (("runs", 3, "jobs", 0, "thread_cpu_ns"), 0),
        ])

    def test_rejects_missing_stop_aborted_or_early_voice_and_dropped_asr(self):
        self.rejects([
            (("runs", 2, "delivery", "terminal"), "length"), (("runs", 2, "delivery", "audio", "release_ns", 0), 22),
            (("runs", 2, "jobs", 0, "finished"), False), (("runs", 2, "jobs", 0, "aborted"), True),
            (("runs", 2, "delivery", "work", 0, "discard_ns"), 30), (("runs", 2, "lane", "completed"), 62),
            (("runs", 2, "lane", "words_sha256"), sha(b"new")), (("runs", 2, "released_streams"), 1),
        ])

    def test_one_sample_change_rejected_even_with_new_wav_digest(self):
        path = self.folder / "8-preview.wav"
        changed = bytearray(path.read_bytes())
        changed[-3] ^= 1
        path.write_bytes(changed)
        self.model["runs"][8]["wave_sha256"] = sha(changed)
        self.save(self.model)
        with self.assertRaises(ValueError):
            results.collect()

    def test_external_limit_and_clean_exit_required(self):
        for change in (dict(empty_group=False), dict(combined=6144 * 2**20 + 1), dict(limit=6272),
                       dict(swap_after=[101, 900, 1]), dict(elapsed=247.0), dict(status="stop")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.save(self.model, **change)
                results.collect()

    def test_helper_cpu_is_covered_by_the_process_budget(self):
        self.rejects([
            (("runs", 2, "jobs", 0, "ops", 0, 7), 1_000_002),
            (("runs", 2, "warm_ops", 1, 7), 2_000_000),
        ])

    def test_median_and_worst_pair_thresholds_are_independent_of_mean(self):
        observed = results.collect()["summary"]
        rows = [observed["first"], *observed["warm"]]
        for row in rows:
            row["ns"]["end_to_ready"] = 2_000_000_000 - (150_000_000 if row["variant"] == "tiles" else 0)
        self.assertFalse(results.summary(rows)["timing_screen"])
        for _, b in results.PAIRS:
            rows[b]["ns"]["end_to_ready"] -= 1
        self.assertTrue(results.summary(rows)["timing_screen"])
        rows[2]["ns"]["end_to_ready"] = rows[1]["ns"]["end_to_ready"]
        summary = results.summary(rows)
        self.assertTrue(summary["gates"]["median_earlier_150ms"])
        self.assertFalse(summary["gates"]["all_earlier"])

    def test_faster_voice_cannot_hide_cpu_stall_or_last_release_regression(self):
        summary = results.collect()["summary"]
        rows = [summary["first"], *summary["warm"]]
        control = rows[1]["ns"]["end_to_last_release"]
        rows[2]["ns"].update(request_cpu=3000, turn_cpu=4000, projected_stall=1,
                             end_to_last_release=control + 80_000_000)
        self.assertTrue(results.summary(rows)["gates"]["last_release"])
        rows[2]["ns"]["end_to_last_release"] += 1
        gates = results.summary(rows)["gates"]
        for key in ("request_cpu", "turn_cpu", "stall", "last_release"):
            self.assertFalse(gates[key])
