from __future__ import annotations

import os
import struct
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import decode_d48_lane, decode_d48_metrics
from scripts.decode_d58.policy import CLIP, VOCAB
from scripts.decode_d62 import contract, guard, runner, score
from scripts.reasoning_audio_repair.common import Rejected, pin, sha


def _digest(ch):
    return ch * 64


def _make_turn(index, d62_arm, ready_ns, *, is_audit=False, last_offset_ns=810_000_000, stall_ns=0):
    auth = contract.protocol()["authority"]
    is_clip = d62_arm == "tiles_clip"
    traj = _digest("c") if is_clip else pin([])
    mtp = {
        "arm": "clip" if is_clip else "native",
        "retire_count": 1 if is_clip else 0,
        "paired_calls": 151 * 20 if is_clip else 0,
        "trajectory_sha256": traj,
    }
    if is_clip:
        mtp["counts"] = {"attempts": 20, "hits": 13, "matches": 13}
    if is_audit:
        mtp["shadow"] = {
            "rows": 76,
            "logits": 76 * VOCAB,
            "hidden_positions": 119,
            "state_tensors": (76 + 69) * 48,
            "commits": 69,
            "discards": 7,
            "invalidations": 1,
            "finite": True,
            "released": True,
        }
        mtp["common"] = {
            "both": 13,
            "clip_only": 0,
            "full_only": 0,
            "neither": 7,
            "full_outside": 0,
            "target_outside": 0,
        }
    return {
        "index": index,
        "d62_arm": d62_arm,
        "variant": "tiles",
        "audit": is_audit,
        "mode": "preview",
        "arm": "worker",
        "token_sha256": auth["token_sha256"],
        "text_sha256": _digest("1"),
        "sentence_sha256": [_digest("2"), _digest("3"), _digest("4"), _digest("5")],
        "offer_after": contract.OFFER,
        "signature_sha256": auth["signature_sha256"],
        "pcm_sha256": auth["pcm_sha256"],
        "frames": contract.FRAMES,
        "sample_rate": contract.RATE,
        "wav_readback": True,
        "wave_sha256": _digest("9"),
        "words_sha256": auth["words_sha256"],
        "counts": {"peak_inflight": 6, "peak_reserved": 6},
        "ns": {
            "end_to_ready": ready_ns,
            "end_to_last_release": ready_ns + last_offset_ns,
            "projected_stall": stall_ns,
        },
        "mtp": mtp,
        "retained_mlx_delta_bytes": 1024,
    }


def _make_panel(tiles_ready_ns, clip_ready_ns, *, cold_ready_ns=1_620_000_000):
    audit_turn = _make_turn(0, "tiles_clip", clip_ready_ns[0], is_audit=True)
    timed = [None] * len(contract.ORDER)
    timed[0] = _make_turn(0, "tiles", cold_ready_ns)
    for slot, (a, b) in enumerate(contract.PAIRS):
        timed[a] = _make_turn(a, "tiles", tiles_ready_ns[slot])
        timed[b] = _make_turn(b, "tiles_clip", clip_ready_ns[slot])
    return audit_turn, timed


def _asr_block(size=1280):
    raw_bytes = np.zeros(size, dtype="<f4").tobytes()
    arr = np.frombuffer(raw_bytes, dtype="<f4")
    return arr


def _write_float32_wav(path, pcm):
    data = pcm.astype("<f4", copy=False).tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, contract.RATE, 4 * contract.RATE, 4, 32)
    fact = struct.pack("<I", len(pcm))
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"fact" + struct.pack("<I", len(fact)) + fact
        + b"data" + struct.pack("<I", len(data)) + data
    )
    payload = b"RIFF" + struct.pack("<I", len(body)) + body
    Path(path).write_bytes(payload)
    return sha(payload), sha(data)


class ProtocolAndGuardTests(TestCase):
    def test_protocol_registers_d62_contract_and_gates(self):
        spec = contract.protocol()
        self.assertEqual(spec["study"], "D62")
        self.assertEqual(spec["asr_queue_capacity"], 8)
        self.assertEqual(spec["attempts"]["order"], ["synthetic", "run", "score", "verify"])
        self.assertEqual(spec["limits"], {
            "synthetic": [256, 45],
            "run": [6144, 360],
            "score": [256, 60],
            "verify": [256, 60],
        })
        self.assertEqual(spec["panel"]["order"], list(contract.ORDER))
        self.assertEqual(spec["panel"]["pairs"], [[1, 2], [4, 3], [6, 5], [7, 8]])
        self.assertTrue(spec["panel"]["audit_before_timed"])
        self.assertFalse(spec["input"]["frozen_d48_modified"])

    def test_m5_guard_floors_match_d56_and_d61(self):
        proof = {"initial": {"out": 12}, "swap_initial": [400.0, 900.0, 1]}
        for initial, ram, backing in ((True, 9394, 6394), (False, 3750, 2580)):
            ok = {"ram": ram, "diskpages": backing, "out": 12}
            self.assertTrue(guard.admitted(proof, initial, 6144, ok, [400.0, 810.0, 1]))
            self.assertFalse(guard.admitted(proof, initial, 6144, ok | {"ram": ram - 1}, [400.0, 810.0, 1]))
            self.assertFalse(guard.admitted(proof, initial, 6144, ok | {"diskpages": backing - 1}, [400.0, 810.0, 1]))
            self.assertFalse(guard.admitted(proof, initial, 6144, ok | {"out": 13}, [400.0, 810.0, 1]))
            for bad_swap in ([401.0, 810.0, 1], [400.0, 809.0, 1], [400.0, 810.0, 2], [400.0, 810.0, float("nan")]):
                self.assertFalse(guard.admitted(proof, initial, 6144, ok, bad_swap))

    def test_run_stage_rejected_on_non_darwin(self):
        with (
            patch.object(guard.sys, "platform", "linux"),
            patch.dict(os.environ, {"MLX_ENABLE_TF32": "0"}),
            self.assertRaisesRegex(Rejected, "darwin_required_for_run"),
        ):
            guard.execute("run")


class AsrCapacityBindTests(TestCase):
    def test_runtime_bind_and_restore_preserves_frozen_d48_capacity(self):
        self.assertEqual(decode_d48_lane.CAPACITY, 4)
        self.assertEqual(decode_d48_metrics.CAPACITY, 4)
        with runner.bind_asr_capacity(8):
            self.assertEqual(decode_d48_lane.CAPACITY, 8)
            self.assertEqual(decode_d48_metrics.CAPACITY, 8)
        self.assertEqual(decode_d48_lane.CAPACITY, 4)
        self.assertEqual(decode_d48_metrics.CAPACITY, 4)
        try:
            with runner.bind_asr_capacity(8):
                self.assertEqual(decode_d48_lane.CAPACITY, 8)
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        self.assertEqual(decode_d48_lane.CAPACITY, 4)
        self.assertEqual(decode_d48_metrics.CAPACITY, 4)

    def test_five_to_seven_queued_ticks_succeed_under_bind_and_eighth_rejects(self):
        started = Event()
        release = Event()

        class BlockedTurn:
            def push(self, block):
                started.set()
                release.wait(timeout=5)

            def finish(self):
                return SimpleNamespace(status="ok", speech=SimpleNamespace(text="ok", words=[("ok", 0.0, 1.0)]))

            def cancel(self):
                release.set()

        class FakeEngine:
            active = decoder = runtime = head = None

            def begin(self):
                return BlockedTurn()

            def close(self):
                release.set()

        trace_frozen = {}
        lane_frozen = decode_d48_lane.Lane("worker", FakeEngine, _digest("0"), trace_frozen)
        try:
            lane_frozen.begin()
            lane_frozen.push(_asr_block())
            self.assertTrue(started.wait(timeout=2))
            for _ in range(3):
                lane_frozen.push(_asr_block())
            with self.assertRaisesRegex(Rejected, "asr_queue_full"):
                lane_frozen.push(_asr_block())
        finally:
            release.set()
            lane_frozen.close()

        started.clear()
        release.clear()
        trace_bound = {}
        with runner.bind_asr_capacity(8):
            lane_bound = decode_d48_lane.Lane("worker", FakeEngine, _digest("0"), trace_bound)
            try:
                lane_bound.begin()
                lane_bound.push(_asr_block())
                self.assertTrue(started.wait(timeout=2))
                for queued in range(1, 8):
                    lane_bound.push(_asr_block())
                    if queued in (5, 6, 7):
                        self.assertEqual(lane_bound.log["peak_reserved"], queued + 1)
                self.assertEqual(lane_bound.log["peak_reserved"], 8)
                with self.assertRaisesRegex(Rejected, "asr_queue_full"):
                    lane_bound.push(_asr_block())
            finally:
                release.set()
                lane_bound.close()
        self.assertEqual(decode_d48_lane.CAPACITY, 4)

    def test_decode_d48_metrics_clocks_accepts_peak_reserved_up_to_8_only_under_bind(self):
        pcm = _digest("7")
        blocks = []
        calls = []
        for i, due in enumerate(decode_d48_metrics.DUE):
            front = due + 1_000_000
            admit = front + 500_000
            done = admit + 500_000
            start = admit + 1_000_000
            end = start + 1_000_000
            blocks.append([front, done, 500_000])
            calls.append([admit, start, end, 500_000])
        last_end = calls[-1][2]
        trace = {
            "arm": "worker",
            "index": 0,
            "mode": "preview",
            "setup_to_capture_ns": 100_000_000,
            "asr_setup_ns": 20_000_000,
            "asr_begin_ns": 10_000_000,
            "asr_finish_ns": 10_000_000,
            "asr_close_ns": 10_000_000,
            "finish_begin_ns": last_end + 1_000_000,
            "recognized_ns": last_end + 20_000_000,
            "cue_ns": last_end + 25_000_000,
            "closed_ns": last_end + 40_000_000,
            "request_ns": last_end + 45_000_000,
            "turn_wall_ns": last_end + 200_000_000,
            "foreground_thread_cpu_ns": 50_000_000,
            "turn_cpu_ns": 100_000_000,
            "capture_cpu_ns": 50_000_000,
            "delivery": {"wall_ns": 50_000_000},
            "blocks": blocks,
            "lane": {
                "arm": "worker",
                "released": True,
                "completed": len(decode_d48_metrics.DUE),
                "pcm_sha256": pcm,
                "origin": "capture",
                "separate_thread": True,
                "joined": True,
                "words_sha256": _digest("8"),
                "peak_reserved": 7,
                "drain_begin_ns": last_end + 2_000_000,
                "drained_ns": last_end + 5_000_000,
                "stages": {
                    "load": [-80_000_000, -70_000_000, 1_000_000],
                    "begin": [-60_000_000, -55_000_000, 1_000_000],
                    "finish": [last_end + 10_000_000, last_end + 15_000_000, 1_000_000],
                    "close": [last_end + 30_000_000, last_end + 35_000_000, 1_000_000],
                },
                "calls": calls,
            },
        }
        with self.assertRaisesRegex(Rejected, "lane_state"):
            decode_d48_metrics.clocks(trace, pcm)
        with runner.bind_asr_capacity(8):
            counts, _, _ = decode_d48_metrics.clocks(trace, pcm)
            self.assertEqual(counts["peak_reserved"], 7)
            trace["lane"]["peak_reserved"] = 8
            counts8, _, _ = decode_d48_metrics.clocks(trace, pcm)
            self.assertEqual(counts8["peak_reserved"], 8)
            trace["lane"]["peak_reserved"] = 9
            with self.assertRaisesRegex(Rejected, "lane_state"):
                decode_d48_metrics.clocks(trace, pcm)
        self.assertEqual(decode_d48_metrics.CAPACITY, 4)


class MtpRetireOrderingTests(TestCase):
    def test_retire_called_once_at_preview_before_kokoro_and_never_on_non_preview(self):
        events = []

        class FakeGuide:
            def __init__(self):
                self.calls = 0

            def retire(self):
                self.calls += 1
                events.append("retire")

        class FakePool:
            def submit(self, fn, work):
                events.append(("kokoro_submit", work.text, work.preview))
                return SimpleNamespace(done=lambda: True, result=lambda: None, cancel=lambda: False, running=lambda: False)

        class FakeVoice:
            def render(self, work):
                pass

            def cancel(self):
                pass

        from inkling_duplex.sentence_preview import Revocation

        guide = FakeGuide()
        streams = SimpleNamespace(guide=guide)
        session = SimpleNamespace(pool=FakePool(), voice=FakeVoice())
        ClipRequest = runner.make_clip_request_cls()
        req = ClipRequest(session, "preview", Revocation(), streams=streams)
        req.start = 0

        self.assertTrue(req._submit("First sentence.", preview=True))
        self.assertEqual(events, ["retire", ("kokoro_submit", "First sentence.", True)])
        self.assertEqual(req.retire_count, 1)
        self.assertEqual(guide.calls, 1)
        self.assertIsNotNone(req.offer_ns)

        with self.assertRaisesRegex(Rejected, "duplicate_preview_offer"):
            req._submit("Duplicate preview.", preview=True)

        req.turn._pending = None
        self.assertTrue(req._submit("Second sentence.", preview=False))
        req.turn._pending = None
        self.assertTrue(req._submit("Third sentence.", preview=False))
        req.turn._pending = None
        self.assertTrue(req._submit("Fourth sentence.", preview=False))

        self.assertEqual(req.retire_count, 1)
        self.assertEqual(guide.calls, 1)
        self.assertEqual(events, [
            "retire",
            ("kokoro_submit", "First sentence.", True),
            ("kokoro_submit", "Second sentence.", False),
            ("kokoro_submit", "Third sentence.", False),
            ("kokoro_submit", "Fourth sentence.", False),
        ])


class EquivalenceGateTests(TestCase):
    def test_valid_panel_passes_equivalence_gate(self):
        audit_turn, timed = _make_panel(
            [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
            [1_472_000_000, 1_472_000_000, 1_472_000_000, 1_472_000_000],
        )
        eq = score.evaluate_equivalence(audit_turn, timed)
        self.assertTrue(eq["passed"])
        self.assertEqual(eq["failed"], [])

    def test_equivalence_rejects_mismatched_hashes_offer_stall_frames_wav_or_shadow(self):
        audit_turn, timed = _make_panel(
            [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
            [1_472_000_000, 1_472_000_000, 1_472_000_000, 1_472_000_000],
        )
        mutations = [
            ("token_sha256", lambda a, t: t[2].update(token_sha256=_digest("f"))),
            ("text_sha256", lambda a, t: t[3].update(text_sha256=_digest("e"))),
            ("sentence_sha256", lambda a, t: t[5]["sentence_sha256"].__setitem__(0, _digest("d"))),
            ("offer_after", lambda a, t: t[2].update(offer_after=33)),
            ("signature_sha256", lambda a, t: t[8].update(signature_sha256=_digest("a"))),
            ("pcm_sha256", lambda a, t: t[2].update(pcm_sha256=_digest("b"))),
            ("frames", lambda a, t: t[2].update(frames=contract.FRAMES - 1)),
            ("wav_readback", lambda a, t: t[2].update(wav_readback=False)),
            ("projected_stall", lambda a, t: t[5]["ns"].update(projected_stall=1_000_000)),
            ("verify_shadow", lambda a, t: a["mtp"]["shadow"].update(rows=75)),
            ("mtp_retirement_and_trajectory", lambda a, t: t[2]["mtp"].update(retire_count=0)),
            ("mtp_retirement_and_trajectory", lambda a, t: t[2]["mtp"].update(shadow={})),
        ]
        for expected_check, mutate in mutations:
            a_copy, t_copy = deepcopy(audit_turn), deepcopy(timed)
            mutate(a_copy, t_copy)
            res = score.assess(a_copy, t_copy)
            self.assertFalse(res["equivalence"]["passed"], expected_check)
            self.assertIn(expected_check, res["equivalence"]["failed"])
            self.assertFalse(res["passed"])
            self.assertEqual(res["decision"], "equivalence_fail")

    def test_verify_wave_file_checks_exact_pcm_and_rejects_corruption(self):
        with TemporaryDirectory() as tmp:
            wav_path = Path(tmp).resolve() / "0-preview.wav"
            pcm = np.linspace(-0.25, 0.25, contract.FRAMES, dtype=np.float32)
            wav_sha, pcm_sha = _write_float32_wav(wav_path, pcm)
            info = score.verify_wave_file(wav_path, pcm_sha)
            self.assertEqual(info["wave_sha256"], wav_sha)
            self.assertEqual(info["pcm_sha256"], pcm_sha)
            self.assertEqual(info["frames"], contract.FRAMES)
            with self.assertRaises(ValueError):
                score.verify_wave_file(wav_path, _digest("0"))


class LatencyScoringTests(TestCase):
    def test_passing_case_minus_205ms_and_1472ms_passes_all_gates(self):
        audit_turn, timed = _make_panel(
            [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
            [1_472_000_000, 1_472_000_000, 1_472_000_000, 1_472_000_000],
        )
        res = score.assess(audit_turn, timed)
        self.assertTrue(res["passed"])
        self.assertEqual(res["decision"], "pass")
        self.assertEqual(res["failed"], [])
        lat = res["latency"]
        self.assertEqual(lat["all_earlier_count"], 4)
        self.assertLessEqual(lat["paired_median_vs_tiles_ns"], -80_000_000)
        self.assertLessEqual(lat["paired_median_vs_control_ns"], -200_000_000)
        self.assertAlmostEqual(lat["paired_median_vs_control_ns"] / 1e6, -204.872125, places=3)
        self.assertEqual(lat["tiles_clip_warm_median_ns"], 1_472_000_000)
        self.assertFalse(res["strict_reference"]["warm_median_under_1200ms"])
        self.assertEqual(res["strict_reference"]["turns_under_1200ms"], 0)

    def test_strict_under_1200ms_reported_separately(self):
        audit_turn, timed = _make_panel(
            [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
            [1_180_000_000, 1_190_000_000, 1_185_000_000, 1_195_000_000],
        )
        res = score.assess(audit_turn, timed)
        self.assertTrue(res["passed"])
        self.assertEqual(res["decision"], "pass_strict")
        self.assertTrue(res["strict_reference"]["warm_median_under_1200ms"])
        self.assertTrue(res["strict_reference"]["all_four_under_1200ms"])
        self.assertEqual(res["strict_reference"]["turns_under_1200ms"], 4)

    def test_failing_latency_cases_caught_by_specific_gates(self):
        audit_turn, timed = _make_panel(
            [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
            [1_460_000_000, 1_565_000_000, 1_460_000_000, 1_460_000_000],
        )
        res = score.assess(audit_turn, timed)
        self.assertFalse(res["passed"])
        self.assertEqual(res["decision"], "latency_fail")
        self.assertFalse(res["latency"]["gates"]["all_earlier"])
        self.assertEqual(res["latency"]["all_earlier_count"], 3)

        audit_turn, timed = _make_panel(
            [1_530_000_000, 1_520_000_000, 1_525_000_000, 1_530_000_000],
            [1_470_000_000, 1_470_000_000, 1_470_000_000, 1_470_000_000],
        )
        res = score.assess(audit_turn, timed)
        self.assertFalse(res["passed"])
        self.assertFalse(res["latency"]["gates"]["paired_vs_tiles"])
        self.assertTrue(res["latency"]["gates"]["paired_vs_control"])

        audit_turn, timed = _make_panel(
            [1_580_000_000, 1_575_000_000, 1_578_000_000, 1_585_000_000],
            [1_485_000_000, 1_485_000_000, 1_485_000_000, 1_485_000_000],
        )
        res = score.assess(audit_turn, timed)
        self.assertFalse(res["passed"])
        self.assertTrue(res["latency"]["gates"]["paired_vs_tiles"])
        self.assertFalse(res["latency"]["gates"]["paired_vs_control"])
        self.assertTrue(res["latency"]["gates"]["warm_median"])

        audit_turn, timed = _make_panel(
            [1_610_000_000, 1_610_000_000, 1_610_000_000, 1_610_000_000],
            [1_495_000_000, 1_495_000_000, 1_495_000_000, 1_495_000_000],
        )
        res = score.assess(audit_turn, timed, d56_control_ns=(1_710_000_000, 1_710_000_000, 1_710_000_000, 1_710_000_000))
        self.assertFalse(res["passed"])
        self.assertFalse(res["latency"]["gates"]["warm_median"])
        self.assertTrue(res["latency"]["gates"]["paired_vs_control"])


class SyntheticStageEndToEndTests(TestCase):
    def test_synthetic_stage_end_to_end_cross_platform(self):
        with TemporaryDirectory() as tmp:
            env_patch = {
                "MLX_ENABLE_TF32": "0",
                "D62_SYNTHETIC_SUBTEST": "1",
            }
            with patch.dict(os.environ, env_patch):
                record = guard.execute("synthetic", output_root=Path(tmp).resolve(), portable=True)
            stage_dir = Path(tmp).resolve() / "synthetic"
            self.assertTrue((stage_dir / "admission.json").is_file())
            self.assertTrue((stage_dir / "receipt.json").is_file())
            self.assertTrue((stage_dir / "guard.json").is_file())
            self.assertEqual(record["status"], "complete")
            self.assertFalse(record["inference"])
            self.assertEqual(record["asr_capacity_frozen"], 4)
            self.assertEqual(record["asr_capacity_target"], 8)
            self.assertEqual(len(record["compiled"]), 6)
            self.assertEqual(decode_d48_lane.CAPACITY, 4)
            self.assertEqual(decode_d48_metrics.CAPACITY, 4)

    def test_score_collect_writes_and_verifies_result_with_wave_readbacks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for stage in ("synthetic", "run"):
                (root / stage).mkdir(parents=True)
                (root / stage / "guard.json").write_text("{}\n")
            run_dir = root / "run"
            (run_dir / "audit_replies").mkdir()
            (run_dir / "replies").mkdir()
            pcm = np.linspace(-0.2, 0.2, contract.FRAMES, dtype=np.float32)
            audit_wav_sha, pcm_sha = _write_float32_wav(run_dir / "audit_replies/0-preview.wav", pcm)
            wav_shas = [
                _write_float32_wav(run_dir / f"replies/{i}-preview.wav", pcm)[0]
                for i in range(len(contract.ORDER))
            ]
            audit_turn, timed = _make_panel(
                [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
                [1_472_000_000, 1_472_000_000, 1_472_000_000, 1_472_000_000],
            )
            audit_turn.update(pcm_sha256=pcm_sha, wave_sha256=audit_wav_sha)
            for i, turn in enumerate(timed):
                turn.update(pcm_sha256=pcm_sha, wave_sha256=wav_shas[i])
            spec = contract.protocol()
            expected = {
                "token_sha256": spec["authority"]["token_sha256"],
                "signature_sha256": spec["authority"]["signature_sha256"],
                "pcm_sha256": pcm_sha,
            }
            summary = score.assess(audit_turn, timed, expected=expected, verify_files=True, run_root=run_dir)
            self.assertTrue(summary["passed"])
            costs = {"wall_ns": 100, "process_cpu_ns": 50, "children_cpu_ns": 10, "peak_rss_bytes": 1000, "peak_child_rss_bytes": 0}
            history = {
                "synthetic": (costs | {"tests": 15}, {"receipt": _digest("1"), "combined": 2000}),
                "run": (costs | {
                    "asr_queue_capacity": 8,
                    "mtp_setup": {"clip_vocab": CLIP, "target_vocab": VOCAB},
                    "allocator": {
                        "limit_restored": True,
                        "cache_limit_bytes": contract.CACHE_LIMIT_BYTES,
                        "after_clear": {"cache_bytes": 0, "active_bytes": 1024},
                    },
                    "audit_turn": audit_turn,
                    "timed_turns": timed,
                    "summary": summary,
                }, {"receipt": _digest("2"), "combined": 4000}),
            }
            fake_spec = deepcopy(spec)
            fake_spec["authority"]["pcm_sha256"] = pcm_sha
            result_path = root / "result.json"
            score_report = {}
            verify_report = {}
            with patch.object(score, "protocol", return_value=fake_spec):
                result = score.collect(history, score_report, write_result=True, output_root=root, result_path=result_path)
                self.assertTrue(result_path.is_file())
                self.assertTrue(score_report["passed"])
                self.assertEqual(score_report["decision"], "pass")
                score.collect(history, verify_report, write_result=False, output_root=root, result_path=result_path)
                self.assertEqual(verify_report["result_sha256"], score_report["result_sha256"])
                self.assertEqual(result["asr_queue_capacity"], 8)
