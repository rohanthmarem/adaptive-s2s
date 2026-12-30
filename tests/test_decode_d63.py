from __future__ import annotations

import os
import struct
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter_ns
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from inkling_duplex.sentence_preview import GAP, STOPS, _Call
from inkling_duplex.tone_reply import ToneReplies
from scripts import decode_d48_lane, decode_d48_metrics
from scripts.decode_d58.audit import verify_shadow
from scripts.decode_d58.policy import CLIP, VOCAB, Branch
from scripts.decode_d59.audio import describe
from scripts.decode_d59.dispatch import Delivery
from scripts.decode_d63 import clause, contract, guard, mtp, runner, score
from scripts.reasoning_audio_repair.common import Rejected, pin, sha


def _digest(ch):
    return ch * 64


def _waveform(sizes, amplitude=0.005):
    parts = [np.full(size, amplitude, dtype=np.float32) for size in sizes]
    chunks = []
    for i, part in enumerate(parts):
        if i:
            chunks.append(np.zeros(contract.GAP, dtype=np.float32))
        chunks.append(part)
    pcm = np.concatenate(chunks)
    segments = [
        {
            "text": _digest(hex(i + 2)[2:]),
            "words": 5,
            "frames": len(part),
            "pcm": sha(part),
            "leading_zeros": 0,
        }
        for i, part in enumerate(parts)
    ]
    return pcm, segments, describe(pcm, segments)


def _write_float32_wav(path, pcm):
    data = pcm.astype("<f4", copy=False).tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, contract.RATE, 4 * contract.RATE, 4, 32)
    fact = struct.pack("<I", len(pcm))
    body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"fact"
        + struct.pack("<I", len(fact))
        + fact
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )
    payload = b"RIFF" + struct.pack("<I", len(body)) + body
    Path(path).write_bytes(payload)
    return sha(payload), sha(data)


def _panel_waveforms():
    native_sizes = [229_376, 65_024, 81_408, 48_128]
    clause_sizes = [100_000, 129_376, 65_024, 81_408, 48_128]
    native_pcm, native_segs, native_desc = _waveform(native_sizes)
    clause_pcm, clause_segs, clause_desc = _waveform(clause_sizes)
    for i in range(3):
        clause_segs[i + 2]["text"] = native_segs[i + 1]["text"]
    clause_segs[0]["text"] = _digest("a")
    clause_segs[1]["text"] = _digest("b")
    return (native_pcm, native_segs, native_desc), (clause_pcm, clause_segs, clause_desc)


def _make_turn(
    index,
    d63_arm,
    ready_ns,
    *,
    native_bundle,
    clause_bundle,
    is_audit=False,
    decision_ns=None,
    d2r_ns=None,
    last_offset_ns=810_000_000,
    stall_ns=0,
    stall_no_pause_ns=0,
):
    auth = contract.protocol()["authority"]
    is_clause = d63_arm == "tiles_clip_clause"
    native_pcm, native_segs, native_desc = native_bundle
    clause_pcm, clause_segs, clause_desc = clause_bundle
    if decision_ns is None:
        decision_ns = ready_ns - (15_000_000 if is_clause else 260_000_000)
    if d2r_ns is None:
        d2r_ns = ready_ns - decision_ns
    traj = _digest("c") if is_clause else pin([])
    mtp_data = {
        "arm": "clip" if is_clause else "native",
        "budget": contract.FULL_TURN_BUDGET if is_clause else 0,
        "full_turn": is_clause,
        "preview_retire_calls": 0,
        "paired_calls": 151 * 42 if is_clause else 0,
        "trajectory_sha256": traj,
    }
    if is_clause:
        mtp_data["retired_at"] = contract.TOTAL
        mtp_data["retire_reason"] = "eos"
        mtp_data["counts"] = {
            "attempts": 42,
            "hits": 26,
            "matches": 26,
            "post_offer_attempts": 34,
            "post_natural_attempts": 21,
            "last_check_after": 67,
        }
    if is_audit:
        lost = 42 - 26
        rows = contract.TOTAL + lost
        mtp_data["shadow"] = {
            "rows": rows,
            "logits": rows * VOCAB,
            "hidden_positions": rows + contract.PROMPT - 1,
            "state_tensors": (rows + contract.TOTAL) * 48,
            "commits": contract.TOTAL,
            "discards": lost,
            "invalidations": 1,
            "finite": True,
            "released": True,
        }
        mtp_data["common"] = {
            "both": 26,
            "clip_only": 0,
            "full_only": 0,
            "neither": 16,
            "full_outside": 1,
            "target_outside": 0,
        }
    native_sentence_hashes = [seg["text"] for seg in native_segs]
    record = {
        "index": index,
        "d63_arm": d63_arm,
        "variant": "clause" if is_clause else "tiles",
        "audit": is_audit,
        "mode": "preview",
        "arm": "worker",
        "token_sha256": auth["token_sha256"],
        "text_sha256": _digest("1"),
        "sentence_sha256": list(native_sentence_hashes),
        "offer_after": 14 if is_clause else contract.OFFER,
        "signature_sha256": auth["signature_sha256"],
        "pcm_sha256": sha(clause_pcm) if is_clause else sha(native_pcm),
        "frames": len(clause_pcm) if is_clause else len(native_pcm),
        "sample_rate": contract.RATE,
        "segments": deepcopy(clause_segs if is_clause else native_segs),
        "wav_readback": True,
        "wave_sha256": _digest("9"),
        "words_sha256": auth["words_sha256"],
        "counts": {"peak_inflight": 6, "peak_reserved": 6},
        "ns": {
            "end_to_decision": decision_ns,
            "decision_to_ready": d2r_ns,
            "end_to_ready": ready_ns,
            "end_to_last_release": ready_ns + last_offset_ns,
            "projected_stall": stall_ns,
        },
        "mtp": mtp_data,
        "audio_desc": deepcopy(clause_desc if is_clause else native_desc),
        "retained_mlx_delta_bytes": 1024,
    }
    if is_clause:
        record.update(
            selection={
                "route": "clause",
                "reason": "clause",
                "prefix_after": 14,
                "natural_after": contract.OFFER,
                "prefix_sha256": clause_segs[0]["text"],
                "natural_sha256": native_sentence_hashes[0],
                "pieces_sha256": [seg["text"] for seg in clause_segs],
            },
            natural_marker_ns=620_000_000,
            render_signature_sha256=_digest("d"),
            clause_dimensions_sha256=_digest("e"),
            stall_without_new_pause_ns=stall_no_pause_ns,
        )
    return record


def _make_panel(tiles_ready_ns, clause_ready_ns, *, cold_ready_ns=1_620_000_000):
    native_bundle, clause_bundle = _panel_waveforms()
    audit_turn = _make_turn(
        0,
        "tiles_clip_clause",
        clause_ready_ns[0],
        native_bundle=native_bundle,
        clause_bundle=clause_bundle,
        is_audit=True,
    )
    timed = [None] * len(contract.ORDER)
    timed[0] = _make_turn(0, "tiles", cold_ready_ns, native_bundle=native_bundle, clause_bundle=clause_bundle)
    for slot, (a, b) in enumerate(contract.PAIRS):
        timed[a] = _make_turn(
            a, "tiles", tiles_ready_ns[slot], native_bundle=native_bundle, clause_bundle=clause_bundle
        )
        timed[b] = _make_turn(
            b, "tiles_clip_clause", clause_ready_ns[slot], native_bundle=native_bundle, clause_bundle=clause_bundle
        )
    expected = {
        "token_sha256": contract.protocol()["authority"]["token_sha256"],
        "signature_sha256": contract.protocol()["authority"]["signature_sha256"],
        "pcm_sha256": sha(native_bundle[0]),
    }
    return audit_turn, timed, expected, native_bundle, clause_bundle


def _asr_block(size=1280):
    raw_bytes = np.zeros(size, dtype="<f4").tobytes()
    return np.frombuffer(raw_bytes, dtype="<f4")


class _FakeBoundary:
    def __init__(self):
        self.live = True
        self.proposal = None
        self.prefix = None
        self.repeats = 0
        self.special = frozenset({19})

    def current(self):
        return self.live

    def open_for(self, token):
        return not self.repeats and token < 248044 and token not in self.special


class _FakeTarget:
    vocab = VOCAB
    _text = object()

    def __init__(self, boundary, tokens):
        self.boundary = boundary
        self.tokens = list(tokens)
        self.commits = []
        self.transitions = []
        self.closed = False
        self.rows = 0

    def _emit(self, idx, history):
        self.rows += 1
        self.transitions.append(tuple(history))
        tok = self.tokens[idx]
        return Branch(tok, tuple(history), [list(history), len(history), tuple(history[-3:])])

    def prefill(self, tokens, cache):
        return self._emit(0, list(tokens))

    def single(self, token, cache):
        idx = len(self.commits)
        return self._emit(idx, cache[0] + [token])

    def pair(self, token, draft, cache):
        idx = len(self.commits)
        first = self._emit(idx, cache[0] + [token])
        second_idx = min(idx + 1, len(self.tokens) - 1)
        second = self._emit(second_idx, first.state[0] + [draft])
        return first, second

    def committed(self, branch, cache):
        self.commits.append((tuple(cache[0]), cache[1], cache[2]))

    def close(self):
        self.closed = True


class _FakeDraft:
    width = CLIP

    def __init__(self, guesses):
        self.guesses = deque(guesses)
        self.closed = False
        self.cache = object()

    def next_id(self, shifts):
        return self.guesses.popleft()

    def close(self):
        self.closed = True
        self.cache = None


class ProtocolAndGuardTests(TestCase):
    def test_protocol_registers_d63_contract_and_gates(self):
        spec = contract.protocol()
        self.assertEqual(spec["study"], "D63")
        self.assertEqual(spec["asr_queue_capacity"], 8)
        self.assertEqual(spec["attempts"]["order"], ["synthetic", "run", "score", "verify"])
        self.assertEqual(
            spec["limits"],
            {
                "synthetic": [256, 45],
                "run": [6144, 360],
                "score": [256, 60],
                "verify": [256, 60],
            },
        )
        self.assertEqual(spec["panel"]["order"], list(contract.ORDER))
        self.assertEqual(spec["panel"]["pairs"], [[1, 2], [4, 3], [6, 5], [7, 8]])
        self.assertTrue(spec["panel"]["audit_before_timed"])
        self.assertEqual(spec["panel"]["audit_arm"], "tiles_clip_clause")
        self.assertEqual(spec["panel"]["mtp_budget"], 50)
        self.assertTrue(spec["panel"]["mtp_full_turn"])
        self.assertFalse(spec["panel"]["mtp_retire_at_offer"])
        self.assertFalse(spec["input"]["frozen_d48_modified"])

    def test_m5_guard_floors_match_d56_d61_d62(self):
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


class FullTurnMtpTests(TestCase):
    def test_full_turn_guide_continues_past_offer_through_token_69_and_closes_at_eos(self):
        tokens = [100 + i for i in range(68)] + [STOPS[0]]
        guesses = []
        cursor = 1
        while cursor < len(tokens):
            if cursor % 3 == 0:
                guesses.append(999)
                cursor += 1
            else:
                guesses.append(tokens[cursor] if tokens[cursor] < CLIP else 1)
                cursor += 2 if tokens[cursor] < CLIP else 1
        boundary = _FakeBoundary()
        target = _FakeTarget(boundary, tokens)
        draft = _FakeDraft(guesses)
        guide = mtp.FullTurnGuide(target, draft, boundary, STOPS, 192, budget=contract.FULL_TURN_BUDGET)
        cache = [None, None, None]
        prompt = list(range(10, 54))
        observed = []
        for step in range(len(tokens)):
            if step == 14:
                boundary.prefix = "first clause,"
            if step == 34:
                boundary.proposal = "first sentence."
            tok = guide._decision(prompt if not observed else [observed[-1]], cache, None)
            observed.append(tok)
        self.assertEqual(observed, tokens)
        self.assertTrue(guide.terminal)
        self.assertTrue(guide.disabled)
        self.assertEqual(guide.retired_at, 69)
        self.assertEqual(guide.retire_reason, "eos")
        self.assertGreater(guide.attempts, 20)
        self.assertLessEqual(guide.attempts, contract.FULL_TURN_BUDGET)
        self.assertTrue(any(c["after"] >= 34 for c in guide.checks))
        self.assertTrue(draft.closed)
        self.assertIsNone(guide.pending)
        self.assertEqual(guide.shifts, [])
        mtp.verified_full_turn_path(observed, guide, CLIP, budget=contract.FULL_TURN_BUDGET)
        guide.close()
        self.assertTrue(guide.closed)
        self.assertTrue(target.closed)
        self.assertIsNone(guide.cache)

        lost = guide.attempts - guide.hits
        rows = contract.TOTAL + lost
        shadow = {
            "rows": rows,
            "logits": rows * VOCAB,
            "hidden_positions": rows + contract.PROMPT - 1,
            "state_tensors": (rows + contract.TOTAL) * 48,
            "commits": contract.TOTAL,
            "discards": lost,
            "invalidations": 1,
            "finite": True,
            "released": True,
        }
        verify_shadow(shadow, {"attempts": guide.attempts, "hits": guide.hits})

    def test_full_turn_budget_50_and_debt_limit(self):
        self.assertTrue(mtp.permitted_full_turn(49, 20, budget=50))
        self.assertFalse(mtp.permitted_full_turn(50, 20, budget=50))
        self.assertTrue(mtp.permitted_full_turn(9, 0, budget=50))
        self.assertFalse(mtp.permitted_full_turn(10, 0, budget=50))
        self.assertTrue(mtp.permitted_full_turn(25, 8, budget=50))

        tokens = [100 + i for i in range(68)] + [STOPS[0]]
        boundary = _FakeBoundary()
        target = _FakeTarget(boundary, tokens)
        draft = _FakeDraft([999] * 15)
        guide = mtp.FullTurnGuide(target, draft, boundary, STOPS, 192, budget=50)
        cache = [None, None, None]
        observed = []
        for _ in range(len(tokens)):
            observed.append(guide._decision([1, 2, 3] if not observed else [observed[-1]], cache, None))
        self.assertEqual(guide.attempts, 10)
        self.assertEqual(guide.hits, 0)
        self.assertEqual(guide.retire_reason, "debt")
        self.assertEqual(guide.kinds[-1], "single")
        guide.close()

    def test_full_turn_measured_validates_schedule_and_rejects_premature_stop(self):
        steps = [[i * 10_000_000, i * 10_000_000 + 8_000_000] for i in range(69)]
        checks = []
        cursor = 1
        shift = 44
        while cursor < 69:
            match = (cursor % 2 == 1) and (cursor + 1 < 69)
            used = match
            checks.append(
                {
                    "after": cursor,
                    "shift": shift,
                    "match": match,
                    "used": used,
                    "draft_ns": 1_000_000,
                    "verify_ns": 4_000_000,
                    "draft_cpu_ns": 500_000,
                    "verify_cpu_ns": 2_000_000,
                }
            )
            cursor += 1 + used
            shift = 1 + used
        row = {
            "arm": "clip",
            "status": "accepted",
            "terminal": "stop",
            "generated": 69,
            "offer_after": 14,
            "wall_ns": 720_000_000,
            "cpu_ns": 500_000_000,
            "decision_ns": 700_000_000,
            "offer_ns": steps[13][1] + 500_000,
            "draft_vocab": CLIP,
            "target_vocab": VOCAB,
            "identity_sha256": _digest("a"),
            "trajectory_sha256": _digest("b"),
            "steps_ns": steps,
            "checks": checks,
        }
        counts = mtp.full_turn_measured(row, budget=50)
        self.assertEqual(counts["attempts"], len(checks))
        self.assertGreater(counts["post_natural_attempts"], 0)
        self.assertGreaterEqual(counts["last_check_after"], 34)
        self.assertEqual(counts["singles"], 0)

        truncated = deepcopy(row)
        truncated["checks"] = checks[:15]
        with self.assertRaisesRegex(ValueError, "premature_decline"):
            mtp.full_turn_measured(truncated, budget=50)

    def test_full_turn_streams_open_for_ignores_proposal_and_prefix(self):
        fake_agent = SimpleNamespace(special=frozenset({19}))
        req = SimpleNamespace(
            proposal=SimpleNamespace(sentence="First sentence.", after_ids=34),
            repeats=0,
            observed=list(range(40)),
            session=SimpleNamespace(agent=fake_agent),
            turn=SimpleNamespace(_current=lambda: True),
        )
        streams = mtp.FullTurnStreams(None, None, None, req, "clip", False, budget=50)
        self.assertTrue(streams.open_for(123))
        self.assertFalse(streams.open_for(19))
        self.assertFalse(streams.open_for(248044))
        req.repeats = 1
        self.assertFalse(streams.open_for(123))


class ClauseDispatchAndAudioTests(TestCase):
    def test_clause_request_triggers_before_natural_head_with_full_turn_approval_and_zero_retire(self):
        parts = (
            "We can",
            " discuss this after lunch,",
            " then",
            " decide together.",
            " Tomorrow",
            " works.",
        )

        class FakeVocab:
            all_special_ids = (*STOPS, 233)

            def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
                return "".join(parts[i] for i in ids)

        class FakeStream:
            def __init__(self, ids):
                self.ids = ids
                self.closed = False

            @contextmanager
            def stream(self, prompt, code, stops, cap):
                try:
                    yield self._events()
                finally:
                    self.closed = True

            def _events(self):
                for i, tok in enumerate(self.ids):
                    stop = tok in STOPS
                    yield SimpleNamespace(
                        index=i,
                        token_id=tok,
                        is_stop=stop,
                        finish_reason="stop" if stop else None,
                    )

        class InlinePool:
            def submit(self, fn, work):
                fut = Future()
                fut.set_result(fn(work))
                return fut

        class TiledFakeVoice:
            def __init__(self):
                self.jobs = []

            def render(self, work):
                work.start = perf_counter_ns()
                work.samples = np.full(1024, 0.01 * (len(self.jobs) + 1), dtype=np.float32)
                work.end = perf_counter_ns()
                work.calls.append(_Call(work.text, work.start, work.end, work.samples))
                self.jobs.append({"text": work.text, "preview": work.preview, "tiled": work.preview})

            def cancel(self):
                pass

        vocab = FakeVocab()
        generator = FakeStream([0, 1, 2, 3, 4, 5, STOPS[0]])
        agent = ToneReplies(None, None, generator, None, vocab, STOPS, None, control="text")
        voice = TiledFakeVoice()
        session = SimpleNamespace(agent=agent, voice=voice, pool=InlinePool())
        trial = clause.ClipClauseRequest(session, "preview", Delivery())
        delivery = trial.run([1], 0)
        self.assertEqual(delivery["status"], "accepted")
        self.assertEqual(trial.preview_retire_calls, 0)
        self.assertEqual(trial.choice.route, "clause")
        self.assertEqual(trial.choice.reason, "clause")
        self.assertEqual(delivery["offer_after"], 3)
        self.assertEqual(trial.note()["natural_after"], 5)
        self.assertLess(delivery["offer_after"], trial.note()["natural_after"])
        self.assertIsNotNone(trial.offer_ns)
        self.assertLess(trial.offer_ns, trial.natural_marker_ns)
        self.assertLessEqual(trial.natural_marker_ns, delivery["decision_ns"])
        self.assertTrue(all(t >= delivery["decision_ns"] for t in delivery["audio"]["release_ns"]))
        self.assertEqual(delivery["audio"]["projected_stall_ns"], 0)
        self.assertEqual(
            [j["text"] for j in voice.jobs],
            ["We can discuss this after lunch,", "then decide together.", "Tomorrow works."],
        )
        self.assertEqual([j["tiled"] for j in voice.jobs], [True, False, False])
        self.assertEqual(delivery["audio"]["frames"], 3 * 1024 + 2 * GAP)
        self.assertTrue(generator.closed)

    def test_forced_cut_is_rejected_as_natural_fallback(self):
        parts = (" ".join(["and"] * 18), " we continue.", " Good.")

        class FakeVocab:
            all_special_ids = (*STOPS, 233)

            def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
                return "".join(parts[i] for i in ids)

        class FakeStream:
            @contextmanager
            def stream(self, prompt, code, stops, cap):
                yield (
                    SimpleNamespace(
                        index=i,
                        token_id=tok,
                        is_stop=tok in STOPS,
                        finish_reason="stop" if tok in STOPS else None,
                    )
                    for i, tok in enumerate([0, 1, 2, STOPS[0]])
                )

        class InlinePool:
            def submit(self, fn, work):
                fut = Future()
                fut.set_result(fn(work))
                return fut

        class FakeVoice:
            def render(self, work):
                work.start = perf_counter_ns()
                work.samples = np.full(1024, 0.01, dtype=np.float32)
                work.end = perf_counter_ns()
                work.calls.append(_Call(work.text, work.start, work.end, work.samples))

            def cancel(self):
                pass

        agent = ToneReplies(None, None, FakeStream(), None, FakeVocab(), STOPS, None, control="text")
        session = SimpleNamespace(agent=agent, voice=FakeVoice(), pool=InlinePool())
        trial = clause.ClipClauseRequest(session, "preview", Delivery())
        trial.run([1], 0)
        self.assertEqual(trial.choice.route, "natural")
        self.assertEqual(trial.choice.reason, "forced")

    def test_clause_audio_check_accepts_clean_split_and_rejects_jump_clipping_duration_and_tail_drift(self):
        spec = contract.protocol()
        (_, _, stock_desc), (clause_pcm, clause_segs, clause_desc) = _panel_waveforms()
        res = clause.clause_audio_check(stock_desc, clause_desc, spec)
        self.assertTrue(res["passed"])
        self.assertEqual(res["failed"], [])
        self.assertLess(res["total_duration_change_percent"], 5.0)

        bad_jump_pcm = clause_pcm.copy()
        bad_jump_segs = deepcopy(clause_segs)
        bad_jump_pcm[99_999] = 0.05
        bad_jump_segs[0]["pcm"] = sha(bad_jump_pcm[:100_000])
        bad_jump = clause.clause_audio_check(stock_desc, describe(bad_jump_pcm, bad_jump_segs), spec)
        self.assertFalse(bad_jump["passed"])
        self.assertIn("boundaries", bad_jump["failed"])

        bad_clip_pcm = clause_pcm.copy()
        bad_clip_segs = deepcopy(clause_segs)
        bad_clip_pcm[50_000] = 1.05
        bad_clip_segs[0]["pcm"] = sha(bad_clip_pcm[:100_000])
        bad_clip = clause.clause_audio_check(stock_desc, describe(bad_clip_pcm, bad_clip_segs), spec)
        self.assertFalse(bad_clip["passed"])
        self.assertIn("clipping", bad_clip["failed"])

        _, _, long_desc = _waveform([115_000, 140_000, 65_024, 81_408, 48_128])
        bad_dur = clause.clause_audio_check(stock_desc, long_desc, spec)
        self.assertFalse(bad_dur["passed"])
        self.assertIn("total_length", bad_dur["failed"])
        self.assertIn("head_length", bad_dur["failed"])

        _, _, bad_tail_desc = _waveform([100_000, 129_376, 65_024, 81_408, 48_127])
        with self.assertRaisesRegex(ValueError, "changed_suffix"):
            clause.clause_audio_check(stock_desc, bad_tail_desc, spec)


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

    def test_bound_capacity_admits_eight_ticks_and_restores_frozen_four(self):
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

        with runner.bind_asr_capacity(8):
            lane_bound = decode_d48_lane.Lane("worker", FakeEngine, _digest("0"), {})
            try:
                lane_bound.begin()
                lane_bound.push(_asr_block())
                self.assertTrue(started.wait(timeout=2))
                for _ in range(7):
                    lane_bound.push(_asr_block())
                self.assertEqual(lane_bound.log["peak_reserved"], 8)
                with self.assertRaisesRegex(Rejected, "asr_queue_full"):
                    lane_bound.push(_asr_block())
            finally:
                release.set()
                lane_bound.close()
        self.assertEqual(decode_d48_lane.CAPACITY, 4)


class EquivalenceAndLatencyGateTests(TestCase):
    def test_passing_1090ms_case_passes_strict_sub_1200ms_and_reports_breakdown(self):
        audit_turn, timed, expected, _, _ = _make_panel(
            [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
            [1_085_000_000, 1_090_000_000, 1_090_000_000, 1_098_000_000],
        )
        res = score.assess(audit_turn, timed, expected=expected)
        self.assertTrue(res["passed"])
        self.assertEqual(res["decision"], "pass_strict")
        self.assertEqual(res["failed"], [])
        self.assertTrue(res["equivalence"]["passed"])
        self.assertTrue(res["equivalence"]["audio_check"]["passed"])
        lat = res["latency"]
        self.assertEqual(lat["all_earlier_count"], 4)
        self.assertLessEqual(lat["paired_median_vs_tiles_ns"], -300_000_000)
        self.assertLessEqual(lat["paired_median_vs_control_ns"], -450_000_000)
        self.assertEqual(lat["tiles_clip_clause_warm_median_ns"], 1_090_000_000)
        self.assertTrue(lat["all_four_under_1200ms"])
        self.assertEqual(lat["tiles_clip_clause_end_to_decision_median_ns"], 1_075_000_000)
        self.assertEqual(lat["tiles_clip_clause_decision_to_ready_median_ns"], 15_000_000)
        self.assertTrue(res["strict_sub_1200ms"]["warm_median_under_1200ms"])
        self.assertTrue(res["strict_sub_1200ms"]["all_four_under_1200ms"])
        self.assertEqual(res["strict_sub_1200ms"]["turns_under_1200ms"], 4)
        self.assertEqual(res["strict_sub_1200ms"]["end_to_decision_median_ns"], 1_075_000_000)
        self.assertEqual(res["strict_sub_1200ms"]["decision_to_ready_median_ns"], 15_000_000)

    def test_warm_median_under_1200ms_with_one_turn_over_passes_as_non_strict_pass(self):
        audit_turn, timed, expected, _, _ = _make_panel(
            [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
            [1_160_000_000, 1_170_000_000, 1_180_000_000, 1_205_000_000],
        )
        res = score.assess(audit_turn, timed, expected=expected)
        self.assertTrue(res["passed"])
        self.assertEqual(res["decision"], "pass")
        self.assertTrue(res["strict_sub_1200ms"]["warm_median_under_1200ms"])
        self.assertFalse(res["strict_sub_1200ms"]["all_four_under_1200ms"])
        self.assertEqual(res["strict_sub_1200ms"]["turns_under_1200ms"], 3)

    def test_failing_latency_gates_caught_individually(self):
        audit_turn, timed, expected, _, _ = _make_panel(
            [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
            [1_200_000_000, 1_200_000_000, 1_200_000_000, 1_200_000_000],
        )
        res = score.assess(audit_turn, timed, expected=expected)
        self.assertFalse(res["passed"])
        self.assertEqual(res["decision"], "latency_fail")
        self.assertFalse(res["latency"]["gates"]["warm_median"])
        self.assertTrue(res["latency"]["gates"]["paired_vs_tiles"])
        self.assertTrue(res["latency"]["gates"]["paired_vs_control"])

        audit_turn, timed, expected, _, _ = _make_panel(
            [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
            [1_090_000_000, 1_565_000_000, 1_090_000_000, 1_090_000_000],
        )
        res = score.assess(audit_turn, timed, expected=expected)
        self.assertFalse(res["passed"])
        self.assertFalse(res["latency"]["gates"]["all_earlier"])
        self.assertEqual(res["latency"]["all_earlier_count"], 3)

        audit_turn, timed, expected, _, _ = _make_panel(
            [1_440_000_000, 1_430_000_000, 1_435_000_000, 1_440_000_000],
            [1_180_000_000, 1_180_000_000, 1_180_000_000, 1_180_000_000],
        )
        res = score.assess(audit_turn, timed, expected=expected)
        self.assertFalse(res["passed"])
        self.assertFalse(res["latency"]["gates"]["paired_vs_tiles"])
        self.assertTrue(res["latency"]["gates"]["warm_median"])

        audit_turn, timed, expected, _, _ = _make_panel(
            [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
            [1_240_000_000, 1_240_000_000, 1_240_000_000, 1_240_000_000],
        )
        res = score.assess(audit_turn, timed, expected=expected)
        self.assertFalse(res["passed"])
        self.assertFalse(res["latency"]["gates"]["paired_vs_control"])
        self.assertFalse(res["latency"]["gates"]["warm_median"])

    def test_equivalence_rejects_every_corrupted_invariant(self):
        audit_turn, timed, expected, _, _ = _make_panel(
            [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
            [1_085_000_000, 1_090_000_000, 1_090_000_000, 1_098_000_000],
        )
        mutations = [
            ("token_sha256", lambda a, t: t[2].update(token_sha256=_digest("f"))),
            ("text_sha256", lambda a, t: t[3].update(text_sha256=_digest("e"))),
            ("sentence_sha256", lambda a, t: t[5]["sentence_sha256"].__setitem__(0, _digest("d"))),
            ("signature_sha256", lambda a, t: t[8].update(signature_sha256=_digest("a"))),
            ("clause_selection_no_forced_cuts", lambda a, t: t[2]["selection"].update(reason="forced")),
            ("clause_selection_no_forced_cuts", lambda a, t: t[2].update(offer_after=34)),
            ("tail_sentences_exact", lambda a, t: t[2]["segments"][2].update(pcm=_digest("0"))),
            ("clause_audio_quality", lambda a, t: a["audio_desc"].update(max_jump=0.05)),
            ("clause_audio_quality", lambda a, t: a["audio_desc"].update(clipping=2)),
            ("wav_readback", lambda a, t: t[2].update(wav_readback=False)),
            ("projected_stall", lambda a, t: t[5]["ns"].update(projected_stall=1_000_000)),
            ("projected_stall", lambda a, t: t[5].update(stall_without_new_pause_ns=500_000)),
            ("verify_shadow", lambda a, t: a["mtp"]["shadow"].update(rows=84)),
            ("full_turn_mtp", lambda a, t: t[2]["mtp"].update(preview_retire_calls=1)),
            ("full_turn_mtp", lambda a, t: t[2]["mtp"]["counts"].update(post_natural_attempts=0)),
            ("full_turn_mtp", lambda a, t: t[2]["mtp"].update(shadow={})),
        ]
        for expected_check, mutate in mutations:
            a_copy, t_copy = deepcopy(audit_turn), deepcopy(timed)
            mutate(a_copy, t_copy)
            res = score.assess(a_copy, t_copy, expected=expected)
            self.assertFalse(res["equivalence"]["passed"], expected_check)
            self.assertIn(expected_check, res["equivalence"]["failed"])
            self.assertFalse(res["passed"])
            self.assertEqual(res["decision"], "equivalence_fail")


class SyntheticAndCollectEndToEndTests(TestCase):
    def test_synthetic_stage_end_to_end_cross_platform(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            env_patch = {
                "MLX_ENABLE_TF32": "0",
                "D63_SYNTHETIC_SUBTEST": "1",
            }
            with patch.dict(os.environ, env_patch):
                record = guard.execute("synthetic", output_root=root, portable=True)
            stage_dir = root / "synthetic"
            self.assertTrue((stage_dir / "admission.json").is_file())
            self.assertTrue((stage_dir / "receipt.json").is_file())
            self.assertTrue((stage_dir / "guard.json").is_file())
            self.assertEqual(record["status"], "complete")
            self.assertFalse(record["inference"])
            self.assertEqual(record["asr_capacity_frozen"], 4)
            self.assertEqual(record["asr_capacity_target"], 8)
            self.assertEqual(len(record["compiled"]), 8)
            self.assertEqual(decode_d48_lane.CAPACITY, 4)
            self.assertEqual(decode_d48_metrics.CAPACITY, 4)

    def test_score_collect_writes_and_verifies_result_with_per_chunk_wave_readbacks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for stage in ("synthetic", "run"):
                (root / stage).mkdir(parents=True)
                (root / stage / "guard.json").write_text("{}\n")
            run_dir = root / "run"
            (run_dir / "audit_replies").mkdir()
            (run_dir / "replies").mkdir()
            audit_turn, timed, expected, (native_pcm, _, _), (clause_pcm, _, _) = _make_panel(
                [1_580_000_000, 1_560_000_000, 1_568_000_000, 1_577_000_000],
                [1_085_000_000, 1_090_000_000, 1_090_000_000, 1_098_000_000],
            )
            audit_wav_sha, clause_pcm_sha = _write_float32_wav(run_dir / "audit_replies/0-preview.wav", clause_pcm)
            audit_turn.update(pcm_sha256=clause_pcm_sha, wave_sha256=audit_wav_sha)
            native_pcm_sha = None
            for i, turn in enumerate(timed):
                pcm = clause_pcm if turn["d63_arm"] == "tiles_clip_clause" else native_pcm
                wav_sha, pcm_sha = _write_float32_wav(run_dir / f"replies/{i}-preview.wav", pcm)
                turn.update(pcm_sha256=pcm_sha, wave_sha256=wav_sha)
                if turn["d63_arm"] == "tiles":
                    native_pcm_sha = pcm_sha
            expected["pcm_sha256"] = native_pcm_sha
            summary = score.assess(audit_turn, timed, expected=expected, verify_files=True, run_root=run_dir)
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["decision"], "pass_strict")
            costs = {
                "wall_ns": 100,
                "process_cpu_ns": 50,
                "children_cpu_ns": 10,
                "peak_rss_bytes": 1000,
                "peak_child_rss_bytes": 0,
            }
            history = {
                "synthetic": (costs | {"tests": 14}, {"receipt": _digest("1"), "combined": 2000}),
                "run": (
                    costs
                    | {
                        "asr_queue_capacity": 8,
                        "mtp_setup": {
                            "clip_vocab": CLIP,
                            "target_vocab": VOCAB,
                            "budget": contract.FULL_TURN_BUDGET,
                            "full_turn": True,
                        },
                        "allocator": {
                            "limit_restored": True,
                            "cache_limit_bytes": contract.CACHE_LIMIT_BYTES,
                            "after_clear": {"cache_bytes": 0, "active_bytes": 1024},
                        },
                        "audit_turn": audit_turn,
                        "timed_turns": timed,
                        "summary": summary,
                    },
                    {"receipt": _digest("2"), "combined": 4000},
                ),
            }
            fake_spec = deepcopy(contract.protocol())
            fake_spec["authority"]["pcm_sha256"] = native_pcm_sha
            result_path = root / "result.json"
            score_report = {}
            verify_report = {}
            with patch.object(score, "protocol", return_value=fake_spec):
                result = score.collect(
                    history, score_report, write_result=True, output_root=root, result_path=result_path
                )
                self.assertTrue(result_path.is_file())
                self.assertTrue(score_report["passed"])
                self.assertEqual(score_report["decision"], "pass_strict")
                score.collect(history, verify_report, write_result=False, output_root=root, result_path=result_path)
                self.assertEqual(verify_report["result_sha256"], score_report["result_sha256"])
                self.assertEqual(result["asr_queue_capacity"], 8)
                self.assertEqual(result["mtp_budget"], 50)
                self.assertTrue(result["mtp_full_turn"])
