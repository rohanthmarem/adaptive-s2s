import io
import struct
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts import decode_d45_results as check
from scripts.decode_d45_results import d42, d45, d46, encoded, sha


BASE = 9_876_543_210_000
PARTS = (np.array([0, 0.5], "<f4"), np.array([-0.25, 0.5], "<f4"))
PCM = np.concatenate([PARTS[0], np.zeros(check.GAP, "<f4"), PARTS[1]])
TEXTS = [sha(b"first"), sha(b"second")]
SIGNATURE = {
    "input_pcm_sha256": sha(b"input"), "input_samples": 2560, "speech_sha256": sha(b"cue"), "code": 2,
    "asr_sha256": sha(b"transcript"), "prompt_sha256": sha(b"prompt"), "prompt_tokens": 8,
    "token_sha256": sha(b"ids"), "generated_count": 3, "status": "candidate", "limited": False,
    "incomplete": False, "text_sha256": sha(b"answer"), "eligible": True, "sentence_sha256": TEXTS,
    "samples": len(PCM), "rate": 24000, "pcm_sha256": sha(PCM),
}
AUTHORITY = dict.fromkeys(d46.CHECKS, "pinned") | {"tensors": 335, "bytes": 1545692352}


def wav():
    fmt = struct.pack("<HHIIHH", 3, 1, 24000, 96000, 4, 32)
    body = b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"fact" + struct.pack("<II", 4, len(PCM))
    body += b"data" + struct.pack("<I", PCM.nbytes) + PCM.tobytes()
    return b"RIFF" + struct.pack("<I", len(body)) + body


def proof(name, digest):
    vm = {"ram": 9800, "diskpages": 6500, "out": 213185}
    return {
        "mode": name, "status": "pass", "receipt": digest, "limit": 6144, "samples": 260, "concurrent": 3,
        "elapsed": 28.0, "rss": 400, "physical": 330, "combined": 420, "return_code": 0, "empty_group": True,
        "initial": vm, "after": dict(vm), "swap_initial": [100, 904, 1], "swap_after": [90, 914, 1],
    }


def native():
    return SIGNATURE | {
        "first_token_s": 5e-9, "first_phrase_s": 30e-9, "phrases": 1, "repeated_trigrams": 0,
        "decoder_setup_s": 2e-9, "decoder_active_s": 16e-9, "decoder_elapsed_s": 20e-9,
    }


def work(start, stop, preview=False, count=1):
    calls = [[start + 1, stop - 1]] if count == 1 else [[44, 54], [60, 79]]
    return {
        "preview": preview, "released": True, "issued_ns": start - 1, "calls_ns": calls,
        "start_ns": start, "end_ns": stop, "wall_ns": stop - start, "thread_cpu_ns": 6,
        "creates": count, "create_ns": sum(b - a for a, b in calls), "generated_frames": 2 * count,
        "decoder_overlap_ns": 11 if preview else 0, "discard_ns": None,
    }


def trial(index, mode):
    if mode == "whole":
        jobs, release = [work(43, 82, count=2)], [90]
    elif mode == "split":
        jobs, release = [work(43, 55), work(63, 85)], [60, 90]
    else:
        jobs, release = [work(6, 28, True), work(48, 76)], [45, 80]
    return {
        "mode": mode, "origin_ns": BASE + 240 + index * 175, "warmup": index == 0, "decision_ns": 40,
        "status": "accepted", "native_status": "candidate", "prompt": SIGNATURE["prompt_sha256"], "code": 2,
        "generated": 3, "tokens": SIGNATURE["token_sha256"], "terminal": "stop", "text": SIGNATURE["text_sha256"],
        "repeats": 0, "first_repeat_at": None, "offer_after": 1 if mode == "preview" else None,
        "decoder": native(), "wall_ns": 100, "cpu_ns": 95, "steps_ns": [[1, 4], [7, 10], [12, 20]],
        "decoder_step_ns": 14, "first_id_ns": 4, "private_first_nonzero_ns": jobs[0]["end_ns"], "work": jobs,
        "audio": {
            "segments": [{"text": text, "words": 2, "frames": 2, "pcm": sha(part), "leading_zeros": 1 - i}
                         for i, (text, part) in enumerate(zip(TEXTS, PARTS))],
            "frames": len(PCM), "leading_zeros": 1, "nonzero": 3, "pcm": sha(PCM), "peak": 0.5,
            "rms": float(np.sqrt(np.mean(PCM.astype("d") ** 2))), "release_ns": release,
            "first_nonzero_ready_ns": release[0], "projected_first_nonzero_ns": release[0] + 10**9 // 24000,
            "projected_stall_ns": 0,
        },
    }


def stage(pid, start, end):
    return {
        "pid": pid, "launch_ns": BASE + start - 10, "begin_ns": BASE + start, "end_ns": BASE + end,
        "reaped_ns": BASE + end + 10, "exit_code": 0, "process_cpu_ns": 123, "peak_rss_bytes": 300,
        "peak_physical_bytes": 210,
    }


def model(name, previous):
    early, replay = name == "early", name == "replay"
    listen = stage(101, 20, 150) | {
        "runtime": "runtime", "recognized_ns": BASE + 120, "recognition_ns": 50, "cue_ready_ns": 10,
        "listener_setup_ns": 10, "asr_setup_ns": 10,
        "cue": SIGNATURE | {"tick_source": "replay" if replay else "stream", "encoder_finish_s": 5e-9},
        "recognition": {"blocks": 2, "push_s": 20e-9, "max_push_s": 12e-9, "finish_s": 10e-9, "over_80ms": 0},
    }
    decode = stage(102, 180, 2500 if early else 300) | {
        "context": check.CONTEXT, "language_setup_ns": 40, "request": native(),
        "loader": {
            "study": "D42", "plan_sha256": sha(d42.PLAN.read_bytes()), "input_pcm_sha256": d42.SMOKE,
            "slim_parity_blob": d42.PARITY, "limit_restored": True, "cache_limit_bytes": d42.CACHE_BYTES,
            "loaded": {"peak_active_bytes": 110},
            **{key: {"active_bytes": 100, "cache_bytes": 0, "peak_active_bytes": 110}
               for key in ("before_serving", "after_release", "after_clear")},
            "comparison": AUTHORITY | {"reference_ns": 15, "load_and_compare_ns": 10, "metal_peak_bytes": 110},
        },
    }
    stages = {"listen": listen, "decode": decode}
    row = {
        "study": "D45", "plan_sha256": "serial", "reference_sha256": previous, "status": "matched",
        "mode": "early" if early else "complete", "replay": replay, "external_guard_required": True, "playback": False,
        "started_ns": BASE, "admitted_ns": BASE + 5, "startup_ns": 65, "wall_ns": 3030 if early else 660,
        "coordinator_cpu_ns": 20, "children_cpu_ns": 600, "published_after_recognition_ns": 2700 if early else 500,
        "signature": SIGNATURE, "stages": stages, "private": "LEAK_SENTINEL",
    }
    speech = {"runtime": "runtime", "pcm_sha256": sha(PCM), "samples": len(PCM), "voice_warm_ns": 10}
    if early:
        decode.update(speech, pcm_verified_ns=BASE + 2000, output_run_index=3,
                      runs=[trial(i, mode) for i, mode in enumerate(d45.ORDER)])
    else:
        decode["decode_start_ns"] = BASE + 230
        decode["request"]["decision_ns"] = 40
        row["after_recognition_ns"] = {"decode_start": 110, "first_token": 115, "offer": 140, "first_nonzero_pcm": 265}
        stages["synthesize"] = stage(103, 330, 500) | speech | {
            "synthesis_start_ns": BASE + 350, "pcm_verified_ns": BASE + 450, "delivery": {
                "sample_rate": 24000, "first_offer_s": 3e-9, "first_elapsed_s": 2e-9, "generation_s": 2e-9,
                "first_submit_s": 4e-9, "first_synth_s": 5e-9, "first_pcm_s": 35e-9, "synthesis_s": 30e-9,
                "first_nonzero_pcm_s": 35e-9, "wall_s": 50e-9, "phrase_count": 1, "synth_count": 1,
                "cancelled": False, "backpressure": False,
            },
        }
    return row


def cast(index, previous, anchor, rows):
    row = model("stream", previous)
    arm = d46.ORDER[index]
    control = arm == "reference"
    row.update(study="D46", plan_sha256="cast", d45_sha256=anchor, previous_sha256=previous, arm=arm,
               index=index, published_after_recognition_ns=500 if control else 470)
    table = [sha(b"synthetic")] * 335
    row["stages"]["decode"].update(
        digests=table, digest_table_bytes=len(encoded(table)), digest_table_sha256=sha(encoded(table)),
        checkpoint_bytes=1746942600, checkpoint_hash_ns=4,
        cpu_reference_payload_bytes=1746882752 if control else 0, cpu_reference_postcast_bytes=1545692352 if control else 0,
    )
    row["elapsed_ns"] = d46.clocks(row)
    if index % 2:
        row["pair"] = d46.comparison(rows[-1], row, 15)
    return row


class ResultsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.enterContext(patch.object(d45, "OUTPUT", root / "serial"))
        self.enterContext(patch.object(d46, "OUTPUT", root / "cast"))
        baseline = {k: SIGNATURE[k] for k in d45.REQUEST + d45.AUDIO}
        reg = ("serial", "cast", baseline, "runtime", AUTHORITY)
        self.enterContext(patch.object(check, "registration", return_value=reg))

    def fixtures(self, change=None):
        def put(root, name, row):
            if change:
                change(name, row)
            folder = root / name
            folder.mkdir(parents=True, exist_ok=True)
            raw = encoded(row)
            (folder / "model.json").write_bytes(raw)
            (folder / "reply.wav").write_bytes(wav())
            (root / f"{name}_guard.json").write_bytes(encoded(proof(name, sha(raw))))
            return sha(raw)

        anchor = put(d45.OUTPUT, "stream", model("stream", None))
        replay = put(d45.OUTPUT, "replay", model("replay", anchor))
        put(d45.OUTPUT, "early", model("early", replay))
        previous, rows = anchor, []
        for index, name in enumerate(check.ABBA):
            row = cast(index, previous, anchor, rows)
            previous = put(d46.OUTPUT, name, row)
            rows.append(row)

    def test_complete_replay_and_public_allowlist(self):
        self.fixtures()
        serial, result = check.collect()
        self.assertEqual(serial["warm"]["median_first_nonzero_ready_ns"], {"whole": 90, "split": 60, "preview": 45})
        self.assertEqual([p["preview_minus_split_ns"]["first_nonzero_ready"] for p in serial["warm"]["paired"]], [-15, -15])
        self.assertEqual([p["reference_minus_sealed_ns"]["published_from_start"] for p in result["pairs"]], [30, 30])
        self.assertTrue(result["screen"])
        public = encoded([serial, result])
        for token in (str(BASE), "LEAK_SENTINEL", "origin_ns", "launch_ns", "text_sha256", "token_sha256",
                      "speech_sha256", TEXTS[0], "steps_ns", "out/decode", "reply.wav"):
            self.assertNotIn(token.encode(), public)

    def test_guard_receipt_link(self):
        self.fixtures()
        with (d45.OUTPUT / "early/model.json").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaises(ValueError):
            check.collect()

    def test_publication_and_verify_rebuild_inputs(self):
        self.fixtures()
        with (
            patch.object(d45, "PLAN", d45.OUTPUT / "plan.json"),
            patch.object(d46, "PLAN", d46.OUTPUT / "plan.json"),
            redirect_stdout(io.StringIO()),
        ):
            check.main(["--write"])
            check.main(["--verify"])
            result = d46.OUTPUT / "result.json"
            valid = result.read_bytes()
            result.write_bytes(valid + b" ")
            with self.assertRaisesRegex(ValueError, "aggregate_mismatch"):
                check.main(["--verify"])
            result.write_bytes(valid)
            (d45.OUTPUT / "replay/reply.wav").write_bytes(wav()[:-4])
            with self.assertRaises(ValueError):
                check.main(["--verify"])

    def test_wav_corruption(self):
        self.fixtures()
        path = d46.OUTPUT / "a2/reply.wav"
        for data in (wav()[:-4], wav()[:-1] + b"!", wav().replace(b"WAVE", b"XXXX")):
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                check.collect()

    def test_guard_constraints(self):
        for change in (
            {"combined": 6144 * 2**20 + 1}, {"swap_after": [104, 900, 1]}, {"empty_group": False},
            {"swap_after": [100, 904, 2]}, {"concurrent": 1}, {"after": {"ram": 5000, "diskpages": 3000, "out": 6}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.guard(proof("a1", "pin") | change, "a1", "pin", 660)

    def test_receipts_with_recomputed_outer_hashes_still_fail(self):
        for run, path, value in (
            ("stream", ("stages", "decode", "launch_ns"), BASE + 159),
            ("stream", ("stages", "listen", "cue", "code"), 3),
            ("replay", ("reference_sha256",), "changed"),
            ("replay", ("after_recognition_ns", "offer"), 100),
            ("early", ("stages", "decode", "runs", 4, "mode"), "whole"),
            ("early", ("stages", "decode", "runs", 4, "audio", "segments", 0, "pcm"), sha(b"spliced")),
            ("early", ("stages", "decode", "runs", 3, "work", 0, "decoder_overlap_ns"), 12),
            ("early", ("stages", "decode", "runs", 3, "audio", "release_ns", 0), 25),
            ("early", ("stages", "decode", "runs", 3, "private_first_nonzero_ns"), 27),
            ("early", ("stages", "decode", "runs", 6, "origin_ns"), BASE + 250),
            ("b1", ("stages", "decode", "loader", "limit_restored"), False),
            ("b2", ("index",), 1),
            ("b2", ("stages", "decode", "digests", 2), sha(b"changed")),
            ("a2", ("stages", "decode", "request", "token_sha256"), sha(b"other")),
            ("a2", ("elapsed_ns", "reference"), 1),
            ("a2", ("pair", "reference_minus_sealed_ns", "published_from_start"), 42),
        ):
            def change(name, row):
                if name == run:
                    for key in path[:-1]:
                        row = row[key]
                    row[path[-1]] = value

            with self.subTest(run=run, path=path):
                self.fixtures(change)
                with self.assertRaises(ValueError):
                    check.collect()


class RegistrationTest(unittest.TestCase):
    def test_frozen_registration(self):
        serial, cast_pin, baseline, runtime, authority = check.registration()
        self.assertEqual((serial, cast_pin), (sha(d45.PLAN.read_bytes()), sha(d46.PLAN.read_bytes())))
        self.assertEqual(baseline["input_pcm_sha256"], d42.SMOKE)
        self.assertEqual(authority["tensors"], 335)
        self.assertEqual(len(runtime), 64)
