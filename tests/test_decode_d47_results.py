import io
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import decode_d47 as paced
from scripts import decode_d47_results as results
from scripts.reasoning_audio_repair.common import encoded, pin, sha
from tests import test_decode_d45_results as fake


SIGNATURE = fake.SIGNATURE | {"input_samples": 79_680}
CONTRACT = SimpleNamespace(
    plan=results.PLAN_SHA, runtime=sha(b"runtime"), authority=fake.AUTHORITY, signature=pin(SIGNATURE),
    baseline={k: SIGNATURE[k] for k in fake.d45.REQUEST + fake.d45.AUDIO},
    table=sha(b"table"), table_bytes=22446, anchor=sha(b"receipt"),
)


def point():
    memory = {"active_bytes": 95, "cache_bytes": 10, "peak_active_bytes": 110}
    return {
        "pressure": 1, "rss": 320, "peak_rss": 350, "physical": 300, "peak_physical": 320,
        "mlx": memory, "cleared": memory | {"cache_bytes": 0}, "secret": "DO_NOT_EXPORT",
    }


def turn(index, mode):
    delivery = fake.trial(index, mode)
    decoder = delivery.pop("decoder")
    for name in ("origin_ns", "warmup", "private_first_nonzero_ns"):
        del delivery[name]
    blocks = []
    end = 0
    for i in range(63):
        start = max(end, min((i + 1) * 80_000_000, 4_980_000_000))
        duration, asr = (196_000_000, 161_000_000) if i == 11 else (10_000_000, 3_000_000)
        end = start + duration
        blocks.append([start, end, asr])
    return {
        "index": index, "mode": mode, "signature_sha256": CONTRACT.signature, "wave_sha256": sha(fake.wav()),
        "asr_setup_ns": 6, "asr_begin_ns": 2, "asr_finish_ns": 4, "asr_close_ns": 1,
        "admitted_to_capture_ns": 500 + index * 5_000_000_000, "setup_to_capture_ns": 10,
        "turn_cpu_ns": 500, "capture_cpu_ns": 90, "blocks": blocks, "finish_begin_ns": end + 3,
        "recognized_ns": end + 11, "cue_ns": end + 16, "closed_ns": end + 20, "asr_closed": True,
        "request_ns": end + 26, "verified_ns": end + 141, "released_streams": index + 1,
        "cue": SIGNATURE | {"tick_source": "stream"}, "decoder": decoder, "delivery": delivery,
        "memory": {k: point() for k in ("asr_loaded", "asr_closed", "after_turn")},
        "retained_mlx_delta_bytes": 0, "history": "DO_NOT_EXPORT",
    }


def receipt():
    decode = fake.model("stream", None)["stages"]["decode"]
    decode.update(
        digest_table_bytes=CONTRACT.table_bytes, digest_table_sha256=CONTRACT.table, checkpoint_hash_ns=4,
        cpu_reference_payload_bytes=0, cpu_reference_postcast_bytes=0, checkpoint_bytes=1_746_942_600,
    )
    runs = [turn(i, mode) for i, mode in enumerate(fake.d45.ORDER)]
    summary = paced.summarize(runs, SIGNATURE)
    return {
        "study": "D47", "plan_sha256": CONTRACT.plan, "runtime": CONTRACT.runtime, "status": "matched",
        "table_receipt_sha256": CONTRACT.anchor, "signature_sha256": CONTRACT.signature, "playback": False,
        "promotion": False, "live_latency_claim": False, "external_guard_required": True,
        "first_admitted_to_ready_ns": 500 + summary["first"]["ns"]["capture_to_ready"],
        "process_cpu_ns": 6000, "children_cpu_ns": 90, "preflight_ns": 50, "wall_ns": 36_000_000_000,
        "input_read_ns": 11, "listener_setup_ns": 21, "voice_warm_ns": 18, "decode": decode,
        "memory": {k: point() for k in ("registered", "listener_loaded", "language_loaded", "before_turns", "released")},
        "runs": runs, "summary": summary, "private": ["DO_NOT_EXPORT", fake.BASE],
    }


class TestResults(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.object(paced, "OUTPUT", self.root))
        self.enterContext(patch.object(results, "RESULT", self.root / "result.json"))
        self.enterContext(patch.object(paced, "registration", return_value=CONTRACT))
        guard = self.root / "guard.py"
        guard.write_bytes(b"synthetic")
        self.enterContext(patch.object(results, "GUARD", guard))
        self.enterContext(patch.object(results, "GUARD_SHA", sha(guard.read_bytes())))
        self.waves = self.root / "pace/replies"
        self.waves.mkdir(parents=True)
        for i, mode in enumerate(fake.d45.ORDER):
            (self.waves / f"{i}-{mode}.wav").write_bytes(fake.wav())
        self.model = receipt()
        self.save(self.model)

    def save(self, model):
        raw = encoded(model) + b"\n"
        (self.root / "pace/model.json").write_bytes(raw)
        proof = fake.proof("pace", sha(raw)) | {"concurrent": 1, "elapsed": 40.0}
        (self.root / "pace_guard.json").write_bytes(encoded(proof))
        return proof

    def reject(self, changes):
        for path, value in changes:
            with self.subTest(path=path):
                model = deepcopy(self.model)
                child = model
                for key in path[:-1]:
                    child = child[key]
                child[path[-1]] = value
                self.save(model)
                with self.assertRaises(ValueError):
                    results.collect()

    def test_independent_write_verify_and_public_fields(self):
        with patch.object(paced, "summarize", side_effect=AssertionError("trusted worker")), redirect_stdout(io.StringIO()):
            results.main(["--write"])
            results.main(["--verify"])
            results.main(["--write"])
        raw = results.RESULT.read_bytes()
        for secret in (b"DO_NOT_EXPORT", str(fake.BASE).encode(), str(self.root).encode(), b"token_sha256"):
            self.assertNotIn(secret, raw)
        public = results.parse(raw)
        self.assertEqual(public["summary"], self.model["summary"])
        self.assertEqual(public["warm_pushes"], 378)
        self.assertEqual(public["warm_asr_over_80ms"], 6)
        self.assertEqual(public["warm_over_80ms"], 6)
        self.assertEqual(public["guard"]["max_processes"], 1)
        self.assertEqual(public["first_admitted_to_ready_ns"], 4_990_000_616)
        self.assertEqual(public["summary"]["warm_median_ns"]["preview"]["end_to_ready"], 10_000_071)
        for pair in public["summary"]["paired"]:
            self.assertEqual(pair["split_minus_whole_ns"]["end_to_ready"], -30)
            self.assertEqual(pair["preview_minus_split_ns"]["end_to_ready"], -15)
        self.assertEqual(len(public["evidence"]), 7)
        for row in public["evidence"]:
            self.assertEqual(row["audio"]["wave_sha256"], sha(fake.wav()))
            self.assertEqual(row["audio"]["pcm_sha256"], sha(fake.PCM))
            self.assertEqual(row["queue"]["slow"], [{
                "index": 11, "push_ns": 196_000_000, "asr_ns": 161_000_000, "other_ns": 35_000_000,
                "late_ns": 0, "pending": 2,
            }])
        results.RESULT.write_bytes(raw + b" ")
        with self.assertRaisesRegex(ValueError, "aggregate_mismatch"):
            results.main(["--verify"])

    def test_every_wave_is_checked_against_the_external_pcm_approval(self):
        for i, mode in enumerate(fake.d45.ORDER):
            path = self.waves / f"{i}-{mode}.wav"
            changed = fake.wav()[:-1] + b"\x00"
            path.write_bytes(changed)
            model = deepcopy(self.model)
            model["runs"][i]["wave_sha256"] = sha(changed)
            self.save(model)
            with self.subTest(index=i), self.assertRaises(ValueError):
                results.collect()
            path.write_bytes(fake.wav())

    def test_extra_or_aliased_wave_fails(self):
        extra = self.waves / "extra.wav"
        extra.write_bytes(fake.wav())
        with self.assertRaisesRegex(ValueError, "reply_files"):
            results.collect()
        extra.unlink()
        wave = self.waves / "6-whole.wav"
        wave.unlink()
        wave.hardlink_to(self.waves / "0-whole.wav")
        with self.assertRaisesRegex(ValueError, "reply_files"):
            results.collect()

    def test_guard_source_identity_bounds_and_receipt_binding(self):
        proof = self.save(self.model)
        for key, value in (
            ("receipt", "0" * 64), ("mode", "early"), ("combined", paced.CAP_BYTES + 1),
            ("elapsed", 247.0), ("elapsed", 31), ("samples", 0), ("empty_group", False),
            ("swap_after", [101, 900, 1]), ("swap_initial", [100, 809, 1]), ("swap_after", [99, 900, 2]),
            ("after", proof["after"] | {"out": 213186}), ("initial", proof["initial"] | {"ram": 9393}),
        ):
            (self.root / "pace_guard.json").write_bytes(encoded(proof | {key: value}))
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                results.collect()
        self.save(self.model)
        results.GUARD.write_bytes(b"drift")
        with self.assertRaisesRegex(ValueError, "changed_guard"):
            results.collect()

    def test_forged_summary_wrong_origin_or_signed_pair(self):
        self.reject([
            (("summary", "warm", 0, "ns", "end_to_ready"), 90),
            (("summary", "warm_median_ns", "whole", "end_to_ready"), 999),
            (("summary", "paired", 1, "preview_minus_split_ns", "end_to_ready"), 15),
            (("first_admitted_to_ready_ns",), 4_990_000_116), (("runs", 1, "admitted_to_capture_ns"), 300),
            (("runs", 5, "verified_ns"), 1), (("wall_ns",), 30_000_000_000),
            (("runs", 0, "turn_cpu_ns"), 99), (("process_cpu_ns",), 500),
        ])

    def test_queue_clock_and_causal_order(self):
        path = ("runs", 4)
        self.reject([
            (path + ("blocks", 0, 0), 79_999_999), (path + ("blocks", 12, 0), 1_040_000_000),
            (path + ("blocks", 62, 2), 10_000_001), (path + ("blocks",), self.model["runs"][4]["blocks"][:-1]),
            (path + ("asr_closed",), False), (path + ("cue_ns",), 1), (path + ("request_ns",), 4_990_000_019),
            (path + ("delivery", "audio", "projected_stall_ns"), 1),
            (path + ("delivery", "audio", "release_ns", 0), 39),
            (path + ("delivery", "work", 0, "issued_ns"), 0),
        ])

    def test_wave_route_prompt_and_decoder_provenance(self):
        path = ("runs", 2)
        self.reject([
            (("table_receipt_sha256",), "other"), (("decode", "digest_table_sha256"), "other"),
            (("decode", "cpu_reference_payload_bytes"), 128), (("decode", "checkpoint_hash_ns"), 20),
            (path + ("mode",), "whole"), (path + ("cue", "tick_source"), "replay"),
            (path + ("cue", "code"), 0), (path + ("cue", "asr_sha256"), sha(b"wrong")),
            (path + ("decoder", "prompt_sha256"), sha(b"wrong")), (path + ("delivery", "tokens"), sha(b"wrong")),
            (path + ("delivery", "audio", "segments", 0, "pcm"), sha(b"wrong")),
            (path + ("wave_sha256",), sha(b"wrong")), (("runs",), self.model["runs"][:-1]),
        ])

    def test_all_cache_release_and_memory_guards(self):
        self.reject([
            (("runs", 6, "released_streams"), 6), (("runs", 1, "retained_mlx_delta_bytes"), 1),
            (("memory", "listener_loaded", "pressure"), 2),
            (("runs", 0, "memory", "asr_loaded", "peak_rss"), paced.CAP_BYTES + 1),
            (("runs", 2, "memory", "after_turn", "cleared", "cache_bytes"), 1),
            (("decode", "loader", "limit_restored"), False),
            (("decode", "loader", "after_clear", "cache_bytes"), 1),
        ])
