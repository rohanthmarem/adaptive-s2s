from copy import deepcopy
from math import prod
from unittest import TestCase
from unittest.mock import patch

from scripts.decode_d58.audit import CACHE
from scripts.decode_d58.integrity import shapes
from scripts.decode_d58.score import assess
from scripts.decode_d61 import audit, diagnostic, inputs
from scripts.decode_d61.contract import protocol
from scripts.reasoning_audio_repair.common import pin
from test_decode_d58_score import turn
from test_decode_d61_oracle import controls
from test_decode_d61_score import experiment, recorded


def evidence():
    auth = protocol()["authority"]
    frozen = recorded()
    frozen.update(signature_sha256=auth["signature_sha256"], table_receipt_sha256=auth["table_receipt_sha256"],
                  input_pcm_sha256=auth["input"]["input_pcm_sha256"], digest_table_sha256="b" * 64,
                  digest_table_bytes=22446)
    approval = {**auth["input"], "text_sha256": "1" * 64, "sentence_sha256": ["2" * 64] * 4, "eligible": True}
    expected = inputs.identity(approval)
    data = experiment()
    data.update(device="Apple M5", model_loads=1, measured_candidate_audio=False, retained_bytes=[0] * 17,
                pack_ns=3, pack_cpu_ns=2, disposal_ns=2, disposal_cpu_ns=1,
                mtp_bytes=2 * sum(prod(v) for v in shapes().values()))
    for row in data["first"] + data["warm"]:
        row.update(identity_sha256=expected, paired_calls=len(row["checks"]) * 151)
    data["audit"] = deepcopy(data["first"][1:])
    for row in data["audit"]:
        row["shadow"] = dict(rows=76, logits=76 * 248320, hidden_positions=119, state_tensors=145 * 48,
                             commits=69, discards=7, invalidations=1, finite=True, released=True)
        row["common"] = dict(both=13, clip_only=0, full_only=0, neither=7, full_outside=0, target_outside=0)
    anchor = turn("native") | dict(paired_calls=0, retained_bytes=0, trajectory_sha256=pin([]), identity_sha256=expected)
    oracle = controls()
    oracle.update(setup_ns=5, setup_cpu_ns=1, disposal_ns=2, disposal_cpu_ns=1)
    for row in [oracle["audit"], *oracle["first"], *oracle["warm"]]:
        row.update(identity_sha256=expected)
    allocator = dict(study="D42", input_pcm_sha256=frozen["input_pcm_sha256"], cache_limit_bytes=CACHE,
                     limit_restored=True, after_clear={"active_bytes": 0, "cache_bytes": 0},
                     comparison={"checkpoint": auth["checkpoint_sha256"]})
    record = dict(allocator=allocator, signature_sha256=auth["signature_sha256"], retained_payload_bytes=data["mtp_bytes"],
                  table_receipt_sha256=auth["table_receipt_sha256"], digest_table_sha256=frozen["digest_table_sha256"],
                  digest_table_bytes=frozen["digest_table_bytes"], context_sha256=auth["context_sha256"],
                  checkpoint_sha256=auth["checkpoint_sha256"], language_loads=1, released_streams=1, audio_jobs=0,
                  language_setup_ns=5000, checkpoint_hash_ns=3000, retain_ns=1, resident_ns=40_000_000_020,
                  resident_cpu_ns=200, loader_release_and_check_ns=20, end_of_trials_ns=40_000_000_000,
                  anchor=anchor, experiment=data, oracle=oracle, projection=assess(data["warm"], frozen["summary"]["warm"]))
    return frozen, approval, record


class GuardedChain(TestCase):
    def test_preload_prompt_mismatch_stops_before_any_model_import(self):
        with patch.object(diagnostic, "signature", return_value={}), patch.object(diagnostic, "handoff", return_value=[4]):
            with self.assertRaisesRegex(ValueError, "preload handoff"):
                diagnostic.run({}, [3])

    def test_every_stage_rechecks_the_exact_extraction(self):
        expected = dict(asr_sha256="e" * 64, prompt_sha256="3" * 64, code=2, input_pcm_sha256="a" * 64)
        proof = dict(signature_sha256=pin(expected), asr_sha256=expected["asr_sha256"],
                     input_sha256=expected["input_pcm_sha256"], prompt_sha256=expected["prompt_sha256"], code=2,
                     blocks=63, samples=79680, closed=True, language_loads=0, audio_jobs=0, input_ns=1, asr_setup_ns=1,
                     recognition_ns=1, close_ns=1, tokenization_ns=1)
        with patch.object(inputs, "signature", return_value=expected), patch.object(inputs, "handoff", return_value=[5]):
            self.assertEqual(inputs.extraction({"extraction": proof}), [5])
            for key in proof:
                changed = 1 if key in ("language_loads", "audio_jobs") else 0
                with self.assertRaises(ValueError):
                    inputs.extraction({"extraction": proof | {key: changed}})

    def test_complete_audit_keeps_negative_and_replays_the_old_decision(self):
        frozen, approval, record = evidence()
        with patch.object(audit.prior, "baseline", return_value=frozen), patch.object(audit, "signature", return_value=approval):
            result = audit.review(record)
        self.assertEqual(result["original"]["summary"], record["projection"])
        self.assertEqual(result["projection"]["decision"], "negative")
        self.assertFalse(result["projection"]["authorized"])

    def test_disallow_contaminated_or_underpaid_evidence(self):
        frozen, approval, record = evidence()
        with patch.object(audit.prior, "baseline", return_value=frozen), patch.object(audit, "signature", return_value=approval):
            for mutate in (
                lambda r: r.update(language_loads=2),
                lambda r: r.update(audio_jobs=1),
                lambda r: r.update(digest_table_sha256="a" * 64),
                lambda r: r.update(end_of_trials_ns=5, resident_ns=25),
                lambda r: r["projection"].update(passed=True),
                lambda r: r["allocator"]["after_clear"].update(active_bytes=CACHE + 1),
                lambda r: r["anchor"].update(identity_sha256="1" * 64),
                lambda r: r["experiment"]["warm"][4].update(shadow={}),
                lambda r: r["experiment"]["warm"][-1].update(trajectory_sha256="8" * 64),
                lambda r: r["oracle"]["warm"][7].update(identity_sha256="9" * 64),
            ):
                changed = deepcopy(record)
                mutate(changed)
                with self.assertRaises(ValueError):
                    audit.review(changed)
