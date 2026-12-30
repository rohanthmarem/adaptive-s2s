from copy import deepcopy
from unittest import TestCase

from scripts.decode_d58.audit import verify_shadow, verify_release
from scripts.decode_d58.guard import admitted
from scripts.decode_d58.contract import protocol


class AdmissionChecks(TestCase):
    def test_d56_floors_apply_on_both_sides_of_grant(self):
        limits = protocol()["limits"]
        self.assertEqual(limits["screen"], [6144, 246])
        self.assertEqual(limits["primitive"], [1536, 120])
        proof = {"initial": {"out": 21}, "swap_initial": [500, 811, 1]}
        for initial, ram, backing in ((True, 9394, 6394), (False, 3750, 2580)):
            safe = dict(ram=ram, diskpages=backing, out=21)
            self.assertTrue(admitted(proof, initial, 6144, safe, [500, 810, 1]))
            for key in safe:
                self.assertFalse(admitted(proof, initial, 6144, safe | {key: safe[key] - 1}, [500, 810, 1]))
            for swap in ([501, 810, 1], [500, 809, 1], [500, 810, 2], [500, 810, float("nan")]):
                self.assertFalse(admitted(proof, initial, 6144, safe, swap))

    def test_protocol_excludes_model_before_primitive_pass(self):
        p = protocol()
        self.assertEqual(p["attempts"]["order"], ["synthetic", "primitive", "screen", "export", "verify"])
        self.assertFalse(p["primitive"]["model_access"])
        self.assertFalse(p["production_edits"])
        self.assertEqual(p["authority"]["candidate_audio_jobs"], 0)
        self.assertEqual(p["authority"]["input_reads"], 1)
        self.assertEqual(p["measurement"]["d56_pairs"], [[1, 2], [4, 3], [6, 5], [7, 8]])


class ShadowReceipts(TestCase):
    def test_shadow_includes_wasted_second_rows_and_rollback_branches(self):
        proof = dict(rows=76, logits=76 * 248320, hidden_positions=119, state_tensors=(76 + 69) * 48,
                     commits=69, discards=7, invalidations=1, finite=True, released=True)
        counts = dict(attempts=20, hits=13)
        verify_shadow(proof, counts)
        for name in proof:
            changed = deepcopy(proof)
            changed[name] -= 1
            with self.assertRaises(ValueError):
                verify_shadow(changed, counts)
        with self.assertRaises(ValueError):
            verify_shadow(proof, dict(attempts=19, hits=13))

    def test_release_budget_is_checked_after_branch_and_model_disposal(self):
        proof = dict(limit_restored=True, cache_limit_bytes=2**26,
                     after_clear=dict(cache_bytes=0, active_bytes=2**26))
        verify_release(proof, [0, 1, 2**26])
        for item, peaks in (
            (proof | {"limit_restored": False}, [0]),
            (proof | {"after_clear": dict(active_bytes=2**26, cache_bytes=1)}, [0]),
            (proof | {"after_clear": dict(active_bytes=2**26 + 1, cache_bytes=0)}, [0]),
            (proof, [2**26 + 1, 0]),
            (proof, [False]),
            (proof, []),
        ):
            with self.assertRaises(ValueError):
                verify_release(item, peaks)
