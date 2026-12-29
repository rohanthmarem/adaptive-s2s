import json
import math
from unittest import TestCase

import numpy as np
import torch

from inkling_duplex.tone_branch import TrainBatch, ordinary_mask, rollout_loss
from scripts.v6_tone_branch_data import build
from scripts.v6_translate_metrics import chrf


def decode(ids):
    alphabet = {0: "a", 1: "b", 2: "c", 3: "d", 8: " ", 29: "!"}
    if not ids or any(type(i) is not int or not 0 <= i < 30 for i in ids):
        raise AssertionError("Decoder received padding, a stop or an empty path")
    return "".join(alphabet.get(i, "_") for i in ids)


def cache(n=2, eligible=4):
    def sites(shape):
        return {
            "step": np.full(shape, -1, dtype=np.int64),
            "hidden": np.zeros((*shape, 1024), dtype=np.float16),
            "embeddings": np.zeros((*shape, 4, 1024), dtype=np.float16),
            "logp": np.zeros((*shape, 4), dtype=np.float64),
            "ids": np.full((*shape, 4), -1, dtype=np.int64),
            "valid": np.broadcast_to(np.arange(4) == 0, (*shape, 4)).copy(),
        }

    teacher = sites((n, 4, 4))
    teacher["slot"] = np.full((n, 4, 4), -1, dtype=np.int64)
    teacher["lengths"] = np.full((n, 4), 3, dtype=np.int64)
    teacher["anchor"] = np.full((n, 4, 4), -2.0, dtype=np.float32)
    targets = np.array([[[8, i, 30, -1] for i in range(4)]] * n, dtype=np.int64)
    paths = sites((n, 4))
    paths["generated"] = np.full((n, 4, 4, 4), -1, dtype=np.int64)
    paths["generated"][:, :, 0] = [[30, -1, -1, -1], [8, 31, -1, -1], [8] * 4, [29, 8, 8, 31]]
    for code in range(eligible):
        for data in (paths, teacher):
            data["step"][0, code] = 1
            data["valid"][0, code, ..., 1] = True
            data["ids"][0, code, ..., :2] = [4 + code, code]
            data["logp"][0, code, ..., :2] = np.log([0.51, 0.4])
            data["hidden"][0, code, ..., 0] = 1
            data["embeddings"][0, code, ..., :2, 0] = 1
        teacher["slot"][0, code, code] = 1
        paths["generated"][0, code, 0] = [8, 4 + code, 30, -1]
        paths["generated"][0, code, 1] = [8, code, 31, -1] if code else [8, 0, 8, 8]
    stops = [30, 31]
    return teacher, paths, targets, decode, stops, ordinary_mask([29], stops, size=32)


class BranchCache(TestCase):
    def test_build_preserves_every_row_and_exact_repeated_slot_ceiling(self):
        teacher, paths, *rest = cache()
        batch, stats = build(teacher, paths, *rest)
        self.assertIsInstance(batch, TrainBatch)
        for x in (*batch.teacher, *batch.rollout, batch.anchor, batch.lengths, batch.slot, batch.chrf):
            self.assertEqual(x.device.type, "cpu")
        self.assertEqual(batch.chrf.dtype, torch.float64)
        self.assertEqual(batch.chrf.shape, (2, 4, 4, 4))
        torch.testing.assert_close(batch.chrf[0, :, 1], 100 * torch.eye(4, dtype=torch.float64))
        self.assertFalse(batch.chrf[1].any())
        self.assertFalse(batch.chrf[~batch.rollout.valid].any())
        self.assertEqual(stats["teacher"]["eligible"], 16)
        self.assertEqual(stats["teacher"]["alternative_gold"], 4)
        self.assertEqual(stats["rollout"]["eligible_rate"], 0.5)
        self.assertEqual(stats["rollout"]["alternatives"], 4)
        self.assertEqual(stats["quality"]["overall"]["paths"], 12)
        self.assertEqual(stats["quality"]["overall"]["blank"], 3)
        self.assertEqual(stats["quality"]["overall"]["capped"], 2)
        self.assertEqual(stats["quality"]["overall"]["blank_or_capped"], 4)
        self.assertEqual(stats["quality"]["anchor"]["capped"], 1)
        self.assertEqual(stats["quality"]["eligible"]["paths"], 8)
        opportunity = stats["opportunity"]
        self.assertEqual(opportunity["assignments"], 17)
        self.assertEqual(opportunity["overall"]["pairs"], 12)
        self.assertEqual(opportunity["overall"]["anchor_wins"], 0)
        self.assertEqual(opportunity["overall"]["oracle_wins"], 6)
        self.assertEqual(opportunity["overall"]["oracle_gain"], 0.5)
        self.assertEqual(opportunity["eligible_queries"]["oracle_gain"], 1.0)
        site = batch.rollout
        audit = rollout_loss(site.logp, torch.zeros_like(site.logp), site.valid, batch.chrf)
        for field in ("anchor_free", "oracle", "oracle_gain"):
            self.assertEqual(audit[field].item(), opportunity["overall"][field])
        json.dumps(stats, allow_nan=False)
        paths["valid"].fill(False)
        self.assertTrue(batch.rollout.valid[..., 0].all())

    def test_one_assignment_must_win_all_crossed_pairs_together(self):
        teacher, paths, targets, _, stops, mask = cache(1)
        paths["ids"][0, 0, 1] = paths["generated"][0, 0, 1, 1] = 10

        def ambiguous(ids):
            return "".join({4: "ab", 10: "ac"}.get(i, decode([i])) for i in ids)

        batch, stats = build(teacher, paths, targets, ambiguous, stops, mask)
        self.assertAlmostEqual(batch.chrf[0, 0, 0, 0].item(), 100 * chrf("ab", "a"))
        self.assertEqual(stats["opportunity"]["overall"]["oracle_wins"], 5)

    def test_partial_and_absent_routes_do_not_drop_denominators(self):
        for eligible in (0, 1, 2):
            batch, stats = build(*cache(1, eligible))
            counts = stats["opportunity"]
            self.assertEqual(counts["assignments"], 2 ** eligible)
            self.assertEqual(counts["overall"]["pairs"], 6)
            self.assertEqual(counts["eligible_pairs"]["pairs"], [0, 3, 5][eligible])
            self.assertEqual(counts["both_eligible_pairs"]["pairs"], [0, 0, 1][eligible])
            self.assertEqual(stats["quality"]["overall"]["paths"], 4 + eligible)
            self.assertTrue(batch.rollout.valid[..., 0].all())
            if not eligible:
                self.assertEqual(counts["overall"]["oracle_gain"], 0)
                self.assertIsNone(counts["eligible_queries"]["oracle_gain"])

    def test_full_support_ties_are_sorted_and_256_assignments_survive(self):
        teacher, paths, targets, decoder, stops, mask = cache(1)
        paths["valid"].fill(True)
        paths["logp"].fill(math.log(0.23))
        for code in range(4):
            for slot in range(4):
                token = code + slot * 4
                paths["ids"][0, code, slot] = token
                paths["generated"][0, code, slot] = [8, token, 30, -1]
        _, stats = build(teacher, paths, targets, decoder, stops, mask)
        self.assertEqual(stats["opportunity"]["assignments"], 256)
        self.assertEqual(stats["opportunity"]["overall"]["anchor_wins"], 6)

    def test_stop_is_a_teacher_position_and_eighth_generated_id_can_be_the_pivot(self):
        teacher, paths, targets, decoder, stops, mask = cache(1)
        teacher["step"][0, 0, 0] = 2
        teacher["slot"][0, 0, 0] = -1
        targets = np.pad(targets, ((0, 0), (0, 0), (0, 6)), constant_values=-1)
        paths["generated"] = np.full((1, 4, 4, 10), -1, dtype=np.int64)
        for step in (7, 8):
            paths["step"].fill(step)
            rows = paths["generated"][:, :, :2]
            rows[..., :step] = 8
            rows[..., step] = paths["ids"][:, :, :2]
            rows[..., step + 1] = 30
            if step == 7:
                _, stats = build(teacher, paths, targets, decoder, stops, mask)
                self.assertEqual(stats["rollout"]["eligible_by_step"][7], 4)
                self.assertEqual(stats["teacher"]["outside_gold"], 13)
            else:
                with self.assertRaises(ValueError):
                    build(teacher, paths, targets, decoder, stops, mask)

    def test_invalid_sites_positions_features_and_actions_fail_closed(self):
        for group, field, index, value in (
            (0, "lengths", (0, 1), 2),
            (0, "anchor", (0, 0, 0), 0.1),
            (0, "slot", (0, 0, 0), -1),
            (0, "slot", (0, 0, 1), 0),
            (0, "step", (0, 0, 0), 3),
            (0, "step", (1, 0, 0), -2),
            (0, "hidden", (1, 0, 0, 1), 1),
            (0, "embeddings", (0, 1, 0, 3, 9), 1),
            (1, "step", (0, 0), 8),
            (1, "valid", (0, 1, 0), False),
            (1, "valid", (0, 1, 3), True),
            (1, "valid", (1, 0, 1), True),
            (1, "ids", (0, 2, 1), 6),
            (1, "ids", (1, 1, 0), 3),
            (1, "ids", (0, 0, 2), 3),
            (1, "logp", (0, 0, 0), math.nan),
            (1, "logp", (0, 0, 1), math.log(0.51)),
            (1, "logp", (0, 0, 1), math.log(0.2)),
            (1, "logp", (1, 0, 0), -1),
            (1, "logp", (0, 0, 2), -1),
            (1, "generated", (0, 0, 0, 1), 0),
            (1, "generated", (0, 0, 1, 1), 4),
            (1, "generated", (0, 0, 1, 0), 7),
            (1, "generated", (0, 0, 2, 0), 30),
            (1, "generated", (0, 1, 0, 3), 2),
            (1, "generated", (1, 0, 0, 0), -1),
            (1, "generated", (1, 2, 0, 2), -1),
            (1, "generated", (1, 3, 0, 0), 32),
        ):
            with self.subTest(group=group, field=field, index=index), self.assertRaises(ValueError):
                args = cache()
                args[group][field][index] = value
                build(*args)

    def test_candidate_exclusions_and_rank_order_are_enforced_independently(self):
        for token in (29, 30, 31, 32, -1):
            args = cache()
            args[0]["ids"][0, 0, 2, 0] = token
            with self.assertRaises(ValueError):
                build(*args)
        for probs in ([0.4, 0.4], [0.4, 0.41], [0.6, 0.5]):
            args = cache()
            args[0]["logp"][0, 0, 0, :2] = np.log(probs)
            with self.assertRaises(ValueError):
                build(*args)

    def test_invalid_schema_targets_and_decoder_are_rejected(self):
        for change in (
            lambda a: a[0].update(junk=1),
            lambda a: a[0].pop("slot"),
            lambda a: a[1].update(valid=a[1]["valid"].astype(np.int8)),
            lambda a: a[1].update(logp=a[1]["logp"].astype(np.float32)),
            lambda a: a[1].update(hidden=np.ma.array(a[1]["hidden"])),
            lambda a: a[1].update(embeddings=a[1]["embeddings"][..., :-1]),
            lambda a: a[2].__setitem__((0, 0), [8, 0, 31, -1]),
            lambda a: a[2].__setitem__((0, 0), [8, 0, 30, 1]),
            lambda a: a[2].__setitem__((0, 0), [8, 1, 30, -1]),
            lambda a: a[4].__setitem__(0, 31),
            lambda a: a[5].__setitem__(30, True),
        ):
            args = cache()
            change(args)
            with self.assertRaises(ValueError):
                build(*args)
        teacher, paths, targets, _, stops, mask = cache()
        with self.assertRaises(ValueError):
            build(teacher, paths, targets, lambda _: None, stops, mask)
