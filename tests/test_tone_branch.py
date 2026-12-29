import json
import math
from itertools import combinations, product
from pathlib import Path
from unittest import TestCase

import torch

from inkling_duplex import tone_branch as branch


def sites(shape, active=True):
    h = torch.zeros(*shape, 1024)
    e = torch.zeros(*shape, 4, 1024)
    lp = torch.zeros(*shape, 4, dtype=torch.float64)
    valid = torch.zeros_like(lp, dtype=torch.bool)
    valid[..., 0] = True
    if active:
        for code in range(4):
            h[:, code, ..., code] = 1
        e[..., 0, 4] = 1
        e[..., 1, 5] = 1
        lp[..., 0] = math.log(0.55)
        lp[..., 1] = math.log(0.45)
        valid[..., 1] = True
    return branch.Sites(h, e, lp, valid)


def batch(active=True, conflict=False):
    teacher = sites((2, 4, 4), active)
    rollout = sites((2, 4), active)
    anchor = torch.full((2, 4, 4), -1.0, dtype=torch.float64)
    lengths = torch.full((2, 4), 3, dtype=torch.long)
    slot = torch.full_like(anchor, -1, dtype=torch.long)
    chrf = torch.zeros(2, 4, 4, 4, dtype=torch.float64)
    if active:
        slot.fill_(0)
        if not conflict:
            slot.diagonal(dim1=1, dim2=2).fill_(1)
        chrf[:, :, 1] = 100 * torch.eye(4)
    return branch.TrainBatch(teacher, anchor, lengths, slot, rollout, chrf)


class FirstChoice(TestCase):
    def test_global_top_four_then_exclusions_first_live_site_and_window(self):
        logits = torch.zeros(4, 9, 8)
        logits[:, :, 0] = 5
        logits[0, 0, 4] = 5.1
        logits[0, 1] = torch.tensor([5, 4.6, 0, 0, 4.9, 4.8, 4.7, 0])
        logits[0, 2] = torch.tensor([2, 2, 0, 1.8, 1.9, -2, -3, -4])
        logits[0, 3, 1] = logits[1, 8, 1] = logits[2, 1, 1] = logits[3, 7, 1] = 5
        before = logits.clone()
        live = torch.ones(4, 9, dtype=torch.bool)
        live[2, 1:] = False
        ordinary = branch.ordinary_mask([4], [5, 6], size=8)
        chosen = branch.first_eligible(logits, ordinary, live)
        self.assertEqual(chosen.step.tolist(), [2, -1, -1, 7])
        self.assertEqual(chosen.ids[0].tolist(), [0, 1, 3, -1])
        self.assertEqual(chosen.ids[1].tolist(), [-1] * 4)
        self.assertEqual(chosen.valid[1].tolist(), [True, False, False, False])
        self.assertEqual(chosen.logp[1].tolist(), [0.0] * 4)
        expected = logits[0, 2].double().log_softmax(-1)[[0, 1, 3]]
        torch.testing.assert_close(chosen.logp[0, :3], expected)
        torch.testing.assert_close(logits, before)
        last = branch.first_eligible(logits[:, 7:8], ordinary, live[:, 7:8], offset=7)
        self.assertEqual(last.step.tolist(), [-1, -1, -1, 7])

    def test_deterministic_ties_threshold_and_empty(self):
        logits = torch.zeros(3, 1, 8, dtype=torch.float64)
        logits[1, 0, 0] = math.log(2)
        logits[2, 0, 0] = math.log(2) + 1e-10
        ordinary = branch.ordinary_mask([], [6, 7], size=8)
        live = torch.ones(3, 1, dtype=torch.bool)
        chosen = branch.first_eligible(logits, ordinary, live)
        self.assertEqual(chosen.ids[0].tolist(), [0, 1, 2, 3])
        self.assertEqual(chosen.step.tolist(), [0, 0, -1])
        empty = branch.first_eligible(logits[:, :0], ordinary, live[:, :0])
        self.assertEqual(empty.step.tolist(), [-1] * 3)
        self.assertFalse(empty.valid[:, 1:].any())
        self.assertEqual(branch.first_eligible(logits, ordinary, live, offset=8).step.tolist(), [-1] * 3)
        self.assertFalse(branch.ordinary_mask([4], [5, 6])[248044:].any())

    def test_greedy_uses_lower_vocabulary_id_even_after_a_tie(self):
        ids = torch.tensor([[3, 1, -1, -1], [-1, -1, -1, -1]])
        valid = torch.tensor([[True, True, False, False], [True, False, False, False]])
        logp = torch.tensor([[-1, -1.5, 0, 0], [0, 0, 0, 0]], dtype=torch.float64)
        delta = torch.zeros_like(logp)
        delta[0, 1] = 0.5
        self.assertEqual(branch.choose(ids, logp, delta, valid).tolist(), [1, 0])

    def test_empty_inference_batch_has_no_sites_and_empty_fit_is_rejected(self):
        logits = torch.empty(0, 2, 6)
        ordinary = branch.ordinary_mask([4, 5], [4, 5], size=6)
        chosen = branch.first_eligible(logits, ordinary, torch.empty(0, 2, dtype=torch.bool))
        self.assertEqual(chosen.ids.shape, (0, 4))
        self.assertEqual(chosen.step.shape, (0,))
        x = batch()
        with self.assertRaises(ValueError):
            branch.objective(branch.ToneBranch(), x._replace(anchor=x.anchor[:0], lengths=x.lengths[:0]))


class ExactReadout(TestCase):
    def test_hidden_and_embedding_rows_are_frozen_and_clipping_is_relative_to_winner(self):
        x = sites((1, 4))
        x.hidden.requires_grad_()
        x.embeddings.requires_grad_()
        codes = torch.arange(4)[None]
        state = torch.random.get_rng_state()
        model = branch.ToneBranch()
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 16416)
        delta = model(x.hidden, x.embeddings, codes, x.valid)
        self.assertFalse(delta.any())
        delta[0, 0, 1].backward()
        self.assertIsNone(x.hidden.grad)
        self.assertIsNone(x.embeddings.grad)
        self.assertGreater(model.code.grad.abs().sum().item(), 0)
        with torch.no_grad():
            model.state.zero_()
            model.token.zero_()
            model.code.zero_()
            model.state[0, 0] = 1 / 32
            model.token[0, 5] = 1 / 32
            model.code[0, 0] = 10
        delta = model(x.hidden.half(), x.embeddings.half(), codes, x.valid)
        self.assertFalse(delta[..., 0].any())
        self.assertFalse(delta[~x.valid].any())
        self.assertAlmostEqual(delta.abs().max().item(), math.log(2))

    def test_exact_full_vocabulary_including_an_outside_gold_and_unshifted_winner(self):
        base = torch.tensor([[0.0, 0.2, -0.1, -2.0, -3.0, -5.0]], dtype=torch.float64)
        selection = branch.first_eligible(
            base[:, None], torch.tensor([True] * 4 + [False] * 2), torch.tensor([[True]])
        )
        self.assertEqual(selection.ids.tolist(), [[1, 0, 2, -1]])
        delta = torch.tensor([[0.0, 0.5, -0.3, 0]], dtype=torch.float64)
        adjusted = base.clone()
        adjusted[0, [1, 0, 2]] += delta[0, :3]
        expected = (adjusted.log_softmax(-1) - base.log_softmax(-1))[0, [1, 0, 2, 5]]
        slots = torch.tensor([[0, 1, 2, -1]]).expand(1, 4, 4)
        logp = selection.logp.expand(1, 4, 4, 4)
        valid = selection.valid.expand_as(logp)
        lengths = torch.tensor([[2, 3, 4, 5]])
        anchor = torch.full((1, 4, 4), -4.0, dtype=torch.float64)
        change = branch.logp_change(slots, logp, delta.expand_as(logp), valid)
        torch.testing.assert_close(change, expected.expand_as(change), atol=1e-12, rtol=0)
        scores = branch.adjust_scores(anchor, lengths, slots, logp, delta.expand_as(logp), valid)
        torch.testing.assert_close(scores, anchor + expected / lengths[:, None], atol=1e-12, rtol=0)
        self.assertTrue((change.abs() <= math.log(4)).all())

    def test_zero_delta_exact_identity_even_if_all_gold_tokens_are_outside(self):
        x = batch()
        scores = branch.adjust_scores(
            x.anchor, x.lengths, torch.full_like(x.slot, -1),
            x.teacher.logp, torch.zeros_like(x.teacher.logp), x.teacher.valid,
        )
        self.assertTrue(torch.equal(x.anchor, scores))

    def test_inference_cache_gradients_match_dense_teacher_forcing(self):
        with torch.inference_mode():
            x = batch()
            codes = torch.arange(4)[None, :, None].expand_as(x.slot)
        site = x.teacher
        delta = branch.ToneBranch()(site.hidden, site.embeddings, codes, site.valid)
        scores = branch.adjust_scores(x.anchor, x.lengths, x.slot, site.logp, delta, site.valid)
        logits = site.logp[..., :2].clone() + delta[..., :2]
        gold = logits.log_softmax(-1).gather(-1, x.slot.clone().unsqueeze(-1)).squeeze(-1)
        dense = gold / x.lengths.double()[:, None]
        actual, = torch.autograd.grad(scores.sum(), delta)
        expected, = torch.autograd.grad(dense.sum(), delta)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)


class PairedOutcomes(TestCase):
    def test_exact_hinge_against_cartesian_oracle_and_rotated_labels(self):
        x = batch()
        site = x.rollout
        delta = torch.zeros_like(site.logp)
        delta[:, :2, 1] = 0.35
        for rotated in (False, True):
            result = branch.rollout_loss(site.logp, delta, site.valid, x.chrf, rotate=rotated)
            expected = []
            for actions in product(range(2), repeat=4):
                scores = [x.chrf[0, i, a ^ int(rotated)] for i, a in enumerate(actions)]
                wins = sum(
                    bool(scores[i][i] - scores[i][j] > 1e-6 and scores[j][j] - scores[j][i] > 1e-6)
                    for i, j in combinations(range(4), 2)
                )
                z = sum(float(site.logp[0, i, a] + delta[0, i, a]) for i, a in enumerate(actions))
                expected.append((wins / 6, z))
            best = max(r for r, _ in expected)
            hinge = max(z + best - r for r, z in expected) - max(z for r, z in expected if r == best)
            self.assertEqual(float(result["oracle"]), 1.0)
            self.assertEqual(float(result["anchor_free"]), float(rotated))
            self.assertAlmostEqual(float(result["free"]), hinge)
            greedy = max(expected, key=lambda r: r[1])[0]
            self.assertGreaterEqual(float(result["free"]) + 1e-12, best - greedy)

    def test_masks_retain_noop_queries_and_exact_ties_are_failures(self):
        x = batch()
        site = x.rollout
        site.valid[1, :, 1] = False
        site.logp[1] = 0
        x.chrf[1] = 0
        x.chrf[0, 0, 1, 0] = 1e-6
        result = branch.rollout_loss(site.logp, torch.zeros_like(site.logp), site.valid, x.chrf)
        self.assertAlmostEqual(float(result["oracle"]), 0.25)
        self.assertAlmostEqual(float(result["oracle_gain"]), 0.25)

    def test_weak_side_catches_answer_bias_despite_perfect_joint_assignment(self):
        x = batch(False)
        x.anchor[:] = -1 - torch.arange(4) + 0.1 * torch.eye(4, dtype=torch.float64)
        out = branch.objective(branch.ToneBranch(), x)
        expected = [
            math.log1p(math.exp((j - i - 0.1) / 0.04)) for i, j in combinations(range(4), 2)
        ]
        self.assertAlmostEqual(float(out["weak"].detach()), sum(expected) / 6)
        self.assertEqual(float(out["free"].detach()), 0.0)
        self.assertEqual(float(out["nll_excess"].detach()), 0.0)

    def test_rotation_preserves_teacher_and_every_eligible_outcome(self):
        x = batch()
        model = branch.ToneBranch()
        a = branch.objective(model, x)
        b = branch.objective(model, x, rotate=True)
        for key in ("weak", "oracle", "anchor_nll", "nll"):
            torch.testing.assert_close(a[key], b[key])
        self.assertGreater(a["free"].item(), b["free"].item())
        torch.testing.assert_close(a["loss"], a["free"] + a["weak"])

    def test_rotation_skips_inactive_slots_and_tied_rewards_give_no_gradient(self):
        x = batch()
        order = [0, 2, 3, 1]
        lp = x.rollout.logp[..., order]
        valid = x.rollout.valid[..., order]
        delta = torch.zeros_like(lp, requires_grad=True)
        f = x.chrf[:, :, order]
        rotated = branch.rollout_loss(lp, delta, valid, f, rotate=True)
        self.assertEqual(rotated["anchor_free"].item(), 1)
        tied = branch.rollout_loss(lp, delta, valid, torch.zeros_like(f))
        tied["free"].backward()
        self.assertEqual(tied["free"].item(), 0)
        self.assertFalse(delta.grad.any())


class TrainingContract(TestCase):
    def test_fixed_smoke_determinism_and_feasible_update(self):
        with torch.inference_mode():
            x = batch()
        before = x.anchor.clone()
        with torch.no_grad():
            first = branch.smoke(x)
        self.assertEqual(first, branch.smoke(x))
        self.assertEqual(first["steps"], 8)
        self.assertLess(first["final"]["loss"], first["initial"]["loss"])
        self.assertLessEqual(first["max_nll_excess"], 0)
        json.dumps(first, allow_nan=False)
        self.assertTrue(torch.equal(x.anchor, before))

    def test_conflicting_greedy_reward_cannot_break_diagonal_nll_floor(self):
        x = batch(conflict=True)
        result = branch.smoke(x)
        self.assertLessEqual(result["max_nll_excess"], 0)
        self.assertLessEqual(result["final"]["nll"], result["initial"]["anchor_nll"])
        self.assertGreater(result["backtracked"] + result["blocked"], 0)
        self.assertEqual(result["accepted"] + result["blocked"], 8)

    def test_no_site_means_identity_and_no_imputed_rewards(self):
        x = batch(False)
        record = branch.fit(branch.ToneBranch(), x)
        self.assertEqual(record["steps"], 48)
        self.assertEqual(record["blocked"], 48)
        self.assertEqual(record["initial"], record["final"])
        self.assertEqual(record["final"]["oracle_gain"], 0.0)
        self.assertEqual(record["final"]["free"], 0.0)
        self.assertEqual(record["final"]["nll_excess"], 0.0)

    def test_invalid_cache_and_outcomes_are_rejected(self):
        x = batch()
        model = branch.ToneBranch()
        for wrong in (
            x._replace(lengths=x.lengths.float()),
            x._replace(lengths=torch.ones_like(x.lengths)),
            x._replace(slot=torch.full_like(x.slot, 3)),
            x._replace(anchor=torch.full_like(x.anchor, float("nan"))),
            x._replace(chrf=x.chrf + 1),
            x._replace(chrf=x.chrf[:, :, :2]),
            x._replace(rollout=x.rollout._replace(valid=~x.rollout.valid)),
            x._replace(teacher=x.teacher._replace(logp=x.teacher.logp + 0.2)),
        ):
            with self.assertRaises(ValueError):
                branch.objective(model, wrong)

    def test_no_invalid_special_ids_logits_or_unbounded_correction(self):
        with self.assertRaises(ValueError):
            branch.ordinary_mask([3], [0, 7], size=7)
        with self.assertRaises(ValueError):
            branch.first_eligible(
                torch.full((1, 1, 4), float("nan")),
                torch.ones(4, dtype=torch.bool),
                torch.ones(1, 1, dtype=torch.bool),
            )
        x = batch()
        for index, value in ((0, 0.1), (1, 0.7), (2, 0.1)):
            delta = torch.zeros_like(x.teacher.logp)
            delta[..., index] = value
            with self.assertRaises(ValueError):
                branch.logp_change(x.slot, x.teacher.logp, delta, x.teacher.valid)

    def test_source_plan_matches_the_fixed_controller(self):
        path = Path("experiments/encoder_v6/tone_branch_plan.json")
        plan = json.loads(path.read_bytes())
        self.assertEqual(plan["controller"]["parameters"], 16416)
        self.assertEqual(plan["training"]["steps"], 48)
        self.assertEqual(plan["training"]["seed"], 291947)
        self.assertEqual(plan["collection"]["max_train_paths"], 4336)
        self.assertFalse(plan["evaluation"]["promote"])
