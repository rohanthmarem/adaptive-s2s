import unittest
from dataclasses import replace

import numpy as np

from scripts.v6_interview_fusion_data import AUDIO, Clips, perturb, split
from scripts.v6_interview_fusion_metrics import (
    GAP,
    errors,
    evaluate,
    masks,
    ordinal,
    resample,
    summarize,
)
from scripts.v6_interview_fusion_model import (
    RANK_GRID,
    blocks,
    crossfit,
    design,
    held_out,
    masses,
    normalize,
    pair_rows,
    probabilities,
    product,
    project,
    rank_step,
    solve,
    solve_checked,
)


def toy(*, clear=False):
    keys = [f"id{a}_clip-{a}_{b // 6}_{b:02d}" for a in range(8) for b in range(12)]
    spk, video, fold = split(keys, 4)
    y = np.tile(np.array([0, 1, 1, 1, 1, 2, 1, 0, 2, 2, 1, 1]), 8)
    rng = np.random.default_rng(91)
    t = np.zeros(len(y)) if clear else rng.normal(size=len(y)) + y - 1
    v = {name: rng.normal(size=(len(t), 3)) for name in AUDIO}
    if clear:
        v["joint"][:, 0] = y - 1
    for name, perm in perturb(keys, spk, video, t).items():
        v[name] = v["joint"][perm]
    return Clips(spk, video, fold, t, rng.uniform(1, 8, len(y)), v), y


class PartitionTests(unittest.TestCase):
    def test_speaker_split_does_not_depend_on_label_or_clip_order(self):
        keys = [f"id{a}_v_{a}_{b}" for a in range(12) for b in range(a + 1)]
        spk, video, fold = split(keys, 4)
        self.assertEqual(len(set(video)), 12)
        np.testing.assert_array_equal(split(keys[::-1], 4)[2][::-1], fold)
        for s in set(spk):
            self.assertEqual(len(set(fold[spk == s])), 1)
        self.assertEqual([len(set(spk[fold == k])) for k in range(4)], [3] * 4)
        with self.assertRaisesRegex(ValueError, "Repeated clip"):
            split(keys + keys[:1], 4)
        with self.assertRaisesRegex(ValueError, "source video"):
            split(keys + ["id2_v_1_5"], 4)

    def test_matched_pairs_three_cycle_and_singleton(self):
        spk = np.array([0] * 5 + [1] * 4)
        video = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3])
        t = np.array([0, 1, -1, 2, 3, 6, 7, 8, 9])
        swaps = perturb(list("abcdefghi"), spk, video, t)
        np.testing.assert_array_equal(swaps["matched"], [2, 4, 0, 1, 3, 6, 5, 8, 7])
        np.testing.assert_array_equal(swaps["video"], [1, 0, 4, 2, 3, 7, 5, 6, 8])
        for name, perm in swaps.items():
            np.testing.assert_array_equal(spk, spk[perm])
            if name != "video":
                self.assertFalse((perm == np.arange(len(t))).any())

    def test_group_crossing_is_rejected(self):
        clips, y = toy()
        clips.fold[0] = (clips.fold[0] + 1) % 4
        with self.assertRaisesRegex(ValueError, "Fold overlap"):
            held_out(clips, y, 0)


class ModelTests(unittest.TestCase):
    def test_checked_linear_algebra_rejects_bad_system_and_projection(self):
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        np.testing.assert_array_equal(product(x.T, x), [[35.0, 44.0], [44.0, 56.0]])
        np.testing.assert_allclose(
            solve_checked(product(x.T, x), np.array([79.0, 100.0])), [1.0, 1.0]
        )
        with self.assertRaisesRegex(ValueError, "Hessian pivot"):
            solve_checked(np.zeros((2, 2)), np.ones(2))
        with self.assertRaisesRegex(ValueError, "Unstable projection"):
            project(x, x, np.ones(3) / 3, np.zeros_like(x))
        singular = np.column_stack((x, x[:, 0] * 3))
        np.testing.assert_allclose(project(singular, x, np.ones(3) / 3), 0, atol=1e-12)

    def test_equal_speaker_mass_and_intercept_only_fit(self):
        w = masses(np.array([0, 1, 1, 1]))
        np.testing.assert_allclose(w, [0.5, 1 / 6, 1 / 6, 1 / 6])
        logits = solve(np.ones((4, 1)), np.array([0, 1, 1, 2]), w, 0.1)
        np.testing.assert_allclose(
            probabilities(logits), np.tile([0.5, 1 / 3, 1 / 6], (4, 1)), atol=1e-7
        )
        np.testing.assert_array_equal(
            solve(np.zeros((4, 3)), np.array([0, 1, 1, 2]), w, 0.1, logits), logits
        )

    def test_projection_fits_training_only(self):
        v = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 1e7])
        w = np.full(5, 0.2)
        z = normalize(v, w)
        np.testing.assert_allclose(z[:5], (v[:5] - 2) / np.sqrt(2))
        x = np.column_stack((np.ones(len(v)), z))
        residual = project(x, np.column_stack((z**2, z)), w)
        np.testing.assert_allclose(x[:5].T @ residual[:5], 0, atol=1e-9)
        self.assertEqual(z[-1], 8)

    def test_matched_capacity_and_fixed_swap_coordinates(self):
        clips, _ = toy()
        train = np.flatnonzero(clips.fold != 0)
        held = np.flatnonzero(clips.fold == 0)
        idx = np.r_[train, np.tile(held, 4)]
        w = masses(clips.speaker[train])
        x = design(clips, idx, w, False)
        features = dict(blocks(clips, idx, w, x, False, True))
        self.assertEqual(features["fusion"].shape[1], 12)
        self.assertEqual(features["text_flexible"].shape[1], 12)
        self.assertEqual(features["bank"].shape[1], 36)
        alt = clips.voice["joint"].copy()
        alt[held] = clips.voice["matched"][held]
        replaced = replace(clips, voice=clips.voice | {"joint": alt})
        size = len(train) + len(held)
        ordinary = dict(blocks(replaced, idx[:size], w, x[:size], False, False))
        np.testing.assert_allclose(
            features["fusion"][len(train) :].reshape(4, len(held), -1)[2],
            ordinary["fusion"][len(train) :],
            atol=1e-12,
        )

    def test_rank_fisher_step_and_half_credit(self):
        pairs = pair_rows(np.array([0, 0, 1, 1]), np.array([0, 2, 1, 1]))
        grid = rank_step(np.array([[0.0], [1.0], [0.0], [3.0]]), np.zeros(4), pairs)
        self.assertEqual(len(pairs), 1)
        np.testing.assert_allclose(
            grid[1], [0.0] + [0.5 / (0.25 + r) for r in RANK_GRID[1:]]
        )

    def test_held_labels_and_other_held_examples_cannot_train_models(self):
        clips, y = toy()
        idx, ref, selected, curves = held_out(clips, y, 0)
        outcome = y.copy()
        outcome[idx] = -99
        other, changed, penalties, criteria = held_out(clips, outcome, 0)
        np.testing.assert_array_equal(idx, other)
        self.assertEqual((selected, curves), (penalties, criteria))
        for name in ref:
            np.testing.assert_array_equal(ref[name], changed[name])
        clips.words[idx[0]] = 1e4
        clips.seconds[idx[0]] = 1e3
        clips.voice["joint"][idx[0]] = 1e4
        _, changed, penalties, criteria = held_out(clips, y, 0)
        self.assertEqual((selected, curves), (penalties, criteria))
        for name in ref:
            np.testing.assert_allclose(ref[name][1:], changed[name][1:], atol=1e-10)

    def test_known_voice_signal_and_null_fallback(self):
        clips, y = toy(clear=True)
        estimates, selection, _ = crossfit(clips, y)
        with self.assertRaisesRegex(ValueError, "Frozen forecast"):
            evaluate(clips, y, {"fusion": clips.words}, estimates, draws=100)
        self.assertIn("v5_fusion", estimates)
        self.assertFalse(set(estimates) & set(AUDIO))
        report = evaluate(clips, y, {"words": clips.words}, estimates, draws=100)
        self.assertTrue(all(s["fusion"] is not None for s in selection))
        self.assertEqual(report["ordinal"]["all"]["arms"]["fusion"]["score"], 1.0)
        self.assertEqual(report["ordinal"]["all"]["arms"]["text"]["score"], 0.5)
        self.assertEqual(report["classification"]["pooled"]["fusion"]["accuracy"], 1.0)
        clips.voice["joint"].fill(0)
        _, forecasts, selection, _ = held_out(clips, y, 0)
        self.assertIsNone(selection["fusion"])
        np.testing.assert_array_equal(forecasts["fusion"], forecasts["text"])


class MetricTests(unittest.TestCase):
    def test_hard_subset_and_speaker_mean_concordance(self):
        clips = Clips(
            np.array([0, 0, 0, 1, 1]),
            np.array([0, 0, 1, 2, 2]),
            np.array([0, 0, 0, 1, 1]),
            np.array([0, 0.25, 0.250001, 4, 4]),
            np.ones(5),
            {},
        )
        y = np.array([0, 1, 2, 2, 0])
        cells = masks(clips, y, np.array([0, 0, 1]), np.array([1, 2, 2]))
        np.testing.assert_array_equal(cells[GAP], [True, False, True])
        scores = {"text": clips.words, "fusion": y}
        results = ordinal(clips, y, scores, 100)
        self.assertEqual(results["all"]["pairs"], 4)
        self.assertEqual(
            results["all"]["posthoc_influence"]["pair_weighted_delta"], 0.125
        )
        self.assertEqual(results["all"]["arms"]["text"]["score"], 0.75)
        self.assertEqual(results["same_recording_and_hard"]["pairs"], 2)
        self.assertEqual(results["opposite_labels"]["pairs"], 2)

    def test_paired_bootstrap_uses_whole_speakers_and_correct_loss_sign(self):
        counts = resample(3, 300)
        np.testing.assert_array_equal(counts.sum(axis=1), np.full(300, 3))
        points = np.array([[0, 1], [1, 2], [3, 4]])
        summary = summarize(["fusion", "text"], points, 300, ["fusion-text"], loss=True)
        self.assertEqual(summary["comparisons"]["fusion-text"]["wins"], 3)
        np.testing.assert_allclose(
            summary["comparisons"]["fusion-text"]["paired95"], [-1, -1]
        )

    def test_confusion_rescues_and_harms(self):
        y = np.array([0, 1, 1, 2])
        probs = {
            k: 0.7 * np.eye(3)[v] + 0.1
            for k, v in (("text", [1, 1, 1, 2]), ("fusion", [0, 1, 2, 2]))
        }
        result = errors(np.array([0, 0, 1, 1]), y, probs, 100)
        row = result["pooled"]["fusion"]
        self.assertEqual(row["rescued_by_true_class"], [1, 0, 0])
        self.assertEqual(row["harmed_by_true_class"], [0, 1, 0])
        self.assertEqual(
            row["confusion_true_by_predicted"], [[1, 0, 0], [0, 1, 1], [0, 0, 1]]
        )
        self.assertEqual(
            result["paired_pooled"]["fusion-text"]["accuracy"]["delta"], 0.0
        )
