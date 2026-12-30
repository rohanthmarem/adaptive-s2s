import unittest

import numpy as np

from scripts import v6_choice_report as link
from scripts import v6_licensed_choice as choice


def corpus():
    return [
        {
            "speaker": actor,
            "id": f"{actor}_{script}_{voice}_XX",
            "sentence_code": script,
            "text": choice.WORDS[i] + ".",
            "label_idx": j + 4,
            "label": label,
            "modal_human_label": "neutral",
        }
        for actor in ("cremad_1004", "cremad_1002")
        for i, script in enumerate(choice.SCRIPTS)
        for j, (voice, label) in enumerate(
            zip(choice.VOICES, ("neutral", "sad"), strict=True)
        )
    ]


class ChoiceAlignmentTests(unittest.TestCase):
    def test_anonymous_actor_order_keeps_both_words_and_disagreement(self):
        idx, modal = link.align(corpus(), 2)
        self.assertEqual(idx.tolist(), [[[4, 5], [6, 7]], [[0, 1], [2, 3]]])
        self.assertEqual(modal.tolist(), np.zeros_like(idx).tolist())

    def test_duplicate_or_absent_voice_or_stale_fact_fails(self):
        rows = corpus()
        for corrupted in (rows + rows[:1], rows[:-1], rows[4:], rows[::-1] + rows[-1:]):
            with self.assertRaises(ValueError):
                link.align(corrupted, 2)
        for key in ("speaker", "text", "sentence_code", "label", "label_idx", "id"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                link.align([*rows[:-1], rows[-1] | {key: "changed"}], 2)

    def test_uses_one_clip_only_and_abstains_on_tie(self):
        idx, _ = link.align(corpus(), 2)
        pred = np.zeros((3, 4, 4, 8, 8), np.float32)
        pred[:, 0, :, :, 4] = 45
        pred[:, 2, :, :, 4] = 1
        pred[:, 2, :, :, 5] = [0, 2, 1, 2, 2, 0, 0, 2]
        pred[2, 2, :, 7, 5] = -2
        self.assertEqual(
            link.route(pred, 4, 2, idx).tolist(),
            [[[1, 0], [0, 0]], [[0, 1], [-1, 1]]],
        )
        pred[:, 2, :, 2, 5] = 1 + 5e-7
        self.assertEqual(link.route(pred, 4, 2, idx)[1, 1, 0], -1)
        pred[:, 2, :, 2, 5] = 3
        self.assertEqual(link.route(pred, 4, 2, idx)[1, 1, 0], 1)

    def test_timeline_leak_or_invalid_scores_fail(self):
        idx, _ = link.align(corpus(), 2)
        p = np.zeros((3, 5, 4, 8, 8), np.float32)
        for wrong in (
            p[:1],
            p[:, :4],
            p[:, :, :1],
            p.astype(np.float64),
            p[:, :, :, :7],
        ):
            with self.assertRaises(ValueError):
                link.route(wrong, 5, 3, idx)
        for value in (0.00001, np.nan, np.inf):
            p[1, 3, 3, 0, 0] = value
            with self.assertRaises(ValueError):
                link.route(p, 5, 3, idx)

    def test_no_head_reselection_and_paired_block_intervals(self):
        correct = np.zeros((3, 126), np.float32)
        _, lookup = choice._panel()
        for i, (active, reverse, fixed, _) in enumerate(choice.CORE):
            correct[:, lookup[i, active, :2]] = np.array([reverse, reverse ^ 1]) * 2 - 1
            correct[:, lookup[i, 1 - active]] = fixed * 2 - 1
        for i, (_, forced) in enumerate(choice.EXCEPTIONS, len(choice.CORE)):
            correct[:, lookup[i]] = forced * 2 - 1
        routes = np.broadcast_to(np.arange(2), (3, 2, 2)).copy()
        other = routes.copy()
        other[:2] = 0
        trial = link.paired(
            {"attention": correct, "base": -correct[:1]},
            {"gated": routes, "small": other},
        )
        self.assertAlmostEqual(trial["encoders"]["small"]["strict4"]["delta"], 2 / 3)
        self.assertEqual(trial["scorers"]["base"]["strict4"]["low"], 1)
        reversed_seeds = correct.copy()
        reversed_seeds[1:] *= -1
        trial = link.paired(
            {"attention": reversed_seeds}, {"gated": routes, "small": other}
        )
        self.assertAlmostEqual(trial["encoders"]["small"]["strict4"]["delta"], 2 / 9)

    def test_pairing_requires_independent_recording_ids(self):
        rows = corpus()
        self.assertNotEqual(link.ids(rows), link.ids(rows[::-1]))
        self.assertNotEqual(link.ids(rows), link.ids(rows + rows[:1]))
