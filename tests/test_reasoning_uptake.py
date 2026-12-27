import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_uptake_data import Event, Question, Response, labels, transcript
from reasoning_uptake_model import (
    Sample,
    acoustic,
    features,
    prefix,
    shuffles,
    targets,
    train,
)
from reasoning_uptake_score import change, losses, staging, summarize
from reasoning_uptake_study import readout, tensor_hash
from reasoning_uptake_verify import independent

ROW = {
    "meeting": "M",
    "speakers": {"A": "u", "B": "v"},
    "samples": 160000,
    "split": "test",
}


class Archive:
    def __init__(self, delay=100000, code=9, *, same=None, noise=None):
        self.reads = []
        speaker = '<w n:id="a" starttime="1.001" endtime="2">p</w><w n:id="x" punc="true">?</w>'
        if same is not None:
            speaker += f'<w n:id="c" starttime="{same}" endtime="3">c</w>'
        onset = 2 + delay / 1000000
        other = f'<w n:id="b" starttime="{onset:.6f}" endtime="7">q</w>'
        if noise is not None:
            other += f'<vocalsound n:id="v" starttime="1" endtime="{noise}"/>'
        self.files = {
            "words/M.A.words.xml": speaker,
            "words/M.B.words.xml": other,
            "dialogueActs/M.adjacency-pairs.xml": '<pair><n:pointer role="source" href="#id(s)"/><n:pointer role="target" href="#id(t)"/></pair>',
        }
        for ch, key, number, w in (("A", "s", 11, "a"), ("B", "t", code, "b")):
            self.files[f"dialogueActs/M.{ch}.dialog-act.xml"] = (
                f'<dact n:id="{key}"><n:pointer role="da-aspect" href="#id(ami_da_{number})"/><n:child href="#id({w})"/></dact>'
            )

    def read(self, path):
        self.reads.append(path)
        return f'<doc xmlns:n="http://nite.sourceforge.net/">{self.files[path]}</doc>'


def sample(i):
    return Sample(
        str(i),
        str(i // 6),
        str(i % 3),
        str(i % 7),
        i % 4,
        500 + i,
        {"one", str(i % 2)},
        {"two"},
        (i % 4,),
        (i % 3,),
        (float(i), float(i % 7)),
        None,
    )


class TimingTests(unittest.TestCase):
    def check(self, archive, old=frozenset()):
        src = transcript(archive, ROW)
        with self.assertRaisesRegex(ValueError, "Unreleased"):
            labels(archive, ROW, src)
        self.assertTrue(all(p.startswith("words/") for p in archive.reads))
        main = list(readout(archive, ROW, src, old))
        self.assertEqual(main, independent(archive, ROW, src, old))
        return main[0]

    def test_interval_and_exact_links(self):
        for delta, expected in ((99999, -1), (100000, 1), (4000000, 1), (4000001, -1)):
            self.assertEqual(self.check(Archive(delta))[0].route, expected)
        self.assertEqual(self.check(Archive(code=4))[0].route, 0)
        for c in (1, 2, 3, 5, 6, 11):
            self.assertEqual(self.check(Archive(code=c))[0].route, -1)
        z = Archive()
        z.files["dialogueActs/M.adjacency-pairs.xml"] = ""
        self.assertEqual(self.check(z)[0].route, -1)

    def test_self_restart_and_ties_are_not_skipped(self):
        self.assertEqual(self.check(Archive(same=2.05))[0].outcome, "self")
        self.assertEqual(self.check(Archive(same=2.1))[0].outcome, "tie")

    def test_previous_links_removed_in_both_directions(self):
        self.assertEqual(self.check(Archive(), {"s"})[1:], (True, True))
        z = Archive()
        z.files["dialogueActs/M.adjacency-pairs.xml"] += (
            '<pair><n:pointer role="source" href="#id(z)"/><n:pointer role="target" href="#id(t)"/></pair>'
        )
        self.assertEqual(self.check(z, {"z"})[1:], (False, True))

    def test_overlap_window(self):
        self.assertEqual(len(transcript(Archive(noise="1.2"), ROW).questions), 1)
        self.assertFalse(transcript(Archive(noise="1.200001"), ROW).questions)

    def test_no_future_or_pre_window_acoustic_samples(self):
        for t in range(0, 20000, 137):
            q = Question((Event("i", "A", t, 1_100_000 + t, "x"),))
            a, b = q.frame_range
            self.assertGreaterEqual((a - 1) * 20000, q.window_start)
            self.assertLessEqual(b * 20000, q.last.end - 80000)
        f = np.zeros((75, 42))
        ref = acoustic(f, q)
        f[:a, :] = np.nan
        f[b:, :] = np.nan
        f[:, 0:32] = np.nan
        self.assertEqual(acoustic(f, q), ref)

    def test_context_from_preceding_finished_words_only(self):
        q = Question((Event("w", "A", 300000, 700000, "a"),))
        a = Event("1", "B", 0, 200000, "yes")
        b = Event("2", "B", 100000, 300001, "no")
        c = Event("3", "B", 950000, 1260000, "later")
        self.assertEqual(prefix(q, [a], ["a"]), prefix(q, [a, b, c], ["a"]))


class EvaluationTests(unittest.TestCase):
    def test_auxiliary_labels_change_training_mass_only(self):
        rows = [
            Response("assess", 5, 9, 200000, True),
            Response("other", 11),
            Response("other", 4),
        ]
        np.testing.assert_allclose(
            targets(rows, 1, True), [[2 / 3, 1.0, 0.0], [1.5, 0.5, 0]]
        )
        np.testing.assert_array_equal(targets(rows, 1, False), [[1, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(targets(rows, 0, True), targets(rows, 0, False))

    def test_vocabulary_and_scaling_stop_at_fit(self):
        rows = [sample(i) for i in range(20)]
        modified = rows[:12] + [
            replace(x, surface={"alien"}, contour=(3000.0, 1.0)) for x in rows[12:]
        ]
        before, sc = features(rows, 12)
        after, sc2 = features(modified, 12)
        self.assertEqual(sc, sc2)
        for field in before:
            np.testing.assert_equal(before[field][:12], after[field][:12])
        self.assertFalse(after["previous"].any())

    def test_shuffles_are_speaker_derangements(self):
        rows = [sample(i) for i in range(32)]
        ids = np.arange(len(rows))
        for draw in shuffles(rows, 72):
            np.testing.assert_equal(np.sort(draw), ids)
            self.assertFalse(np.any(draw == ids))
            np.testing.assert_equal(draw % 3, ids % 3)

    def test_probability_loss_and_defer_decision(self):
        truth = np.array([0, 1, -1])
        p = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 0.75]])
        self.assertEqual(staging(p, truth, 0.5), {"correct": 2, "wrong": 0, "defer": 1})
        np.testing.assert_allclose(losses(p, truth)["joint_brier"], 0)
        both = np.stack((p, 1 - p))
        np.testing.assert_allclose(losses(both, truth)["route_brier"][:2], 0.5)

    def test_team_equal_weight_and_direction(self):
        result = change(np.array(["a", "a", "b"]), np.array([0.5, 0.5, 1.0]))
        self.assertEqual(result["team_mean"], 0.75)
        self.assertEqual(result["sign_p_one_sided"], 0.25)

    def test_training_replay_and_report(self):
        rows = [sample(i) for i in range(48)]
        y = [
            Response("assess", 11, 9, 100000, True),
            Response("inform", 5, 4, 250000, True),
            Response("other", 0),
        ]
        cfg = {"shuffle_seed": 71295, "inverse_penalties": [0.03, 0.3, 3.0]}
        predictions, model, _, _, meta, _ = train(rows, y * 8, y * 4, cfg)
        self.assertEqual(meta, json.loads(json.dumps(meta)))
        self.assertEqual(
            tensor_hash(model), tensor_hash(train(rows, y * 8, y * 4, cfg)[1])
        )
        masks = {
            "team": np.array([x.team for x in rows[36:]]),
            "split": np.array(["test"] * 12),
            "unseen": np.ones(12, bool),
        }
        replies = [replace(r, target_id=str(i)) for i, r in enumerate(y * 4)]
        report = summarize(predictions, replies, masks, np.arange(12) != 0, meta)
        self.assertEqual(report["new_questions"], 11)
        self.assertEqual(report["unique_primary_replies"], 7)
        self.assertFalse(report["passes"])
        json.dumps(report, allow_nan=False)
