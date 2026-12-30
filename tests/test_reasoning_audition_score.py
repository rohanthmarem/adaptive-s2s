import itertools
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import reasoning_audition as runner
from scripts import reasoning_audition_data as data
from scripts import reasoning_audition_design as design
from scripts import reasoning_audition_predict as predict
from scripts import reasoning_audition_score as score
from scripts.reasoning_audition_fit import ARMS
from scripts.reasoning_gain_store import digest, encode, read, save, sha


def grid():
    actors = [f"person_{i:02d}" for i in range(18)]
    rows = list(design.crema_grid(["cremad_" + a for a in actors], design.HELD_LINES[:2]))
    rows.extend(design.rav_grid(data.RAV))
    names = sorted(set(n for row in rows for n in row[2:]))
    locations = {n: i for i, n in enumerate(names) if n != rows[0][2]}
    held = design.inventory(rows, locations, False)
    spec = design.registration()
    frame = 'Use {goal} rather than {foil} for "{line}". Choose {value} instead of {other} if recording again.'
    queries, key = design.held_design(spec["language"], frame, held["pairs"], held["line"])
    custody = {"actors": held["actors"], "names": held["names"]}
    index = {"pairs": held["pairs"], "line": held["line"]}
    bank = {"y": np.zeros((len(locations), 8), dtype=np.float32)}
    bank["y"][:, 4] = 1
    fitted = {"weights": {name: {} for name in ARMS}, "tokens": [10, 12, 13], "gain": {}}
    present = queries["rows"][:, :2].min(1) >= 0
    native = {}
    for i, name in enumerate((*ARMS, "residual_swap")):
        actions = np.where(present, (np.arange(len(present)) + i) % 3, -1).astype(np.int8)
        native[name] = {
            "raw": np.array(fitted["tokens"], np.int32)[actions[present]],
            "unique": np.ones(present.sum(), dtype=bool), "actions": actions,
        }
    stub = {
        "native": native, "inferred": np.zeros((32, 2), np.int32), "hard": np.zeros(len(locations), np.int64),
        "present": present, "query_sha256": digest(queries),
        "predicted": np.where(present, 2, -1).astype(np.int8),
    }
    sealed = predict.seal_controls(stub, bank, queries, key)
    return custody, index, queries, key, bank, fitted, sealed, spec["score"]["controls"]


class ScoringTests(unittest.TestCase):
    def test_softmax_does_not_merge_other_votes_or_renormalize(self):
        y = np.zeros((3, 8))
        y[0, 6] = 10
        y[1, 4] = 10
        y[2, 3] = 10
        p = predict.listener(y)
        self.assertLess(p[0, 0], 0.001)
        self.assertLess(p[0].sum(), 0.01)
        instructions = np.array([[0, 0], [1, 0], [3, 1]])
        rows = np.array([[1, 2, 0], [1, 2, 1], [1, 2, 2], [0, 2, 0], [-1, 1, 1]])
        actual = predict.structured(p, rows, instructions)
        self.assertEqual(actual.tolist(), [0, 1, 2, 2, -1])
        self.assertEqual(predict.structured(np.full((2, 4), 0.2), np.array([[0, 1, 0]]), instructions)[0], 0)

    def test_retain_voice_only_other_and_rav_none(self):
        voice = {"": "100001", "fileName": "recording", "numResponses": "10", "A": "0",
                 "D": "1", "F": "7", "H": "1", "N": "1", "S": "0"}
        picture = voice | {"": "200000", "N": "10"}
        vector, exact = score.crema_votes([picture, voice], ["cremad_recording"])["cremad_recording"]
        self.assertEqual(exact, (Fraction(1, 10), Fraction(1, 10), 0, 0))
        self.assertEqual(vector[2], 0.7)
        for bad in ([picture], [voice, voice], [voice | {"numResponses": "9"}]):
            with self.assertRaises(ValueError):
                score.crema_votes(bad, ["cremad_recording"])
        key = {"indices": [4, 6, 3, 5, 0, 2, 1, 7]}

        def decode(values, scheme):
            return [None if n == 9 else scheme["indices"][n - 1] for n in values]

        rows = {"a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 9], "b": [9] * 10}
        rav = score.rav_votes(rows, rows, key, 9, decode)
        self.assertEqual(rav["a"][1], (Fraction(1, 10),) * 4)
        self.assertEqual(rav["b"][1], (0, 0, 0, 0))
        self.assertEqual(rav["a"][0][6], 0.1)
        self.assertEqual(rav["a"][0][8], 0.2)
        with self.assertRaises(ValueError):
            score.rav_votes({"a": [1] * 9}, ["a"], key, 9, decode)

    def test_realized_payoffs_ties_invalid_and_absence(self):
        matrix = np.array([[0.2, 0, 0.1, 0.7], [0.2, 0.6, 0.2, 0]])
        pairs = np.array([[0, 1], [-1, 1]])
        values, ok = score.utilities(matrix, pairs)
        self.assertEqual(ok.tolist(), [True, False])
        self.assertEqual(values[0, 0, 0, 0].tolist(), [0.2, 0.2, 0.2])
        self.assertEqual(values[0, 1, 1, 1].tolist(), [0.6, 0.0, 0.6])
        self.assertEqual(values[0, 3, 1, 1].tolist(), [0, 0.7, 0.6])
        self.assertTrue((values[1] == -1).all())
        actions = np.zeros((2, 4, 2, 2), np.int8)
        actions[0, 3, 1, 0] = -1
        self.assertEqual(score.scores(values, actions)[0, 3, 1, 0], -1)
        self.assertTrue((score.scores(values, actions)[1] == -1).all())
        with self.assertRaises(ValueError):
            score.scores(values, actions + 3)

    def test_switched_truth_requires_both_members(self):
        matrix = np.array([[0.8, 0, 0.1, 0.1], [0, 0.35, 0, 0.65]])
        values, _ = score.utilities(matrix, np.array([[0, 1]]))
        best = values.argmax(-1)
        goals = score.switched(values, best, True)
        costs = score.switched(values, best, False)
        self.assertGreater(goals["eligible"], 0)
        self.assertEqual(goals["both_correct"], goals["eligible"])
        self.assertEqual(costs["both_correct"], costs["eligible"])
        self.assertEqual(costs["eligible"], 2)
        self.assertEqual(score.switched(values, np.zeros_like(best), True)["both_correct"], 0)
        broken = best.copy()
        broken[:, :, 0] = -1
        self.assertEqual(score.switched(values, broken, False)["changed"], 0)

    def test_swap_keeps_action_semantics(self):
        grid_ = np.arange(32).reshape(2, 4, 2, 2)
        swaps = predict.alternatives(grid_)
        for i, g, c, o in np.ndindex(grid_.shape):
            self.assertEqual(swaps["take_swap"][i, g, c, o], grid_[i, g, c, 1 - o])
            self.assertEqual(swaps["goal_swap"][i, g, c, o], grid_[i, 3 - g, c, o])
            self.assertEqual(swaps["cost_swap"][i, g, c, o], grid_[i, g, 1 - c, o])

    def test_invalid_reasons_are_disjoint(self):
        present = np.ones(16, bool)
        present[7] = False
        actions = np.zeros(16, np.int8)
        actions[[0, 1, 2, 7]] = -1
        raw = np.array([248317, 248046, 32] + [10] * 12)
        unique = np.ones(15, bool)
        unique[0] = False
        item = {"raw": raw, "unique": unique, "actions": actions}
        report = score.invalid_reasons(item, present, np.arange(16)[::-1], slice(None))
        self.assertEqual(report, {"valid": 12, "missing_pair": 1, "tied_max": 1, "special": 1, "other_ordinary": 1})

    def test_exact_small_flip_inclusive_bounds(self):
        for units in ((1, 2, -4, 5, 0, 3), (0,) * 6, (-5, -4, -3, -2, -1, -6)):
            diff = [Fraction(u, i + 2) for i, u in enumerate(units)]
            values = [
                sum(s * x for s, x in zip(signs, diff, strict=True))
                for signs in itertools.product((-1, 1), repeat=len(diff))
            ]
            means = sorted(
                sum(subset) / size for size in range(1, len(diff) + 1)
                for subset in itertools.combinations(diff, size)
            )
            expected = sum(diff)
            report = score.exact_flip(diff)
            self.assertEqual(report["one_sided_count"], sum(x >= expected for x in values))
            self.assertEqual(report["two_sided_count"], sum(abs(x) >= abs(expected) for x in values))
            self.assertEqual(report["lower95"], float(means[len(values) // 20 - 1]))
            self.assertEqual(report["strictly_positive"], report["one_sided"] <= 0.05)

    def test_full_actor_lattice(self):
        stats = score.exact_flip([Fraction(1, 71)] * 18)
        self.assertEqual(stats["assignments"], 262144)
        self.assertEqual((stats["one_sided_count"], stats["two_sided_count"]), (1, 2))
        self.assertEqual(stats["lower95"], 1 / 71)

    def test_equal_actor_not_example_weighted(self):
        records = np.array([0, 0, 1], dtype=np.float64)[:, None, None, None]
        speakers = np.array(["a", "a", "b"])
        self.assertEqual(score.summary(records, speakers, True), {"actors": 2, "support": 3, "mean": 0.5})
        self.assertIsNone(score.summary(records, speakers, False)["mean"])

    def test_sealed_grid_all_arms_and_indices(self):
        custody, index, queries, key, bank, fitted, sealed, controls = grid()
        score.verify_predictions(custody, index, queries, key, bank, fitted, sealed, sealed, controls)
        self.assertEqual(set(sealed["actions"]), {"full", *controls})
        self.assertEqual(sealed["actions"]["full"].shape, (690, 4, 2, 2))
        for arm in sealed["actions"].values():
            self.assertEqual((arm == -1).sum(), 80)
        wrong = sealed | {"actions": sealed["actions"] | {"hard": np.zeros((690, 4, 2, 2))}}
        with self.assertRaises(ValueError):
            predict.replay(sealed, wrong, controls)
        with self.assertRaises(ValueError):
            predict.replay(sealed, sealed, controls[:-1])
        fake = custody | {"names": custody["names"][::-1]}
        with self.assertRaises(ValueError):
            score.validate_assignment(fake, index)
        sealed["blind"]["native"]["full"]["raw"][0] = 248319
        with self.assertRaises(ValueError):
            score.verify_predictions(custody, index, queries, key, bank, fitted, sealed, sealed, controls)

    def test_vote_source_stays_closed_on_replay_failure(self):
        custody, index, queries, key, bank, fitted, sealed, controls = grid()
        damaged = sealed | {"blind": sealed["blind"] | {"query_sha256": "0" * 64}}
        with patch.object(score, "source_votes", side_effect=AssertionError) as forbidden:
            with self.assertRaises(ValueError):
                score.score(custody, index, queries, key, bank, fitted, sealed, damaged, controls, lambda: None)
        forbidden.assert_not_called()

    def test_split_grade_and_report_only_after_seal(self):
        custody, index, queries, key, bank, fitted, sealed, controls = grid()
        mass = np.full((len(custody["names"]), 4), 0.1)
        exact = [(Fraction(1, 10),) * 4] * len(mass)
        with patch.object(score, "source_votes", return_value=(mass, exact)) as source:
            with patch.object(score, "exact_flip", return_value={"strictly_positive": False}) as flip:
                report = score.score(custody, index, queries, key, bank, fitted, sealed, sealed, controls, lambda: None)
        self.assertEqual(flip.call_count, len(controls))
        self.assertEqual({len(call.args[0]) for call in flip.call_args_list}, {18})
        source.assert_called_once_with(custody)
        self.assertEqual(report["crema"]["missing_pairs"], 5)
        self.assertEqual(report["rav"]["missing_pairs"], 0)
        self.assertEqual(report["scalar_recount"], len(sealed["actions"]) * 11040)
        self.assertFalse(report["promotion"] or report["intersection_signal"])
        self.assertAlmostEqual(report["rav"]["arms"]["again"]["payoff"]["grid"]["mean"], 0.4)
        self.assertNotIn("exact", report["rav"]["full_minus_control"]["again"])
        self.assertNotIn("cremad_", encode(report).decode())


class CustodyTests(unittest.TestCase):
    def test_custody_read_allowlist(self):
        for stage in runner.STAGES:
            get = runner.loader(stage, {name: "0" * 64 for name in ("custody", "training", "first", "second", "key")})
            with patch.object(runner, "read", side_effect=AssertionError):
                for field in ("custody", "training", "first", "second", "key"):
                    if field not in runner.READS[stage]:
                        with self.assertRaises(ValueError):
                            get(field)
        self.assertEqual([k for k, v in runner.READS.items() if "custody" in v], ["score"])
        self.assertEqual([k for k, v in runner.READS.items() if "training" in v], ["fit"])

    def test_failure_does_not_expose_text(self):
        try:
            raise ValueError("confidential utterance")
        except ValueError as error:
            redacted = runner.redacted(error)
        self.assertNotIn("confidential", json.dumps(redacted))
        self.assertEqual(redacted["type"], "ValueError")

    def test_previous_link_binds_scope_and_marker(self):
        proof = runner.scope("replay", "a" * 64, "b" * 64, "d" * 64, {"predict": "c" * 64})
        marker = encode({"scope": digest(proof), "start": "start", "until": "end"})
        item = proof | {
            "start": "start", "until": "end", "passed": True, "marker": sha(marker),
            "outputs": {"second": "d" * 64}, "promotion": False, "worker_s": 0.1,
            "peak_bytes": 1, "native": "e" * 64,
            "metrics": {"exact": True, "rows_per_arm": 11040, "actors": 23, "panels": 2},
        }
        outputs, identity = runner.validate_receipt(encode(item), proof, marker, 180, "e" * 64)
        self.assertEqual(outputs, item["outputs"])
        self.assertEqual(identity, item["native"])
        for changed in (
            {"previous": {}}, {"frame_sha256": "d" * 64}, {"promotion": True}, {"passed": False},
            {"native": "c" * 64}, {"worker_s": 181}, {"metrics": item["metrics"] | {"actors": 22}},
        ):
            with self.assertRaises(ValueError):
                runner.validate_receipt(encode(item | changed), proof, marker, 180, "e" * 64)

    def test_write_once_grade_attempt_before_open(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            with patch.object(runner, "PRIVATE", root), patch.object(runner, "PUBLIC", root):
                name = runner.cache("attempt_score")
                save(name, b"sealed")
                with self.assertRaises(FileExistsError):
                    save(name, b"retry")
                self.assertEqual(read(name), b"sealed")
                with self.assertRaises(ValueError):
                    runner.lineage("project", "a", "b", "c", {})
                with self.assertRaises(ValueError):
                    runner.loader("score", {"custody": "0" * 64})("training")
