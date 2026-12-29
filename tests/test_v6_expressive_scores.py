import hashlib
import json
import unittest
from typing import NamedTuple
from unittest.mock import patch

import numpy as np

from scripts import v6_expressive_probes as probes
from scripts import v6_expressive_scores as scores


class Group(NamedTuple):
    actor: str
    text_sha256: str
    family: str
    recordings: tuple


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def registration(groups):
    return {
        "held": [sum(g.actor == actor for g in groups) for actor in probes.ACTORS],
        "groups": len(groups),
        "sha256": sha("".join("\t".join((g.actor, g.text_sha256, *g.recordings)) + "\n" for g in groups)),
    }


def fixture(counts=(3, 4, 5, 6), skip_happy=False, collision=False):
    groups = {"primary": [], "extended": []}
    records, labels = [], []
    for s, (actor, count) in enumerate(zip(probes.ACTORS, counts, strict=True)):
        for i in range(count):
            family = f"prompt{s}take{i}" if not collision or s != 1 else f"prompt0take{i}"
            styles = ("default", "confused", "sad") if skip_happy and not i else ("default", "confused", "sad", "happy")
            ids = tuple(f"{actor}_{style}_{i:05d}" for style in styles)
            group = Group(actor, sha(f"Prompt {s} take {i}"), family, ids)
            groups["primary"].append(group._replace(recordings=ids[:3]))
            if len(ids) == 4:
                groups["extended"].append(group)
            for label, uid in enumerate(ids):
                records.append({"uid_sha256": sha(uid), "pcm_sha256": sha("wave" + uid), "samples": 16000})
                labels.append(label)
    manifest = {
        "source": {"panels": {key: registration(value) for key, value in groups.items()}, "target_rate": 16000},
        "records": records,
    }
    n = len(records)
    arrays = {
        "samples": np.full(n, 16000, dtype=np.int64),
        "pcm_sha256": np.array([row["pcm_sha256"] for row in records], dtype="S64"),
        "small_logits": np.zeros((n, 8), np.float32),
        "small": np.zeros((n, 640), np.float32),
        "pair24": np.zeros((n, 2048), np.float32),
    }
    for i, label in enumerate(labels):
        if label != 1:
            arrays["small_logits"][i, (4, -1, 5, 3)[label]] = 8
        arrays["small"][i, label] = 1
        arrays["pair24"][i, label] = 1
    arrays["pair_logits"] = arrays["small_logits"].copy()
    return groups, manifest, arrays


class Ridge(unittest.TestCase):
    def test_smaller_system_matches_independent_intercept_fit_for_both_target_blocks(self):
        rng = np.random.default_rng(71)
        for n, d in ((13, 5), (5, 17)):
            with self.subTest(training=n, dimensions=d):
                x = rng.normal(size=(n + 3, d)).astype(np.float32)
                x[:, 0] = 0.25
                x[:, 1] *= 1e-7
                y = rng.normal(size=(n, 6))
                original = x.copy()
                train, held = np.arange(n), np.arange(n, n + 3)
                ref = x.astype(np.float64)
                ref -= ref[:n].mean(0)
                ref /= np.maximum(ref[:n].std(0), 1e-5)
                ref = np.column_stack((ref, np.ones(len(x))))
                penalty = np.eye(d + 1)[:d]
                beta = np.linalg.lstsq(
                    np.vstack((ref[:n], penalty)), np.vstack((y, np.zeros((d, 6)))), rcond=None
                )[0]
                with patch.object(np.linalg, "solve", wraps=np.linalg.solve) as solve:
                    result = probes.ridge(x, train, y, held)
                solve.assert_called_once()
                self.assertEqual(solve.call_args.args[0].shape, (min(n, d), min(n, d)))
                self.assertEqual(solve.call_args.args[1].shape[1], 6)
                np.testing.assert_allclose(result, ref[n:] @ beta, atol=1e-10, rtol=1e-10)
                np.testing.assert_array_equal(x, original)
                x[-1] *= 1e6
                replay = probes.ridge(x, train, y, held)
                np.testing.assert_allclose(result[0], replay[0], atol=1e-11)

    def test_overlapping_or_duplicate_fit_indices_are_rejected(self):
        x = np.arange(15, dtype=np.float32).reshape(5, 3)
        for ids in ([0, 1, 2], [1, 1, 3], [0, -1, 3]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                probes.ridge(x, np.array(ids), np.eye(3), np.array([2, 4]))

    def test_joint_targets_use_one_seeded_shuffle_per_group(self):
        ref = np.random.default_rng(291229)
        expected = np.array([ref.permutation(4) for _ in range(21)])
        joined = probes.targets(21, 4)
        self.assertEqual(joined.shape, (21, 4, 8))
        np.testing.assert_array_equal(joined[:, :, :4], np.tile(np.eye(4), (21, 1, 1)))
        np.testing.assert_array_equal(joined[:, :, 4:], np.eye(4)[expected])
        np.testing.assert_array_equal(probes.targets(21, 4), joined)
        self.assertGreater(len(np.unique(expected, axis=0)), 1)


class Evaluation(unittest.TestCase):
    def test_registered_panels_all_arms_controls_and_joint_solves(self):
        groups, manifest, arrays = fixture(skip_happy=True)
        with patch.object(np.linalg, "solve", wraps=np.linalg.solve) as solve:
            result = scores.evaluate(groups, manifest, arrays)
        self.assertEqual(solve.call_count, 24)
        for j in range(0, 24, 3):
            joined = solve.call_args_list[j].args[1]
            half = joined.shape[1] // 2
            self.assertTrue(np.any(joined[:, :half] != joined[:, half:]))
            np.testing.assert_allclose(joined, solve.call_args_list[j + 1].args[1])
        self.assertEqual([c.args[1].shape[1] for c in solve.call_args_list], [6] * 12 + [8] * 12)
        encoded = json.dumps(result, allow_nan=False)
        self.assertNotIn("prompt0", encoded)
        self.assertNotIn("ex01_sad_", encoded)
        for name, k, groups_count in (("primary", 3, 18), ("extended", 4, 14)):
            panel = result[name]
            self.assertEqual(panel["groups"], groups_count)
            self.assertEqual(panel["clips"], k * groups_count)
            self.assertTrue(panel["four_folds_available"])
            self.assertEqual(set(panel["folds"]), set(probes.ACTORS))
            for arm in ("small", "pair"):
                zero = panel["zero_shot"][arm]
                self.assertEqual(zero["speaker_mean"]["sad_vs_default"], 1.0)
                self.assertEqual(zero["pooled"]["known_top1"]["n"], groups_count * (k - 1))
                self.assertNotIn("confused", zero["pooled"]["known_by_style"])
                self.assertEqual(zero["pooled"]["histogram"]["confused"], [groups_count] + [0] * 7)
                self.assertEqual(set(zero["pooled"]["confused_uncertainty"]), set(panel["styles"]) - {"confused"})
                self.assertTrue(all(v == 1 for v in zero["speaker_mean"]["confused_uncertainty"].values()))
                self.assertEqual("happy_vs_default" in zero["pooled"], k == 4)
            fit = panel["learned_probe"]
            for arm in ("small", "pair24"):
                self.assertEqual(fit[arm]["speaker_mean"]["macro_f1"], 1.0)
                self.assertEqual(fit[arm]["pooled"]["balanced_accuracy"], 1.0)
                self.assertEqual(fit[arm + "_shuffled"]["pooled"]["n"], k * groups_count)
            for control in ("constant", "duration_only"):
                self.assertAlmostEqual(fit[control]["speaker_mean"]["macro_f1"], 2 / (k * (k + 1)))
                self.assertAlmostEqual(fit[control]["speaker_mean"]["balanced_accuracy"], 1 / k)

    def test_ranking_ties_invalid_losses_and_unknown_over_all_eight(self):
        groups, manifest, arrays = fixture((3, 3, 3, 3))
        z = arrays["pair_logits"]
        z[0] = 0
        z[2] = 0
        z[2, 5] = 9e-7
        z[4, 4] = 0
        z[4, 7] = 10000
        z[5, 7] = 40000
        z[6, 5] = -1
        z[10, 7] = np.nan
        result = scores.evaluate(groups, manifest, arrays)["primary"]["zero_shot"]
        actor = result["pair"]["per_speaker"]["ex01"]
        rank = actor["sad_vs_default"]
        self.assertEqual((rank["n"], rank["wins"], rank["ties"], rank["losses"], rank["incomplete"]), (3, 0, 1, 2, 1))
        self.assertAlmostEqual(rank["score"], 1 / 6)
        self.assertEqual(actor["invalid_by_style"]["sad"], 1)
        self.assertEqual(actor["known_top1"]["n"], 6)
        self.assertEqual(actor["histogram"]["default"][7], 1)
        self.assertEqual(actor["confused_uncertainty"]["sad"]["incomplete"], 1)
        self.assertEqual(actor["confused_uncertainty"]["sad"]["wins"], 0)
        self.assertEqual(result["small"]["speaker_mean"]["sad_vs_default"], 1.0)

    def test_invalid_probe_examples_remain_false_negatives_without_other_arm_loss(self):
        groups, manifest, arrays = fixture()
        arrays["small"][2, 0] = np.inf
        panel = scores.evaluate(groups, manifest, arrays)["primary"]
        current = panel["learned_probe"]["small"]
        speaker = current["per_speaker"]["ex01"]
        self.assertEqual(speaker["n"], 9)
        self.assertEqual(speaker["invalid_by_style"]["sad"], 1)
        self.assertEqual(speaker["confusion"][2], [0, 0, 2, 1])
        self.assertAlmostEqual(speaker["macro_f1"], (2 + 4 / 5) / 3)
        self.assertAlmostEqual(current["speaker_mean"]["balanced_accuracy"], (8 / 9 + 3) / 4)
        self.assertAlmostEqual(current["pooled"]["balanced_accuracy"], 53 / 54)
        self.assertEqual(panel["folds"]["ex02"]["views"]["small"]["dropped_train_groups"], 1)
        self.assertEqual(panel["folds"]["ex01"]["views"]["small"]["dropped_train_groups"], 0)
        self.assertEqual(panel["learned_probe"]["pair24"]["speaker_mean"]["macro_f1"], 1)
        self.assertEqual(panel["zero_shot"]["small"]["speaker_mean"]["known_top1"], 1)
        arrays["small"][:12] = np.nan
        unavailable = scores.evaluate(groups, manifest, arrays)["primary"]["learned_probe"]["small"]
        self.assertIsNone(unavailable["speaker_mean"])
        self.assertEqual(unavailable["pooled"]["n"], 54)
        self.assertEqual(unavailable["per_speaker"]["ex02"]["invalid_by_style"]["sad"], 4)

    def test_real_purge_before_train_and_suppression_when_a_speaker_disappears(self):
        groups, source, arrays = fixture((4, 5, 3, 4), collision=True)
        with patch.object(probes, "ridge", wraps=probes.ridge) as calls:
            primary = scores.evaluate(groups, source, arrays)["primary"]
        split = primary["folds"]["ex01"]
        self.assertEqual(split["purged"], 4)
        self.assertEqual(split["train_groups"], 8)
        self.assertEqual(split["train_actors"], 3)
        for call in calls.call_args_list[:3]:
            train, held = call.args[1], call.args[3]
            self.assertFalse(set(train) & set(range(32)))
            self.assertEqual(len(train), 24)
            self.assertFalse(set(train) & set(held))
        self.assertFalse(primary["four_folds_available"])
        self.assertIsNone(primary["learned_probe"]["small"]["speaker_mean"])
        self.assertEqual(primary["folds"]["ex02"]["train_actors"], 2)
        self.assertFalse(primary["folds"]["ex02"]["eligible"])

    def test_empty_extended_or_missing_speaker_never_produces_four_fold_claim(self):
        empty = scores.evaluate(*fixture((1, 1, 1, 1), skip_happy=True))["extended"]
        self.assertEqual(empty["groups"], 0)
        self.assertIsNone(empty["zero_shot"]["small"]["speaker_mean"])
        self.assertIsNone(empty["learned_probe"]["small"]["pooled"]["macro_f1"])
        missing = scores.evaluate(*fixture((0, 3, 4, 5)))["primary"]
        self.assertFalse(missing["four_folds_available"])
        self.assertIsNone(missing["learned_probe"]["duration_only"]["speaker_mean"])

    def test_pcm_join_is_order_independent(self):
        groups, source, arrays = fixture()
        expected = scores.evaluate(groups, source, arrays)
        reordered = {name: value[::-1] for name, value in arrays.items()}
        self.assertEqual(scores.evaluate(groups, source, reordered), expected)
        self.assertNotEqual(expected["primary"]["groups"], 0)

    def test_only_the_permuted_held_view_loses_its_style_signal(self):
        groups, source, arrays = fixture()
        for start in range(0, 12, 4):
            block = arrays["pair24"][start:start + 4]
            block[:] = np.roll(block, 1, axis=0)
        fit = scores.evaluate(groups, source, arrays)["extended"]["learned_probe"]
        self.assertEqual(fit["pair24"]["per_speaker"]["ex01"]["macro_f1"], 0)
        self.assertEqual(fit["small"]["per_speaker"]["ex01"]["macro_f1"], 1)
        self.assertEqual(fit["duration_only"]["per_speaker"]["ex01"]["balanced_accuracy"], 0.25)

    def test_wrong_or_missing_identity_structural_damage_and_leakage_fail(self):
        for case in ("duplicate", "foreign", "missing", "duration", "extra", "shape", "panel", "nested", "uid"):
            groups, source, arrays = fixture()
            if case == "duplicate":
                arrays["pcm_sha256"][0] = arrays["pcm_sha256"][1]
            if case == "foreign":
                arrays["pcm_sha256"][0] = b"f" * 64
            if case == "missing":
                arrays = {name: value[:-1] for name, value in arrays.items()}
            if case == "duration":
                arrays["samples"][0] += 1
            if case == "extra":
                arrays["style"] = np.arange(len(arrays["samples"])) % 4
            if case == "shape":
                arrays["small_logits"] = arrays["small_logits"][:, :7]
            if case == "panel":
                source["source"]["panels"]["primary"]["sha256"] = "0" * 64
            if case == "nested":
                g = groups["extended"][0]
                groups["extended"][0] = g._replace(family="other")
            if case == "uid":
                source["records"][0]["uid_sha256"] = "0" * 64
            with self.subTest(case=case), self.assertRaises(ValueError):
                scores.evaluate(groups, source, arrays)
