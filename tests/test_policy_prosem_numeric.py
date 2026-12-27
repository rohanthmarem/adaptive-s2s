import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import policy_prosem as public
from scripts import policy_prosem_run as runner
from scripts.policy_prosem_features import VIEWS, describe
from scripts.policy_prosem_models import RECIPES, combine, fit, forecast, freeze_model, normalizer


def utterance(shift=0.):
    x = np.zeros((80, 42), dtype=np.float64)
    u = np.linspace(0., 1., len(x))
    x[:, 32] = np.sin(10. * np.pi * u)
    x[:, 33] = (shift + 3 * np.sin(6. * np.pi * u) + 2 * u) / 9
    x[:, 36] = 1.
    x[:, 37] = .8
    x[:, 38] = u
    x[:, 40] = 1.
    return x


class ContourControls(unittest.TestCase):
    def test_paired_interval_resamples_the_two_readers_together(self):
        keys, labels = list("abcd"), [0, 1, 1, 2]
        groups = ["x", "x", "y", "y"]
        scores = np.eye(7)[labels]
        wrong = scores[[1, 0, 3, 2]]
        panels = {"FEMALE": (keys, labels, groups, keys, scores), "MALE": (keys, labels, groups, keys, wrong)}
        predicates = {r: ["a", "a", "b", "b"] for r in public.READERS}
        result = public.paired_effect(panels, predicates, replicates=20)
        self.assertEqual(result["pairs"], 4)
        self.assertEqual(result["control_both_correct"], 2)
        self.assertEqual(result["ci95"], [0., 0.])
        controls = {r: (keys, wrong) for r in public.READERS}
        result = public.paired_effect(panels, predicates, controls=controls, replicates=20)
        self.assertEqual(result["ci95"], [.5, .5])
        predicates["FEMALE"][0] = "other"
        with self.assertRaises(ValueError):
            public.paired_effect(panels, predicates, replicates=20)

    def test_relative_register_and_lexical_filterbank_do_not_change_decisions_inputs(self):
        a = utterance()
        b = utterance(8.)
        b[:, :32] = -3.
        b[:, 34:36] = 1.5
        b[:, 39] = -1.
        b[:, 41] = 1.
        before, after = describe(a), describe(b)
        for arm in public.ARMS:
            np.testing.assert_allclose(combine(before, arm), combine(after, arm), atol=1e-9)

    def test_no_pitch_withholds_voicing_flags_quality_and_any_frequency_based_segmentation(self):
        clean = utterance()
        other = clean.copy()
        other[:, 33:39] = -1.
        other[:, 41] = 0.
        first, second = describe(clean), describe(other)
        for arm in ("no_pitch", "duration"):
            np.testing.assert_array_equal(combine(first, arm), combine(second, arm))
        self.assertFalse(np.array_equal(combine(first, "pitch"), combine(second, "pitch")))

    def test_initial_and_final_normalize_inside_their_own_windows_only(self):
        original = utterance()
        for key, affected in (("initial", slice(25, 80)), ("final", slice(0, 55))):
            changed = original.copy()
            changed[affected, 33] *= -2.
            changed[affected, 36] = -1.
            np.testing.assert_array_equal(combine(describe(original), key), combine(describe(changed), key))

    def test_short_unvoiced_and_flat_trajectories_keep_fixed_finite_width(self):
        original = describe(utterance())
        for n in (4, 12, 36):
            speech = np.zeros((n, 42))
            for valid in (0, 1):
                speech[-1, 36] = valid
                row = describe(speech)
                for arm in VIEWS:
                    projected = combine(row, arm)
                    self.assertEqual(projected.shape, combine(original, arm).shape)
                    self.assertTrue(np.isfinite(projected).all())
        with self.assertRaises(ValueError):
            describe(np.zeros((2, 41)))

    def test_single_source_scalers_never_examine_the_test_utterance(self):
        rows = [describe(utterance()[:n]) for n in (40, 44, 56)]
        saved = normalizer(rows, "selected")
        extra = utterance()
        extra[:, 33] *= 10.
        describe(extra)
        expected = normalizer(rows, "selected")
        for key in expected:
            np.testing.assert_array_equal(expected[key], saved[key])

    def test_fixed_tree_and_kernel_exports_reproduce_each_single_utterance(self):
        labels = np.tile(np.arange(7, dtype=np.int64), 4)
        rows = [describe(utterance()[:40 + 4 * int(i)]) for i in labels]
        held = describe(utterance()[:60])
        full = fit(rows, labels, "selected")
        reference = forecast(held, "selected", full)
        with tempfile.TemporaryDirectory() as folder:
            for method in RECIPES:
                model = freeze_model(full, method)
                target = Path(folder) / (method + ".npz")
                runner.archive(target, model)
                with np.load(target, allow_pickle=False) as content:
                    frozen = {key: content[key] for key in content.files}
                value = forecast(held, "selected", frozen, method)
                self.assertEqual(value.shape, (7,))
                self.assertEqual(value.dtype, np.float32)
                np.testing.assert_array_equal(value, reference[method])

    def test_tie_breaks_are_source_dev_only(self):
        scores = {k: {"macro_f1": .5, "concordance": .5} for k in RECIPES}
        self.assertEqual(runner.choose(scores), RECIPES[0])
        scores["forest"]["concordance"] = .7
        self.assertEqual(runner.choose(scores), "forest")
        scores["balanced"]["macro_f1"] = .51
        self.assertEqual(runner.choose(scores), "balanced")

    def test_immutable_export_keeps_original_order_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifests = {"dev": root / "dev.json", "test": root / "test.json"}
            with (
                patch.object(public, "OUT", root), patch.dict(public.SIZES, {"dev": 2}),
                patch.dict(public.MANIFESTS, manifests),
            ):
                keys = np.array(["z", "a"], dtype="U64")
                matrix = np.arange(14, dtype=np.float32).reshape(2, 7)
                exports = runner.export("MALE", "dev", "pitch", keys, matrix)
                runner.freeze(manifests["dev"], {"labels": list(public.LABELS), "exports": exports})
                actual_keys, logits = public.load_predictions("MALE", "dev", arm="pitch")
                np.testing.assert_array_equal(keys, actual_keys)
                np.testing.assert_array_equal(matrix, logits)
                with self.assertRaises(FileExistsError):
                    runner.export("MALE", "dev", "pitch", keys[::-1], matrix)
                (root / "MALE_dev_pitch.npz").write_bytes(b"different")
                with self.assertRaises(ValueError):
                    public.load_predictions("MALE", "dev", arm="pitch")

    def test_held_files_reject_group_and_label_fields_even_under_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = root / "audio.json"
            path = root / "FEMALE_test.npz"
            frames = utterance()[:8].astype(np.float32)
            data = {
                "frames": frames, "lengths": np.array([4, 4], dtype=np.int64),
                "keys": np.array(["x", "y"], dtype="U64"), "labels": np.array([1, 2]),
            }
            with (
                patch.object(runner, "FRAMES", root), patch.object(runner, "AUDIO", receipt),
                patch.dict(runner.SIZES, {"test": 2}),
            ):
                checksum = runner.archive(path, data)
                runner.freeze(receipt, {"inputs": {"FEMALE": {"test": {"frames": checksum}}}})
                with self.assertRaisesRegex(ValueError, "Unexpected input"):
                    runner.load_panel("FEMALE", "test", {}, released=True)
