import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import run_v6_step_pointer as job
from scripts import v6_step_pointer as step
from scripts import v6_step_pointer_inputs as inputs
from test_run_v6_fact_pointer import packet as fixture


RUN = "a" * 32
PLAN = json.loads(inputs.PLAN.read_bytes())


def packet(split):
    n = step.ROWS[split]
    history = np.full((n, 192), -1, np.int64)
    history[:, :4] = np.arange(1, 5)
    history[:, 3] += np.arange(n) // 16
    words = np.full((n, step.WORDS, 2), -1, np.int64)
    words[:, :3] = [[1, 2], [2, 3], [3, 4]]
    head = np.full((n, 256), -1, np.int64)
    head[:, :2] = [100, 101]
    cards = np.full((n, step.WORDS, 3, 2, step.TAIL), -1, np.int32)
    cards[:, :3, :, :, 0] = np.arange(6).reshape(3, 2)
    cards[:, :3, :2, :, 1] = np.arange(3)[:, None, None] + 10
    result = {"history": history, "words": words, "head": head, "cards": cards}
    if split == "train":
        source = fixture("train")
        result.update(targets=source["targets"], fold=source["fold"], start=np.ones(n, np.int64))
    else:
        result["plans"] = fixture("dev")["plans"]
    if split == "extra":
        ids = history.copy()
        ids[:, 4:10] = 1
        prior = np.zeros_like(history, bool)
        prior[:, 1:7] = True
        ridge = np.zeros((1025, 3))
        ridge[-1, 2] = 1
        result.update(
            ids=ids, prior=prior, clause=prior & (np.arange(192) >= 5),
            current=np.roll(prior, 7, axis=1) & (ids >= 0), cue=np.zeros(n, np.int64), ridge=ridge,
        )
    else:
        result.update(
            scores=np.eye(3, dtype=np.float32)[np.arange(n) % 3],
            action=np.ones((3, n), np.float32),
        )
    return result


def generate(arm, row):
    path = np.full(48, -1, np.int64)
    path[:2] = [row + 50, step.old.STOPS[0]]
    return path, (4, 3, 10)


def trial(tables):
    features = {}
    metrics = {k: 8000 for k in step.PHASES}
    for key, table in tables.items():
        count = len(table["words"]) // 16
        features[key] = np.tile(np.eye(3, step.WIDTH), (count, 1))
        metrics[key + "_feature_sha"] = step.old.digest(features[key])
        metrics[key + "_replay_tokens"] = min(count, 16) * 4
    raw = step.span_fit(tables, features)
    raw["orders"] = np.tile(np.arange(1024, dtype=np.int64), (2, 1))
    raw["extra_pooled"] = np.ones((64, 1024), np.float32)
    raw["extra_scores"] = step.extension(tables["extra"], raw["extra_pooled"])
    raw["extra_action"] = np.ones((3, 64), np.float32)
    for key, table in tables.items():
        metrics[key + "_prompt_sha"] = step.old.digest(step.views(table, key, raw))
        if key != "train":
            raw.update({key + "_" + k: v for k, v in step.adjacent(generate).items()})
            metrics[key + "_native_ns"] = 3000
    metrics["weights_sha"] = step.old.digest(raw["weights"])
    baseline = {
        "initial": "a" * 64, "final": job.D36_STATE, "order": step.old.digest(raw["orders"]),
        "parameters": 36864, "updates": 256, "tokens": 44208,
        "epoch_mean_ce": [1.0, 0.5], "max_grad_norm": 2.0,
    }
    return raw, baseline | {"final": "f" * 64}, metrics, baseline


class PacketTests(unittest.TestCase):
    def test_packets_and_routing_follow_predictions_not_labels(self):
        for split in step.SPLITS:
            table = packet(split)
            step.validate(table, split)
            with self.assertRaisesRegex(ValueError, "fields"):
                step.validate(table | {"gold": np.zeros(1)}, split)
        seen = packet("seen")
        raw = {"seen_span": np.tile(np.arange(16) == 1, (64, 1))}
        panels = step.views(seen, "seen", raw)
        self.assertEqual(panels.shape, (4, 64, 256))
        np.testing.assert_array_equal(panels[1, :3, 2], [1, 3, 5])
        np.testing.assert_array_equal(panels[2, :3, 2], [3, 1, 5])
        np.testing.assert_array_equal(panels[3, :3, 2], [0, 2, 4])
        np.testing.assert_array_equal(panels[0, :3, 0], [1, 3, 5])
        seen["action"][:] = 0
        np.testing.assert_array_equal(step.views(seen, "seen", raw)[1], panels[3])

    def test_bad_boundaries_missing_options_and_overflow_are_rejected(self):
        for name, pos, value in (
            ("words", (1, 1, 0), 1), ("words", (1, 2, 1), 5), ("words", (1, 2, 0), -1),
            ("cards", (1, 2, 2, 1, 0), 32), ("cards", (1, 1, 1, 0, 0), -1),
            ("cards", (1, 3, 0, 0, 0), 17), ("head", (1, slice(None)), 1),
            ("scores", (0, 0), np.nan),
        ):
            with self.subTest(name=name, index=pos):
                table = packet("seen")
                table[name][pos] = value
                with self.assertRaises(ValueError):
                    step.validate(table, "seen")

    def test_stratum_cannot_overwrite_prior_action_or_slot_with_gold(self):
        extra = packet("extra")
        with self.assertRaisesRegex(ValueError, "fields"):
            step.validate(extra | {"scores": np.ones((64, 3))}, "extra")
        extra["clause"][0, 1] = True
        with self.assertRaisesRegex(ValueError, "extension"):
            step.validate(extra, "extra")

    def test_invalid_routes_and_cuts_are_rejected(self):
        seen = packet("seen")
        valid = np.zeros(64, np.int64)
        for indices in ((3, 0, 0), (-1, 0, 0), (0, 3, 0), (0, -1, 0), (0, 1, 2)):
            with self.assertRaises(ValueError):
                step.compose(seen, *(valid + x for x in indices))

    def test_adjacent_balanced_singletons_and_exact_replay(self):
        calls = []

        def one(arm, row):
            calls.append((row, arm))
            return generate(arm, row)

        raw = step.adjacent(one)
        self.assertEqual(len(calls), 260)
        self.assertEqual(calls[:8], [(0, i) for i in range(4)] * 2)
        np.testing.assert_array_equal(raw["repeat"], raw["paths"][:, 0])
        for i in range(64):
            order = [arm for row, arm in calls if row == i][:4]
            self.assertEqual(abs(order.index(0) - order.index(1)), 1)
            self.assertEqual(sorted(order), list(range(4)))
        self.assertEqual(sum(row == 0 and arm == 1 for row, arm in calls), 2)
        columns = np.array(step.ORDER)
        np.testing.assert_array_equal(np.sort(columns, axis=0), np.arange(4)[:, None].repeat(4, axis=1))

    def test_singleton_replay_change_is_a_hard_error(self):
        called = set()

        def one(arm, row):
            path, clocks = generate(arm, row)
            if (row, arm) in called:
                path[0] += 1
            called.add((row, arm))
            return path, clocks

        with self.assertRaisesRegex(ValueError, "replay"):
            step.adjacent(one)


class ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = {key: packet(key) for key in step.SPLITS}
        cls.raw, cls.training, cls.metrics, cls.baseline = trial(cls.tables)

    def check(self, raw=None, training=None, metrics=None):
        return step.check(
            self.tables, raw or self.raw, training or self.training, metrics or self.metrics, self.baseline,
        )

    def test_receipt_covers_training_controls_compute_and_both_strata(self):
        result = self.check()
        self.assertEqual(result["span"]["train"]["exact_by_fold"], [16] * 4)
        self.assertEqual(result["fit"]["target_tokens"], 44208)
        for split in step.STRATA:
            self.assertEqual(result["span"][split]["unique_prefixes"], 4)
            self.assertEqual(result["strata"][split]["decoding"]["pointer"]["rows"], 64)
            self.assertEqual(result["strata"][split]["decoding"]["pointer"]["replay_generated_tokens"], 2)
        json.dumps(result, allow_nan=False)

    def test_corrupt_features_ranker_timing_or_paths_fail_closed(self):
        for name, pos in (
            ("extra_scores", (0, 1)), ("weights", (0, 0)), ("dual", (0, 1)),
            ("train_kernel", (0, 0)), ("seen_span", (1, 2)), ("seen_checks", (0,)),
            ("extra_paths", (2, 1, 0)), ("seen_repeat", (0, 0)), ("seen_paths", (1, 1, 1)),
            ("orders", (0, 1)),
        ):
            with self.subTest(name=name):
                field = self.raw[name].copy()
                field[pos] += 1000
                with self.assertRaises(ValueError):
                    self.check(raw=self.raw | {name: field})
        with self.assertRaises(ValueError):
            self.check(raw=self.raw | {"extra_gold": np.zeros(64)})

    def test_optimization_and_clock_abuse_rejected(self):
        for changes in ({"tokens": 11052}, {"updates": 257}, {"order": "a" * 64}, {"final": job.D36_STATE}):
            with self.assertRaises(ValueError):
                self.check(training=self.training | changes)
        for changes in (
            {"train_replay_tokens": 0}, {"seen_native_ns": 100}, {"decode_ns": 5900},
            {"prefix_ns": 0}, {"extra_prompt_sha": "b" * 64},
        ):
            with self.assertRaises(ValueError):
                self.check(metrics=self.metrics | changes)


class ControllerTests(unittest.TestCase):
    def test_registration_assets_and_source_only_uploads(self):
        self.assertEqual(job.PROTOCOL, inputs.PROTOCOL)
        self.assertEqual(job.PROTOCOL, hashlib.sha256(inputs.PLAN.read_bytes()).hexdigest())
        for name, digest in PLAN["pinned"].items():
            self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(), digest)
        self.assertEqual(job.TIMEOUT, PLAN["resource"]["timeout_s"])
        self.assertLess(job.TIMEOUT, 1500)
        self.assertEqual(job.D36, PLAN["frozen"]["D36_job"])
        self.assertEqual(job.PACKETS, step.SPLITS)
        self.assertEqual(
            {name for name in job.FILES if not name.endswith(".py")},
            {"readers.pt", "pointer.pt", "train.npz", "seen.npz", "extra.npz"},
        )
        for name in job.FILES:
            self.assertNotRegex(name, "judge|report|inputs|score|free_reply_data|measurement|key")

    def test_manifest_path_and_receipt_substitution(self):
        files = dict.fromkeys(job.FILES, "2" * 64) | job.ASSETS
        base = {"final": job.D36_STATE, "tokens": 44208, "updates": 256, "parameters": 36864}
        header = job.header(RUN, files, "3" * 64, base)
        self.assertEqual(header["baseline_job"], job.D36)
        for wrong in ("", "../a", "z" * 32, "a" * 31, None):
            with self.assertRaises(ValueError):
                job.folder(wrong)
        for change in ({"pointer.pt": "4" * 64}, {"gold.json": "5" * 64}, {"extra.npz": "?"}):
            with self.assertRaises(ValueError):
                job.header(RUN, files | change, "3" * 64, base)
        with self.assertRaises(ValueError):
            job.header(RUN, files, "3" * 64, base | {"final": "0" * 64})

    def test_d36_replay_drift_is_retained_as_a_result(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            original = step.adjacent(generate)["paths"]
            archive = root / "measurements.npz"
            np.savez(archive, paths=original)
            with patch.object(job.prior, "folder", return_value=root), patch.object(
                job, "D36_MEASUREMENTS", job.sha(archive)
            ):
                same = job.baseline_match(original[1])
                self.assertEqual(same["exact"], 64)
                changed = original[1].copy()
                changed[0, 0] += 1
                drift = job.baseline_match(changed)
                self.assertEqual((drift["exact"], drift["differences_including_padding"]), (63, 1))
                self.assertNotEqual(drift["replay_sha"], drift["original_sha"])
                archive.write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "unavailable"):
                    job.baseline_match(changed)

    def test_preview_checks_uploads_without_touching_remote(self):
        from scripts import v6_study_job as remote

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            files = {}
            for name in job.FILES:
                path = root / "fixtures" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
                files[name] = path
            pins = {k: job.sha(path) for k, path in files.items()}
            base = {"final": job.D36_STATE, "tokens": 44208, "updates": 256, "parameters": 36864}

            def signature(key):
                return job.header(key, pins, "2" * 64, base)

            with patch.object(job, "FILES", files), patch.object(job, "HERE", files[job.HERE.name]), patch.object(
                job, "ASSETS", {k: pins[k] for k in job.ASSETS}
            ), patch.object(job, "signature", side_effect=signature), patch.object(
                remote, "execute", side_effect=AssertionError,
            ) as execute:
                job.launch(True)
                execute.assert_not_called()

    def test_existing_attempt_or_uncommitted_predictions_must_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "runs" / "previous").mkdir(parents=True)
            with patch.object(job, "ROOT", root), patch.object(job, "signature", side_effect=AssertionError):
                with self.assertRaisesRegex(FileExistsError, "attempt"):
                    job.launch(False)
